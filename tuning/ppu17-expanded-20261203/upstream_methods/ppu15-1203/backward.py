"""Reconstruct the source-level flash_bwd_kernel (prep/post/dsink are outside this benchmark)."""
import argparse
from collections import Counter
import json
from pathlib import Path
from sparse_gemm import Program, Profile, Simulator, default_profile


def tile(case,head,k0,early,profile):
    sink="sink" in case
    grouped=case.startswith("gqa")
    split=grouped and not sink
    packed="varlen" in case
    bshd=split or case.endswith("bshd")
    h,hk,length,dk,dv=(32,2,256,192,128) if split else (
        (8,4,512,64,64) if grouped else (32,32,512,128,128) if sink else (16,16,512,64,64))
    bm,bn=(128,32) if sink or split else (64,64)
    g=h//hk
    sizes=dict(Q=length*h*dk*2,K=length*hk*dk*2,V=length*hk*dv*2,dO=length*h*dv*2,
               LSE=length*h*4,Delta=length*h*4,dQ=length*h*dk*4)
    grad_bytes=4 if grouped and sink else 2
    for name,dim in [("dK",dk),("dV",dv)]:
        sizes[name]=length*hk*dim*grad_bytes*(g if split else 1)
    if packed:
        sizes.update(qprefix=8,kprefix=8)
    ops=[]
    def op(kind,**kw):
        ops.append(dict(id=f"o{len(ops)}",depends=[ops[-1]["id"]] if ops else [],kind=kind,**kw))
    def vec(name,count,**kw):
        op("vector",op=name,dtype="float32",elements=count,**kw)
    def port(byte_count):
        op("port",port="TSM",bytes=byte_count)
    def mem(name,start,n,mode="read"):
        if name in ("qprefix","kprefix"):
            r=[[0,8]]
        elif name in ("LSE","Delta"):
            off=4*(head*length+start)
            r=[[off,off+4*n]]
        else:
            kv=name in ("K","V","dK","dV")
            dim=dv if name in ("V","dV","dO") else dk
            heads=hk if kv else h
            hh=head//g if kv else head
            grad=name in ("dK","dV")
            unit=grad_bytes if grad else 4 if name=="dQ" else 2
            base=(head%g)*length*hk*dim if grad and split else 0
            if name=="dQ" and bshd and not packed:
                # dQ physical layout groups eight complete sequence rows per head.
                r=[[(i//8*h+head)*8*dim*4,(i//8*h+head+1)*8*dim*4] for i in range(start,start+n,8)]
            elif bshd and not (packed and name=="dQ"):
                r=[[(base+(i*heads+hh)*dim)*unit,(base+(i*heads+hh+1)*dim)*unit]
                   for i in range(start,start+n)]
            else:
                off=(base+(hh*length+start)*dim)*unit
                r=[[off,off+n*dim*unit]]
        op("memory",allocation=name,ranges=r,path="kvd",access=mode,request_bytes=128)
    if packed:
        mem("qprefix",0,2)
        mem("kprefix",0,2)
    mem("K",k0,bm)
    port(bm*dk*2)
    mem("V",k0,bm)
    port(bm*dv*2)
    vec("fill",bm*(dk+dv))
    first=k0 if sink else 0
    end=min(length,k0+bm+128) if "window" in case else length
    for q0 in range(first,end,bn):
        mem("Q",q0,bn)
        port(bn*dk*2)
        if early:
            mem("LSE",q0,bn)
        port((bm+bn)*dk*2)
        op("cube",dtype="float16",mnk=[bm,bn,dk])
        if not early:
            mem("LSE",q0,bn)
        port(bn*8)
        vec("mul",bm*bn)
        vec("sub",bm*bn)
        vec("exp2",bm*bn)
        if sink:
            vec("select",bm*bn)
        vec("cast",bm*bn,output_dtype="float16")
        mem("dO",q0,bn)
        port(bn*dv*2)
        port((bm+bn)*dv*2)
        op("cube",dtype="float16",mnk=[bm,bn,dv])
        port(bn*dv*2)
        op("cube",dtype="float16",mnk=[bm,dv,bn])
        mem("Delta",q0,bn)
        vec("sub",bm*bn)
        vec("mul",bm*bn*2)
        vec("cast",bm*bn,output_dtype="float16")
        port(bn*dk*2)
        op("cube",dtype="float16",mnk=[bm,dk,bn])
        port(bm*bn*2)
        vec("fill",bn*dk)
        port((bm*bn+bm*dk)*2)
        op("cube",dtype="float16",mnk=[bn,dk,bm])
        mem("dQ",q0,bn,"atomic_add")
    for name,dim in [("dV",dv),("dK",dk)]:
        if grad_bytes==2:
            vec("cast",bm*dim,output_dtype="float16")
        port(2*bm*dim*grad_bytes)
        mem(name,k0,bm,"atomic_add" if sink and grouped else "write")
    inputs=[n for n in sizes if n not in ("dQ","dK","dV")]
    alloc={k:dict(storage="global",bytes=v,slots=1,lane_stride=0) for k,v in sizes.items()}
    views={k:dict(allocation=k,offset=0,shape=[v],dtype="uint8") for k,v in sizes.items()}
    doc=dict(schema="gtsim.region.v2",arch="ppu15",memory_model="effective-byte-hierarchy",
             request_quantum_bytes=128,grid=[1,1,1],lanes=1,provenance=case+" backward main",
             assumptions=["Manual serial source-level tile service; no prep/post/dsink.",
                          "Tile operand bytes estimated from source scopes. No instruction-level layout cost."],
             cta=dict(warps=8 if bm==128 else 4,register_bytes=4*(bm*(dk+dv)+bn*dk+2*bn*bm),
                      tsm_bytes=2*((bm+bn)*(dk+dv)+bm*bn)+4*bn,source="working tile buffers"),
             allocations=alloc,views=views,templates=[dict(id="backward",view="dQ",chunks=1,
                 execution="dag",operations=ops,evidence="five GEMMs with dQ atomic and source-specific dK/dV accumulation")],
             phases=[dict(id="main",iterations=1,window=1,boundary_reason="one key tile and query head",
                      regions=[dict(id="backward",template="backward",reads=inputs,writes=["dQ","dK","dV"],depends=[])])])
    return Program(doc,profile)


class Grid:
    def __init__(self,programs,profile):
        self.profile=profile
        self.programs=programs
        self.document=programs[0].document
        self.ctas=len(programs)
        service=Counter()
        self.work=Counter()
        coverage={k:[] for k in ("dQ","dK","dV")}
        for p in programs:
            summary=p.summary()
            service.update(summary["physical_service_cycles"])
            self.work.update(summary["work"])
            for o in p.document["templates"][0]["operations"]:
                if o.get("allocation") in coverage:
                    coverage[o["allocation"]].extend((lo,hi,o["access"]) for lo,hi in o["ranges"])
        for k,spans in coverage.items():
            end=0
            for lo,hi,mode in sorted(spans):
                if lo>end or (lo<end and mode!="atomic_add"):
                    raise ValueError(f"{k} has a gap or non-atomic multiple writer")
                end=max(hi,end)
            assert end==self.document["allocations"][k]["bytes"]
        self.total=dict(regions=self.ctas,physical_service_cycles=service)

    def program_for(self,i):
        return self.programs[i]

    def address_coordinates(self,i,program):
        return (0,0,0)

    def summary(self):
        return self.total


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=["gqa_sink","gqa_sink_window","mha_sink","mha_sink_window",
                                  "gqa","gqa_varlen","mha_bhsd","mha_bshd"])
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    c=args.case
    heads=8 if c.startswith("gqa_sink") else 16 if c in ("mha_bhsd","mha_bshd") else 32
    length=256 if c in ("gqa","gqa_varlen") else 512
    bm=64 if c in ("mha_bhsd","mha_bshd") else 128
    for early in (False,True):
        profile=Profile(default_profile(),model="basic")
        grid=Grid([tile(c,h,k,early,profile) for k in range(0,length,bm) for h in range(heads)],profile)
        r=Simulator(grid).run()
        r.update(ctas=grid.ctas,work=grid.work)
        (args.out/f"early-lse-{int(early)}.json").write_text(json.dumps(r))
        print(c,early,r["microseconds"],flush=True)
