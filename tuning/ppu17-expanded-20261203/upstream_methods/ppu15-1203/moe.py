"""Reconstruct both routed projections from the fixed TileLang inputs and source loops."""
from pathlib import Path
import argparse
import json
import math
from collections import Counter
from sparse_gemm import Program, Profile, Simulator, default_profile, coordinates


def cta(binding,x,y,down,trim,profile):
    kdim,ndim=(256,1024) if down else (1024,256)
    expert=binding["group_idx_for_bx"][x]
    offset=binding["group_offsets"][expert]
    within=x*128-binding["group_padded_offsets"][expert]
    row=offset+within
    valid=max(0,min(128,binding["group_sizes"][expert]-within))
    rm=math.ceil(valid/16)*16 if trim else 128
    sizes=dict(X=4096*kdim*2,W=8*ndim*kdim*2,O=4096*ndim*2,
               group_idx_for_bx=160,group_offsets=32,group_padded_offsets=32,group_sizes=32)
    sizes.update(Weight=4096*2) if down else sizes.update(G=sizes["W"])
    ops=[]
    def add(kind,**kw):
        ops.append(dict(id=f"o{len(ops)}",depends=[ops[-1]["id"]] if ops else [],kind=kind,**kw))
    def mem(a,r):
        if r:
            add("memory",allocation=a,ranges=r,path="kvd",access="write" if a=="O" else "read",request_bytes=128)
    def vec(op,count,**kw):
        add("vector",op=op,dtype="float32",elements=count,**kw)
    def tsm(n):
        add("port",port="TSM",bytes=n)
    mem("group_idx_for_bx",[[4*x,4*x+4]])
    for a in ["group_offsets","group_padded_offsets","group_sizes"]:
        mem(a,[[4*expert,4*expert+4]])
    if rm:
        vec("fill",rm*128*(1 if down else 2))
        for k in range(0,kdim,128):
            mem("X",[[2*(i*kdim+k),2*(i*kdim+k+128)] for i in range(row,min(4096,row+rm))])
            if down:
                tsm(rm*128*2)
            for a in (["W"] if down else ["G","W"]):
                mem(a,[[2*((expert*ndim+i)*kdim+k),2*((expert*ndim+i)*kdim+k+128)]
                       for i in range(y*128,(y+1)*128)])
                tsm(128*128*2)
                tsm(128*128*2+(rm*128*2 if down else 0))
                add("cube",dtype="float16",mnk=[rm,128,128])
        if not down:
            for name in ["mul","mul","exp2","add","div","mul","mul"]:
                vec(name,rm*128)
        if valid:
            if down:
                mem("Weight",[[row*2,(row+valid)*2]])
                vec("cast",valid)
                vec("mul",valid*128)
            vec("cast",valid*128,output_dtype="float16")
            mem("O",[[2*(i*ndim+y*128),2*(i*ndim+(y+1)*128)] for i in range(row,row+valid)])
    alloc={a:dict(storage="global",bytes=v,slots=1,lane_stride=0) for a,v in sizes.items()}
    views={a:dict(allocation=a,offset=0,shape=[v],dtype="uint8") for a,v in sizes.items()}
    doc=dict(schema="gtsim.region.v2",arch="ppu15",memory_model="effective-byte-hierarchy",
             request_quantum_bytes=128,grid=[1,1,1],lanes=1,provenance="moe_part0.input.tir routed projections",
             assumptions=["Concrete integer routing; serial tile operations; clip out-of-range final global reads.",
                          "Row-independent epilogue and dots, guarded valid-row writeback."],
             cta=dict(warps=8,register_bytes=128*128*12,tsm_bytes=128*128*4,source="fixed source tile allocation"),
             allocations=alloc,views=views,templates=[dict(id="main",view="O",chunks=1,execution="dag",operations=ops,
                 evidence="retain source K iteration order and first/second projection boundaries")],
             phases=[dict(id="main",iterations=1,window=1,boundary_reason="one routed tile",
                          regions=[dict(id="main",template="main",reads=[a for a in sizes if a!="O"],writes=["O"],depends=[])])])
    return Program(doc,profile)


class Grid:
    def __init__(self,down,trim,profile):
        binding=json.loads(Path(__file__).with_name("moe-bindings.json").read_bytes())
        grid=[40,8 if down else 2,1]
        self.ctas=math.prod(grid)
        self.profile=profile
        self.programs=[]
        spans=[]
        service=Counter()
        self.work=Counter()
        for i in range(self.ctas):
            x,y,_=coordinates(i,grid,10)
            p=cta(binding,x,y,down,trim,profile)
            self.programs.append(p)
            desc=p.summary()
            service.update(desc["physical_service_cycles"])
            self.work.update(desc["work"])
            for op in p.document["templates"][0]["operations"]:
                if op.get("allocation")=="O":
                    spans.extend(op["ranges"])
        end=0
        for lo,hi in sorted(spans):
            if lo!=end:
                raise ValueError("overlap or gap in expert output")
            end=hi
        self.document=self.programs[0].document
        assert end==self.document["allocations"]["O"]["bytes"]
        self.total=dict(regions=self.ctas,physical_service_cycles=service)

    def program_for(self,i):
        return self.programs[i]

    def address_coordinates(self,i,program):
        return (0,0,0)

    def summary(self):
        return self.total


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    for trim in (False,True):
        for down in (False,True):
            grid=Grid(down,trim,Profile(default_profile(),model="basic"))
            report=Simulator(grid).run()
            report.update(work=grid.work,ctas=grid.ctas)
            (args.output/f"trim-{int(trim)}-down-{int(down)}.json").write_text(json.dumps(report))
            print(trim,down,report["microseconds"],flush=True)
