"""Tile-level reconstructions for the public quantized matrix shapes.

Batch contiguous tiles into independently scheduled CTA work. Intratile transactions are
explicit payload services (cold DRAM); this analytical mode does not predict cache hits.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from routing import fixture
from sparse_gemm import Profile, Program, Simulator, default_profile

SHAPES = {
    "kimi-prefill": (896,8192,16,768,3584,3584,384),
    "deepseek-prefill": (384,8192,6,2304,5120,5120,1152),
    "mimo-prefill": (384,8192,8,512,6144,6144,256),
    "kimi-decode": (28,0,0,6144,3584,3584,3072),
    "deepseek-decode": (24,0,0,4608,5120,5120,2304),
    "mimo-decode": (24,0,0,4096,6144,6144,2048),
}


def operations(stage,rows,n,k,tm,is_mx):
    ops=[]
    def add(kind,**fields):
        ops.append(dict(id=f"o{len(ops)}",kind=kind,depends=[ops[-1]["id"]] if ops else [],**fields))
    def port(name,size):
        add("port",port=name,bytes=size)
    def read(size):
        for name in ("HBM","LLC","CE_RETURN","L2"):
            port(name,size)
    def write(size):
        for name in ("L2_WRITE","LLC","HBM"):
            port(name,size)
    def vec(op,elements,dtype="float32",**kw):
        add("vector",op=op,dtype=dtype,elements=elements,**kw)
    if stage=="gather":
        # Token gather materializes row data and one 32-bit activation scale.
        read(rows*(k+4+4))
        write(rows*(k+4))
    elif stage=="unpack":
        read(n*k//2+n*k//32)
        # Source manipulates packed nibbles and UE8M0 bias via integer operations.
        for name,elements in [("sub",n*k//16),("mul",n*k//16),("add",n*k//8)]:
            vec(name,elements,"int32")
        write(n*k)
    elif stage=="scale":
        read((rows+n)*k//32)
        write((rows+n)*k//32)
    else:
        mtiles=math.ceil(rows/tm)
        # Output tiles remain distinct; this stage is one (M,N) tile.
        assert mtiles==1
        if is_mx:
            read((rows+n)*(k//2+k//32))
            port("TSM",(rows+n)*k)
            # Each consecutive group of 32 K values has its own A/B scale.
            # Account for per-group product scaling before the FP32 accumulation.
            add("cube",dtype="float4_e2m1fn",mnk=[tm,n,k])
            vec("mul",2*rows*n*(k//32))
            vec("add",rows*n*(k//32-1))
        elif stage=="masked":
            read(rows*k+n*k//2+n*k//32+rows*4)
            port("TSM",2*(rows*k+n*k//2+n*k//32))
            # Each 16x16x64 FP4 MMA emits one 16x16 decoded fragment.
            add("cube",dtype="float4_e2m1fn",mnk=[16,n,math.ceil(k/16)*64])
            vec("cast",n*k,output_dtype="float8_e4m3")
            add("cube",dtype="float8_e4m3",mnk=[tm,n,k])
            vec("mul",rows*n)
        else:
            read((rows+n)*k+rows*4)
            port("TSM",2*(rows+n)*k)
            add("cube",dtype="float8_e4m3",mnk=[tm,n,k])
            vec("mul",rows*n)
        vec("cast",rows*n,output_dtype="bfloat16")
        write(2*rows*n)
    return ops


def stage_program(stage,rows,n,k,tm,count,profile,is_mx=False):
    # All chunks have identical work and are independent across CTAs.
    doc=dict(schema="gtsim.region.v1",arch="ppu15",memory_model="explicit-service",
             provenance="Source-level quantized payload schedule",grid=[count,1,1],lanes=1,
             assumptions=["Cold explicit payload services; no dynamic cache reuse or intra-tile pipeline.",
                          "E4M3 cost label proxies both FP32-to-E5M2 conversion and mixed E4M3 x E5M2 throughput.",
                          "Integer unpack and scale preprocessing are service estimates; historical dispatch unknown."],
             cta=dict(warps=4,register_bytes=max(4096,4*tm*n),tsm_bytes=2*(tm+n)*128,
                      source="working tile estimate, K bank 128"),
             allocations={"r":dict(storage="register",bytes=4,slots=1,lane_stride=0)},
             views={"r":dict(allocation="r",offset=0,shape=[1],dtype="float32")},
             templates=[dict(id="stage",view="r",chunks=1,execution="dag",
                             evidence="Explicit dependent transfer, compute and write services",
                             operations=operations(stage,rows,n,k,tm,is_mx))],
             phases=[dict(id="main",iterations=1,window=1,boundary_reason="complete stage",
                          regions=[dict(id="tile",template="stage",reads=[],writes=["r"],depends=[])])])
    return Program(doc,profile)


def simulate(case,bn,counts,n,k,profile):
    # Separate runs make a conservative serial scheduler by row-count class.
    # Report each class, including partial M tiles, with full multiplicity.
    work=Counter()
    if case.endswith("prefill"):
        for rows in counts:
            if rows:
                for off in range(0,rows,128):
                    work["gather",min(128,rows-off),1,128]+=1
                work["unpack",1,bn,16]+=n//bn
    mx=case=="mxfp4"
    if mx:
        # Separate scale pack; layout of the library-selected preprocessing kernel is unknown.
        work["scale",16,16,16]=256
    tm=128 if mx else 64 if case.endswith("prefill") else 16
    stage="mx" if mx else "streamed" if case.endswith("prefill") else "masked"
    for rows in counts:
        for off in range(0,rows,tm):
            work[stage,min(tm,rows-off),bn,tm]+=n//bn
    results=[]
    for (name,rows,width,height),count in work.items():
        p=stage_program(name,rows,width,k,height,count,profile,mx)
        result=Simulator(p).run()
        results.append(dict(stage=name,rows=rows,n=width,k=k,ctas=count,us=result["microseconds"],
                            cycles=result["cycles"],work=p.summary()["work"]))
    return dict(us=sum(r["us"] for r in results),classes=results)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case",choices=[*SHAPES,"mxfp4"])
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.case=="mxfp4":
        counts=[4096]
        legs=[("gemm",4096,4096)]
    else:
        experts,tokens,topk,up_n,up_k,down_n,down_k=SHAPES[args.case]
        counts=fixture(tokens,experts,topk,42)[1] if tokens else [16]*experts
        legs=[("up",up_n,up_k),("down",down_n,down_k)]
    for bn in [128,256]:
        result={name:simulate(args.case,bn,counts,n,k,Profile(default_profile(),model="basic"))
                for name,n,k in legs}
        result.update(counts=counts,us=sum(leg["us"] for leg in result.values()))
        (args.out/f"bn-{bn}.json").write_text(json.dumps(result))
        print(args.case,bn,result["us"],flush=True)
