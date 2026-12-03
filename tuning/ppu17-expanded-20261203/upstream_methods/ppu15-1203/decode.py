"""Rebuild the common no-split PPU/generic GQA decode tile schedule with concrete byte ranges."""
import argparse
import json
from pathlib import Path
from attention_forward import ForwardGrid
from sparse_gemm import Profile, Program, Simulator, default_profile


def group(head, height, profile):
    d, n, width, heads = 128, 8192, 128, 8
    sizes = dict(Q=32*d*2,K=n*heads*d*2,V=n*heads*d*2,Mask=n*heads,O=32*d*2)
    allocations={k:dict(storage="global",bytes=v,slots=1,lane_stride=0) for k,v in sizes.items()}
    views={k:dict(allocation=k,offset=0,shape=[v],dtype="uint8") for k,v in sizes.items()}
    ops=[]
    def op(kind,**kw):
        ops.append(dict(id=f"o{len(ops)}",depends=[ops[-1]["id"]] if ops else [],kind=kind,**kw))
    def vec(name,count,**kw):
        op("vector",op=name,elements=count,dtype="float32",**kw)
    def mem(a,r):
        op("memory",allocation=a,ranges=r,access="write" if a=="O" else "read",path="kvd",request_bytes=128)
    def tsm(nbytes):
        op("port",port="TSM",bytes=nbytes)
    lo=head*4*d*2
    mem("Q",[[lo,min(sizes["Q"],lo+height*d*2)]])
    tsm(height*d*2)
    vec("fill",height*(d+2))
    for first in range(0,n,width):
        spans=[[(i*heads+head)*d*2,(i*heads+head+1)*d*2] for i in range(first,first+width)]
        mem("K",spans)
        tsm(width*d*2)
        mem("Mask",[[i*heads+head,i*heads+head+1] for i in range(first,first+width)])
        vec("fill",height*width)
        tsm((height+width)*d*2)
        op("cube",dtype="float16",mnk=[height,width,d])
        vec("select",height*width)
        vec("max",height*(width-1))
        vec("max",height)
        vec("mul",2*height)
        vec("sub",height)
        vec("exp2",height)
        vec("mul",height*(width+1))
        vec("sub",height*width)
        vec("exp2",height*width)
        vec("add",height*(width-1))
        vec("mul",height)
        vec("add",height)
        vec("cast",height*width,output_dtype="float16")
        vec("mul",height*d)
        mem("V",spans)
        tsm(2*width*d*2)
        op("cube",dtype="float16",mnk=[height,d,width])
    vec("div",height*d)
    vec("log2",height)
    vec("mul",height)
    vec("add",height)
    vec("cast",4*d,output_dtype="float16")
    tsm(2*4*d*2)
    mem("O",[[lo,lo+4*d*2]])
    doc=dict(schema="gtsim.region.v2",arch="ppu15",memory_model="effective-byte-hierarchy",
             request_quantum_bytes=128,grid=[1,1,1],lanes=1,provenance="example_gqa_decode.py no-split",
             assumptions=["Manual source-level DAG, explicit serial completion between tile operations.",
                          "All mask entries are loaded; predicate does not skip either GEMM."],
             cta=dict(warps=4,register_bytes=height*(6*width+4*d+20)+width,
                      tsm_bytes=(height+2*width+4)*d*2,source="source-level buffers"),
             allocations=allocations,views=views,templates=[dict(id="decode",view="O",chunks=1,
                 execution="dag",operations=ops,evidence="ordered 128-token online softmax and PV")],
             phases=[dict(id="main",iterations=1,window=1,boundary_reason="one KV head",
                          regions=[dict(id="decode",template="decode",reads=["Q","K","V","Mask"],
                                        writes=["O"],depends=[])])])
    return Program(doc,profile)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for height in [64,16]:
        profile=Profile(default_profile(),model="basic")
        grid=ForwardGrid([8,1,1],0,lambda x,y,z: group(x,height,profile),profile)
        r=Simulator(grid).run()
        r.update(ctas=grid.ctas,work=grid.work)
        (args.out/f"height-{height}.json").write_text(json.dumps(r))
        print(height,r["microseconds"],flush=True)
