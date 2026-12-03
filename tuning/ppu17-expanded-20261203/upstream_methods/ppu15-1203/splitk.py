"""Full-grid source-level split-K schedule with larger K fetch tiles and FP32 atomics."""
import argparse
import json
from pathlib import Path
from sparse_gemm import Profile, Program, Simulator, default_profile


def make(bk):
    n=4096
    b=128
    spans=dict(A=[[2*i*n,2*(i*n+bk)] for i in range(b)],
               B=[[2*i*n,2*(i*n+b)] for i in range(bk)],
               C=[[4*i*n,4*(i*n+b)] for i in range(b)])
    shift=dict(A=[0,2*b*n,2*1024,2*bk,0],B=[2*b,0,2*1024*n,2*bk*n,0],
               C=[4*b,4*b*n,0,0,0])
    alloc={a:dict(storage="global",bytes=n*n*(4 if a=="C" else 2),slots=1,lane_stride=0)
           for a in spans}
    views={a:dict(allocation=a,offset=0,dtype="uint8",shape=[1],ranges=r,shift=shift[a])
           for a,r in spans.items()}
    alloc["acc"]=dict(storage="register",bytes=4*b*b,slots=1,lane_stride=0)
    views["acc"]=dict(allocation="acc",offset=0,dtype="float32",shape=[b,b])
    def mem(a,mode):
        return dict(kind="memory",allocation=a,ranges=spans[a],shift=shift[a],
                    access=mode,path="kvd",request_bytes=128)
    phases=[]
    templates=[]
    def phase(name,niter,reads,writes,ops):
        for i,op in enumerate(ops):
            op.update(id=f"o{i}",depends=[f"o{i-1}"] if i else [])
        phases.append(dict(id=name,iterations=niter,window=1,boundary_reason="ordered K accumulation",
                           regions=[dict(id=name,template=name,reads=reads,writes=writes,depends=[])]))
        templates.append(dict(id=name,view=writes[0],chunks=1,execution="dag",operations=ops,
                              evidence="preserve all 32-wide K slices and source FP32 atomics"))
    phase("init",1,[],["acc"],[dict(kind="vector",op="fill",dtype="float32",elements=b*b)])
    ops=[mem("A","read"),dict(kind="port",port="TSM",bytes=b*bk*2),mem("B","read"),
         dict(kind="port",port="TSM",bytes=b*bk*2)]
    for _ in range(bk//32):
        ops.extend([dict(kind="port",port="TSM",bytes=4*b*32),
                    dict(kind="cube",dtype="float16",mnk=[b,b,32])])
    phase("dot",1024//bk,["A","B","acc"],["acc"],ops)
    phase("atomic",1,["acc"],["C"],[mem("C","atomic_add")])
    return dict(schema="gtsim.region.v2",arch="ppu15",memory_model="effective-byte-hierarchy",
                request_quantum_bytes=128,grid=[32,32,4],lanes=1,provenance="split-K 4096, four K slices",
                assumptions=["Reconstructed source-level staged tiles, original K=32 Cube order.",
                             "FP32 atomic_add output assumes caller has cleared C; no host launch cost."],
                cta=dict(warps=4,register_bytes=4*b*b,tsm_bytes=4*b*bk,source="A/B staging tiles"),
                allocations=alloc,views=views,templates=templates,phases=phases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("bk",type=int,choices=(128,256))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    doc=make(args.bk)
    (args.out/f"bk-{args.bk}.region.json").write_text(json.dumps(doc))
    prog=Program(doc,Profile(default_profile(),model="basic"))
    w=prog.summary()["work"]
    assert w["useful_flops"]==2*4096**3
    result=Simulator(prog).run()
    result.update(work=w,ctas=prog.ctas)
    (args.out/f"bk-{args.bk}.json").write_text(json.dumps(result))
    print(args.bk,result["microseconds"])
