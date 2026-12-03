"""M=1 NT GEMM. Coalesce sequential K loads into an explicitly declared tile-level schedule."""
import argparse
import json
from pathlib import Path
from sparse_gemm import Profile, Program, Simulator, default_profile


def document(bn,bk=128):
    n,k=49152,7168
    bm=16
    sizes=dict(A=2*k,B=2*n*k,C=2*n)
    alloc={a:dict(storage="global",bytes=b,slots=1,lane_stride=0) for a,b in sizes.items()}
    views={a:dict(allocation=a,offset=0,shape=[1],dtype="uint8") for a in sizes}
    shift_b=[2*bn*k,0,0,2*bk,0]
    spans=[[2*i*k,2*(i*k+bk)] for i in range(bn)]
    views["B"].update(ranges=spans,shift=shift_b)
    views["A"].update(ranges=[[0,2*bk]],shift=[0,0,0,2*bk,0])
    views["C"].update(ranges=[[0,2*bn]],shift=[2*bn,0,0,0,0])
    alloc["acc"]=dict(storage="register",bytes=bm*bn*4,slots=1,lane_stride=0)
    views["acc"]=dict(allocation="acc",offset=0,shape=[bm,bn],dtype="float32")
    templates=[]
    phases=[]
    def phase(name,its,reads,writes,ops):
        for i,o in enumerate(ops):
            o.update(id=f"o{i}",depends=[f"o{i-1}"] if i else [])
        templates.append(dict(id=name,view=writes[0],chunks=1,execution="dag",operations=ops,
                              evidence="source-level sequential K tiles with output-stationary FP32 accumulator"))
        phases.append(dict(id=name,iterations=its,window=1,boundary_reason="ordered accumulator updates",
                           regions=[dict(id=name,template=name,reads=reads,writes=writes,depends=[])]))
    def mem(a,mode):
        return dict(kind="memory",allocation=a,access=mode,path="l2" if a=="B" else "kvd",
                    ranges=views[a]["ranges"],shift=views[a]["shift"],request_bytes=128)
    phase("init",1,[],["acc"],[dict(kind="vector",op="fill",dtype="float32",elements=bm*bn)])
    phase("dot",k//bk,["A","B","acc"],["acc"],[mem("A","read"),mem("B","read"),
          dict(kind="port",port="TSM",bytes=(bn+1)*bk*2),
          dict(kind="port",port="TSM",bytes=(bn+bm)*bk*2),dict(kind="cube",dtype="bfloat16",mnk=[bm,bn,bk])])
    phase("store",1,["acc"],["C"],[dict(kind="vector",op="cast",dtype="float32",output_dtype="bfloat16",
                                       elements=bn),mem("C","write")])
    return dict(schema="gtsim.region.v2",arch="ppu15",memory_model="effective-byte-hierarchy",
                request_quantum_bytes=128,grid=[n//bn,1,1],lanes=1,provenance="DeepGEMM bf16_gemm_nt M=1",
                assumptions=["Explicit nonpersistent tiled variant. B uses L2 bypass of CU KVD; L2 cache policy is an approximation.",
                             "One valid row, fifteen zero-padded rows; accumulate all K in order and write only valid row."],
                cta=dict(warps=4,register_bytes=bm*bn*4,tsm_bytes=(bm+bn)*bk*2,source="one stage"),
                allocations=alloc,views=views,templates=templates,phases=phases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--long-k-only",action="store_true")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    ppc = [(128,128),(256,128),(64,1024),(128,512)]
    for bn,bk in ppc:
        if args.long_k_only and bk==128:
            continue
        doc=document(bn,bk)
        stem=f"bn-{bn}" if bk==128 else f"bn-{bn}-bk-{bk}"
        (args.out/f"{stem}.region.json").write_text(json.dumps(doc))
        prog=Program(doc,Profile(default_profile(),model="basic"))
        work=prog.summary()["work"]
        assert work["requested_bytes:write"]==49152*2
        assert work["requested_bytes:read"]==2*7168*(49152+49152//bn)
        r=Simulator(prog).run()
        r.update(ctas=prog.ctas,work=work)
        (args.out/f"{stem}.json").write_text(json.dumps(r))
        print(bn,r["microseconds"],flush=True)
