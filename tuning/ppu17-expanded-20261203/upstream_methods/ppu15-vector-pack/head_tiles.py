"""Reconstruct sparse attention with independent head tiles; preserve 64-key blocks."""
from pack_rows import HERE, Program, Profile, default_profile, Simulator, gzip, json, sys
import numpy as np

def build(h,indices):
    d=512
    b=64
    sizes=dict(Q=64*d*2,KV=1024*d*2,Sink=64*4,Idx=len(indices)*4,O=64*d*2)
    alloc={a:dict(storage="global",bytes=n,slots=1,lane_stride=0) for a,n in sizes.items()}
    views={a:dict(allocation=a,dtype="uint8",shape=[n],offset=0) for a,n in sizes.items()}
    ops=[]
    def op(kind,**kw):
        ops.append(dict(id=f"o{len(ops)}",depends=[ops[-1]["id"]] if ops else [],kind=kind,**kw))
    def vec(name,n,**kw):op("vector",op=name,elements=n,dtype="float32",**kw)
    def mem(a,ranges,step=0):
        op("memory",allocation=a,ranges=ranges,shift=[step,0,0,0,0],path="l2" if a=="Q" else "kvd",access="write" if a=="O" else "read",request_bytes=1)
    def tsm(n):op("port",port="TSM",bytes=n)
    def reduce(name):
        vec(name,h*(b-1))
        # One full-width shuffle per binary reduction level per head.
        for _ in range(6):vec("shuffle_xor",h*b)
    vec("fill",h*(d+2))
    mem("Q",[[0,h*d*2]],h*d*2)
    tsm(h*d*2)
    for k in range(0,len(indices),b):
        ids=indices[k:k+b]
        mem("Idx",[[k*4,(k+len(ids))*4]])
        vec("compare",b)
        vec("select",b)
        # Same sparse indices may be read by all head CTAs. Model cache contention on the full grid.
        valid=[idx for idx in ids if idx!=-1]
        from collections import Counter
        counts=Counter(valid)
        for occurrence in range(max(counts.values(),default=0)):
            mem("KV",sorted([[idx*d*2,(idx+1)*d*2] for idx,n in counts.items() if n>occurrence]))
        vec("compare",b*d)
        vec("select",b*d)
        tsm(b*d*2)
        vec("compare",h*b)
        vec("select",h*b)
        tsm((h+b)*d*2)
        op("cube",dtype="bfloat16",mnk=[h,b,d])
        vec("mul",h*b)
        reduce("max")
        vec("max",h)
        vec("sub",h)
        vec("exp",h)
        vec("sub",h*b)
        vec("exp",h*b)
        reduce("add")
        vec("mul",h)
        vec("add",h)
        vec("cast",h*b,output_dtype="bfloat16")
        tsm(h*b*2)
        vec("mul",h*d)
        tsm((h*b+b*d)*2)
        op("cube",dtype="bfloat16",mnk=[h,d,b])
    mem("Sink",[[0,h*4]],h*4)
    vec("sub",h)
    vec("exp",h)
    vec("add",h)
    vec("div",h*d)
    vec("cast",h*d,output_dtype="bfloat16")
    tsm(4*h*d)
    mem("O",[[0,h*d*2]],h*d*2)
    for name in ("Q","Sink","O"):
        m=next(o for o in ops if o.get("allocation")==name)
        views[name].update(ranges=m["ranges"],shift=m["shift"],shape=[1])
    return dict(schema="gtsim.region.v2",arch="ppu15",memory_model="effective-byte-hierarchy",
        request_quantum_bytes=1,grid=[64//h,1,1],lanes=1,allocations=alloc,views=views,
        cta=dict(warps=8,register_bytes=4*(h*d+h*b+6*h+b),tsm_bytes=2*(2*h*d+b*d+h*b),source="source fragment and shared buffers"),
        provenance="DeepInfer sparse_attn_kernel: split independent query heads across CTAs",
        assumptions=["Conservative serial service DAG, explicit index reads and one indexed gather per key tile; shared staging and BF16 probability conversion."],
        templates=[dict(id="head",view="O",chunks=1,execution="dag",operations=ops,evidence="ordered online max, sum and BF16 PV for each 64-key block")],
        phases=[dict(id="p",iterations=1,window=1,boundary_reason="one head group",regions=[dict(id="head",template="head",reads=["Q","KV","Idx","Sink"],writes=["O"],depends=[])])])

def bf16(x):
    u=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((u+32767+((u>>16)&1))&np.uint32(0xffff0000)).view(np.float32)

def validate(ids,h):
    rng=np.random.default_rng(471)
    q=bf16(rng.standard_normal((64,512),dtype=np.float32))
    kv=bf16(rng.standard_normal((1024,512),dtype=np.float32))
    sink=rng.standard_normal(64,dtype=np.float32)
    def execute(q,s):
        m=np.full(len(q),-1e30,np.float32)
        z=np.zeros(len(q),np.float32)
        out=np.zeros_like(q)
        for start in range(0,len(ids),64):
            idx=np.full(64,-1)
            active=ids[start:start+64]
            idx[:len(active)]=active
            v=kv[np.maximum(idx,0)].copy()
            v[idx<0]=0
            score=np.einsum("hd,kd->hk",q,v,optimize=False)*np.float32(512**-.5)
            score[:,idx<0]=-np.inf
            new=np.maximum(m,score.max(axis=1))
            alpha=np.exp(m-new)
            w=np.exp(score-new[:,None])
            z=z*alpha+w.sum(axis=1)
            out=out*alpha[:,None]+np.einsum("hk,kd->hd",bf16(w),v,optimize=False)
            m=new
        return bf16(out/(z+np.exp(s-m))[:,None])
    baseline=execute(q,sink)
    tiled=np.concatenate([execute(q[i:i+h],sink[i:i+h]) for i in range(0,64,h)])
    np.testing.assert_array_equal(tiled,baseline)
    return baseline.size

def main(case):
    src=HERE.parents[1]/"tests/data/tile_bundles/coverage/inputs.json"
    ids=json.loads(src.read_bytes())[case]["topk_idxs"]
    results={}
    best=None
    for h in (64,32,16):
        doc=build(h,ids)
        elements=validate(ids,h)
        profile=Profile(default_profile(),model="basic")
        program=Program(doc,profile)
        trace=[]
        def event(e):
            if e["event"]=="service":trace.append([e["cycle"]/1300,e["end"]/1300,list(e["work_cycles"])])
        us=Simulator(program,trace=event,trace_ctas=[0]).run()["microseconds"]
        results[h]=us
        if best is None or us<best[0]:best=(us,h,doc,trace)
    us,h,doc,trace=best
    print(case,results,flush=True)
    for name,data in (("region",doc),("receipt",dict(case=case,us=us,heads=h,candidates=results,trace=trace,matched_outputs=elements))):
        (HERE/f"{case}.heads.{name}.json.gz").write_bytes(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))

if __name__=="__main__":main(sys.argv[1])




