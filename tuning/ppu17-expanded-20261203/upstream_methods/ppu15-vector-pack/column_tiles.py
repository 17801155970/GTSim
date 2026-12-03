"""Column-tile independent GEMM outputs, keeping each 32-wide scaled partial in order."""
from head_tiles import HERE, Program, Profile, default_profile, Simulator, gzip, json, np, sys, bf16

def build(n,k,bn,fp4):
    m,bk=32,32
    groups=k//bk
    packed=2 if fp4 else 1
    span=lambda rows,stride,width:[[j*stride,j*stride+width] for j in range(rows)]
    sizes=dict(A=m*k,B=n*k//packed,SA=m*groups,SB=(n if fp4 else n//32)*groups,C=2*m*n)
    alloc={a:dict(storage="global",bytes=v,slots=1,lane_stride=0) for a,v in sizes.items()}
    v={}
    for a,rows,stride,width,x,it in (
        ("A",m,k,bk,0,bk),("B",bn,k//packed,bk//packed,bn*k//packed,bk//packed),
        ("SA",m,groups,1,0,1),("SB",bn if fp4 else bn//32,groups,1,(bn if fp4 else bn//32)*groups,1),
        ("C",m,2*n,2*bn,2*bn,0)):
        v[a]=dict(allocation=a,offset=0,shape=[1],dtype="uint8",ranges=span(rows,stride,width),shift=[x,0,0,it,0])
    alloc["acc"]=dict(storage="register",bytes=4*m*bn,slots=1,lane_stride=0)
    v["acc"]=dict(allocation="acc",shape=[m,bn],dtype="float32",offset=0)
    phases=[]
    templates=[]
    ops=[]
    def op(kind,**kw):ops.append(dict(id=f"o{len(ops)}",kind=kind,depends=[ops[-1]["id"]] if ops else [],**kw))
    def mem(a):
        op("memory",allocation=a,ranges=v[a]["ranges"],shift=v[a]["shift"],path="l2" if a in ("A","B") else "kvd",access="write" if a=="C" else "read",request_bytes=1)
    def vec(f,count,**kw):op("vector",op=f,elements=count,dtype="float32",**kw)
    def tsm(size):op("port",port="TSM",bytes=size)
    def phase(name,count,reads,writes):
        templates.append(dict(id=name,view=writes[0],chunks=1,execution="dag",operations=ops.copy(),evidence="source-ordered scaled 32-wide K partials"))
        phases.append(dict(id=name,iterations=count,window=1,boundary_reason="ordered accumulation",regions=[dict(id=name,template=name,reads=reads,writes=writes,depends=[])]))
        ops.clear()
    vec("fill",m*bn)
    phase("init",1,[],["acc"])
    mem("A");tsm(m*bk)
    mem("B");tsm(bn*bk//packed)
    if fp4:
        tsm(bn*bk//2)
        op("vector",op="cast",dtype="float4_e2m1fn",elements=bn*bk,output_dtype="float32")
        vec("cast",bn*bk,output_dtype="float8_e4m3")
        tsm(bn*bk)
    mem("SA");vec("cast",m)
    mem("SB");vec("cast",bn)
    vec("fill",m*bn)
    tsm((m+bn)*bk)
    op("cube",dtype="float8_e4m3",mnk=[m,bn,bk])
    vec("mul",m*bn);vec("mul",m*bn);vec("add",m*bn)
    phase("dot",groups,["A","B","SA","SB","acc"],["acc"])
    vec("cast",m*bn,output_dtype="bfloat16");tsm(4*m*bn);mem("C")
    phase("store",1,["acc"],["C"])
    return dict(schema="gtsim.region.v2",arch="ppu15",memory_model="effective-byte-hierarchy",request_quantum_bytes=1,
                grid=[n//bn,1,1],lanes=1,cta=dict(warps=4,register_bytes=8*m*bn+4*(m+bn),tsm_bytes=(m+bn)*bk+bn*bk//packed+2*m*bn,source="explicit single-stage tile"),
                assumptions=["Explicit single-stage per CTA; UE8M0 scales represented by one-byte loads and conversion service."],provenance="DeepInfer FP4/FP8 source GEMM with independent N tiles",allocations=alloc,views=v,templates=templates,phases=phases)

def validate(n,k,bn,fp4):
    rng=np.random.default_rng(820)
    # Representable values in both target formats; vary scales on every row and K block.
    a=rng.integers(-2,3,(32,k)).astype("f")
    b=rng.integers(-2,3,(n,k)).astype("f")
    sa=np.exp2(rng.integers(-3,4,(32,k//32))).astype("f")
    sb=np.exp2(rng.integers(-3,4,(n if fp4 else n//32,k//32))).astype("f")
    def block(low,high):
        out=np.zeros((32,high-low),"f")
        for j in range(k//32):
            s=slice(j*32,(j+1)*32)
            tile=a[:,s]@b[low:high,s].T
            rows=np.arange(low,high)
            out+=tile*sa[:,j,None]*sb[rows if fp4 else rows//32,j]
        return bf16(out)
    ref=block(0,n)
    np.testing.assert_array_equal(np.concatenate([block(i,i+bn) for i in range(0,n,bn)],axis=1),ref)
    return ref.size

def main(case):
    n,k=(2304,5120) if case.endswith("expert") else (128,128)
    fp4="fp4" in case
    best=None
    results={}
    for bn in (128,64,32):
        doc=build(n,k,bn,fp4)
        elements=validate(n,k,bn,fp4)
        prog=Program(doc,Profile(default_profile(),model="basic"))
        assert prog.summary()["work"]["useful_flops"]==2*32*n*k+3*32*n*(k//32)
        trace=[]
        def event(e):
            if e["event"]=="service":trace.append([e["cycle"]/1300,e["end"]/1300,list(e["work_cycles"])])
        us=Simulator(prog,trace=event,trace_ctas=[0]).run()["microseconds"]
        results[bn]=us
        if best is None or us<best[0]:best=(us,bn,doc,trace)
    us,bn,doc,trace=best
    print(case,results,flush=True)
    for key,data in (("region",doc),("receipt",dict(case=case,us=us,bn=bn,candidates=results,trace=trace,matched_outputs=elements))):
        (HERE/f"{case}.cols.{key}.json.gz").write_bytes(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))
if __name__=="__main__":main(sys.argv[1])


