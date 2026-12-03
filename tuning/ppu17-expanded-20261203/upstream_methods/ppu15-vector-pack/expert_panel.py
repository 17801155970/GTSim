"""Stage a K panel and reuse it across ordered, separately scaled 32-wide products."""
from preload import *
def experiment():
    k,n=5120,2304
    results={}
    best=None
    for bn,panel in ((64,128),(32,256),(32,512),(32,1024),(16,1024)):
        doc=preload(build(n,k,bn,True),bn,True)
        tiles=doc["phases"][0]["regions"][1:]
        doc["phases"][0]["regions"]=doc["phases"][0]["regions"][:1]
        inner=doc["templates"][1]["operations"]
        ops=[]
        for j in range(panel//32):
            for raw in inner:
                op=copy.deepcopy(raw)
                op.update(id=f"o{len(ops)}",depends=[ops[-1]["id"]] if ops else [])
                ops.append(op)
        doc["templates"][1]["operations"]=ops
        reg=doc["phases"][1]["regions"][0]
        reg["depends"]=[dict(region=r["id"],distance=0,lanes="same",view=r["writes"][0],event="complete",reason="staged K panel available") for r in tiles]
        doc["phases"][1].update(iterations=k//panel,regions=tiles+[reg])
        extra=0
        for a,rows,stride,size in (("A",32,k,panel),("B",bn,k//2,panel//2),("SA",32,k//32,panel//32),("SB",bn,k//32,panel//32)):
            x=0 if a in ("A","SA") else rows*stride
            view=doc["views"][a+"pre"]
            ranges=[[i*stride,i*stride+size] for i in range(rows)]
            shift=[x,0,0,size,0]
            view.update(ranges=ranges,shift=shift)
            slot=doc["allocations"][a+"tile"]
            extra+=rows*size-slot["bytes"]
            slot["bytes"]=rows*size
            doc["views"][a+"tile"]["shape"]=[rows*size]
            t=next(t for t in doc["templates"] if t["id"]==a+"pre")
            t["operations"][0].update(ranges=ranges,shift=shift)
            t["operations"][1]["bytes"]=rows*size
            assert ranges[-1][1]+(k//panel-1)*size+(n//bn-1)*x<=doc["allocations"][a]["bytes"]
        doc["cta"]["tsm_bytes"]+=extra
        p=Program(doc,Profile(default_profile(),model="basic"))
        assert p.summary()["work"]["useful_flops"]==2*32*n*k+3*32*n*(k//32)
        validate(n,k,bn,True)
        trace=[]
        def event(e):
            if e["event"]=="service":trace.append([e["cycle"]/1300,e["end"]/1300,list(e["work_cycles"])])
        us=Simulator(p,trace=event,trace_ctas=[0]).run()["microseconds"]
        key=f"N{bn}-K{panel}"
        print(key,us,flush=True)
        results[key]=us
        if best is None or us<best[0]:best=(us,key,doc,trace)
    us,key,doc,trace=best
    for suffix,data in (("region",doc),("receipt",dict(case="gemm_fp4_expert",us=us,key=key,candidates=results,trace=trace))):
        (HERE/f"gemm_fp4_expert.preload.{suffix}.json.gz").write_bytes(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))
if __name__=="__main__":experiment()

