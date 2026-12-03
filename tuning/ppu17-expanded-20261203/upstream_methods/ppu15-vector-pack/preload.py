"""Stage complete small K matrices once; keep exact K=32 scaling and accumulation."""
from column_tiles import *
import copy

def preload(doc,bn,fp4):
    # Applicable only to the fixed M=32, N=K=128 input; split N into independent CTAs.
    m,k,n=32,128,128
    orig=doc["templates"][1]["operations"]
    alloc=doc["allocations"]
    views=doc["views"]
    regs=[]
    templates=[]
    for a,rows,stride,width,step in (("A",m,k,k,0),("B",bn,k//(2 if fp4 else 1),k//(2 if fp4 else 1),bn*k//(2 if fp4 else 1)),
                                      ("SA",m,4,4,0),("SB",bn if fp4 else bn//32,4,4,(bn if fp4 else bn//32)*4)):
        size=rows*width
        view=a+"pre"
        slot=a+"tile"
        views[view]=dict(allocation=a,offset=0,shape=[1],dtype="uint8",ranges=[[j*stride,j*stride+width] for j in range(rows)],shift=[step,0,0,0,0])
        alloc[slot]=dict(storage="tsm",bytes=size,slots=1,lane_stride=0)
        views[slot]=dict(allocation=slot,offset=0,shape=[size],dtype="uint8")
        ops=[dict(id="o0",kind="memory",depends=[],access="read",allocation=a,ranges=views[view]["ranges"],shift=views[view]["shift"],path="l2",request_bytes=1),
             dict(id="o1",kind="port",port="TSM",bytes=size,depends=["o0"])]
        templates.append(dict(id=view,view=slot,execution="dag",chunks=1,operations=ops,evidence="preload complete K range into retained tile"))
        regs.append(dict(id=view,template=view,reads=[view],writes=[slot],depends=[]))
    doc["phases"][0]["regions"].extend(regs)
    dot=[]
    for op in orig:
        if op["kind"]=="memory":
            if op["allocation"] in ("SA","SB"):
                op=dict(kind="port",port="TSM",bytes=m if op["allocation"]=="SA" else (bn if fp4 else bn//32))
            else:continue
        else:op=copy.deepcopy(op)
        # Keep original staging costs as a conservative allowance for local re-layout.
        op.update(id=f"o{len(dot)}",depends=[dot[-1]["id"]] if dot else [])
        dot.append(op)
    doc["templates"][1]["operations"]=dot
    doc["phases"][1]["regions"][0]["reads"]=[a+"tile" for a in ("A","B","SA","SB")]+["acc"]
    doc["templates"].extend(templates)
    doc["cta"]["tsm_bytes"]+=sum(alloc[a+"tile"]["bytes"] for a in ("A","B","SA","SB"))
    return doc

def experiment(case):
    fp4=case=="gemm_fp4"
    assert case in ("gemm_fp4","gemm_fp8")
    results={}
    best=None
    for bn in (128,64,32):
        doc=preload(build(128,128,bn,fp4),bn,fp4)
        validate(128,128,bn,fp4)
        p=Program(doc,Profile(default_profile(),model="basic"))
        w=p.summary()["work"]
        assert w["useful_flops"]==2*32*128*128+3*32*128*4
        trace=[]
        def event(e):
            if e["event"]=="service":trace.append([e["cycle"]/1300,e["end"]/1300,list(e["work_cycles"])])
        us=Simulator(p,trace=event,trace_ctas=[0]).run()["microseconds"]
        results[bn]=us
        if best is None or us<best[0]:best=(us,bn,doc,trace)
    us,bn,doc,trace=best
    print(case,results)
    for key,data in (("region",doc),("receipt",dict(case=case,us=us,bn=bn,candidates=results,trace=trace))):
        (HERE/f"{case}.preload.{key}.json.gz").write_bytes(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))
if __name__=="__main__":experiment(sys.argv[1])
