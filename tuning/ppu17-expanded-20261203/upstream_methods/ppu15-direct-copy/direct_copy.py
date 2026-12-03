"""Fuse global/TSM/fragment copy pairs in single-iteration activation quantizers."""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from gtsim_region_tile import compile_bundle
from gtsim_region_model import Program, Profile, default_profile
from gtsim_region_runtime import Simulator

def fuse(doc,direction):
    phase,=doc["phases"]
    assert phase["iterations"]==1
    regions=phase["regions"]
    templates={t["id"]:t for t in doc["templates"]}
    for i,(a,b) in enumerate(zip(regions,regions[1:])):
        if len(a["writes"])!=1 or a["writes"]!=b["reads"] or len(a["reads"])!=1 or len(b["writes"])!=1:
            continue
        ta,tb=templates[a["template"]],templates[b["template"]]
        ops=ta["operations"]+tb["operations"]
        if [o.get("port",o["kind"]) for o in ops]!=(["memory","TSM","TSM"] if direction=="read" else ["TSM","TSM","memory"]):
            continue
        mem=next(o for o in ops if o["kind"]=="memory")
        if mem["access"]!=direction or not any(e["region"]==a["id"] for e in b["depends"]):
            continue
        views=[doc["views"][v] for v in (a["reads"][0],a["writes"][0],b["writes"][0])]
        size=[sum(y-x for x,y in v["ranges"]) for v in views]
        assert size[0]==size[1]==size[2]==sum(o["bytes"] for o in ops if o["kind"]=="port")//2
        assert all(t["chunks"]==1 for t in (ta,tb))
        # A byte-distinguishing payload checks both strided external mapping and local copy order.
        payload=np.arange(size[0],dtype=np.int64)
        external=views[0 if direction=="read" else 2]["ranges"]
        assert mem["ranges"]==external
        addr=np.concatenate([np.arange(x,y) for x,y in external])
        assert len(np.unique(addr))==len(payload)
        direct=np.zeros(addr.max()+1,dtype=np.int64)
        staged=np.zeros_like(direct)
        direct[addr]=payload
        staged[addr]=payload.copy().copy()
        assert np.array_equal(staged,direct)
        tb["operations"]=[dict(mem,id="o0",depends=[])]
        b["reads"]=a["reads"]
        b["depends"]=a["depends"]+[e for e in b["depends"] if e["region"]!=a["id"]]
        for r in regions[i+2:]:
            for edge in r["depends"]:
                if edge["region"]==a["id"]:
                    edge["region"]=b["id"]
            r["depends"]=[dict(pairs) for pairs in dict.fromkeys(tuple(sorted(edge.items())) for edge in r["depends"])]
        del regions[i]
        doc["templates"].remove(ta)
        return True
    return False

def run(case):
    source=ROOT/"tests/data/tile_bundles/coverage"
    raw=(source/(case+".json.gz")).read_bytes()
    profile=Profile(default_profile(),model="basic")
    base=compile_bundle(json.loads(gzip.decompress(raw)),profile,{},None)
    results={}
    documents={}
    for mode in ("baseline","read","write","both"):
        doc=copy.deepcopy(base)
        changes=[side for side in ("read","write") if mode in (side,"both") and fuse(doc,side)]
        if mode!="baseline" and not changes:
            continue
        prog=Program(doc,profile)
        work=prog.summary()["work"]
        if mode=="baseline":
            expected=work
        assert {k:v for k,v in work.items() if "TSM" not in k}=={k:v for k,v in expected.items() if "TSM" not in k}
        trace=[]
        def event(e):
            if e["event"]=="service":
                trace.append([e["cycle"]/1300,e["end"]/1300,list(e["work_cycles"])])
        r=Simulator(prog,trace=event,trace_ctas=[0]).run()
        documents[mode]=doc
        results[mode]=dict(us=r["microseconds"],work=work,changes=changes,trace=trace)
    winner=min(results,key=lambda k:results[k]["us"])
    return_doc=documents[winner]
    print(case,winner,results["baseline"]["us"],results[winner]["us"],flush=True)
    return return_doc,dict(case=case,bundle=hashlib.sha256(raw).hexdigest(),best=winner,candidates=results)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("out",type=Path)
    a=p.parse_args()
    doc,result=run(a.case)
    a.out.write_bytes(gzip.compress(json.dumps(result).encode(),mtime=0))
    a.out.with_name(a.case+".region.json.gz").write_bytes(gzip.compress(json.dumps(doc).encode(),mtime=0))


