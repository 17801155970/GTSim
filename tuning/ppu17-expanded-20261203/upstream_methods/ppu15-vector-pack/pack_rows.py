"""Pack independent, identical vector region DAGs across rows in one CTA."""
import copy
import gzip
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"scripts"))
from gtsim_region_model import Program,Profile,default_profile
from gtsim_region_runtime import Simulator

def pack(doc,width):
    templates={t["id"]:t for t in doc["templates"]}
    groups=[]
    for phase in doc["phases"]:
        rename={}
        packed=[]
        batch=[]
        def flush():
            if not batch:return
            first=batch[0]
            if len(batch)>1:
                template=templates[first["template"]]
                groups.append([r["id"] for r in batch])
                for op in template["operations"]:
                    op["elements"]*=len(batch)
                for r in batch[1:]:
                    rename[r["id"]]=first["id"]
                    del templates[r["template"]]
                for key in ("reads","writes"):
                    first[key]=list(dict.fromkeys(v for r in batch for v in r[key]))
                first["depends"]=[edge for r in batch for edge in r["depends"]]
            packed.append(first)
            batch.clear()
        for region in phase["regions"]:
            t=templates[region["template"]]
            ops=t["operations"]
            if not ops or t["chunks"]!=1 or any(op["kind"]!="vector" or op.get("repeat",1)!=1 for op in ops):
                flush()
                packed.append(region)
                continue
            if batch:
                ids={r["id"] for r in batch}
                if (len(batch)>=width or ops!=templates[batch[0]["template"]]["operations"]
                    or any(e["region"] in ids and e["distance"]==0 for e in region["depends"])):
                    flush()
            batch.append(region)
        flush()
        for r in packed:
            deps={}
            for edge in r["depends"]:
                edge["region"]=rename.get(edge["region"],edge["region"])
                k=tuple(edge[x] for x in ("region","view","distance","event","lanes"))
                deps[k]=edge
            r["depends"]=list(deps.values())
        phase["regions"]=packed
    doc["templates"]=list(templates.values())
    return groups

def main(case):
    folders=[("ppu15-async-stage",case+".region.json.gz"),("ppu15-direct-copy",case+".region.json.gz")]
    path=next(HERE.parent/d/f for d,f in folders if (HERE.parent/d/f).exists())
    original=json.loads(gzip.decompress(path.read_bytes()))
    profile=Profile(default_profile(),model="basic")
    reference=Program(original,profile).summary()["work"]
    results={}
    winner=None
    for w in (4,16,64):
        doc=copy.deepcopy(original)
        groups=pack(doc,w)
        if not groups:continue
        p=Program(doc,profile)
        actual=p.summary()["work"]
        assert all(actual.get(k)==reference.get(k) for k in actual.keys()|reference.keys() if k!="executed_elements")
        assert actual.get("executed_elements",0)<=reference.get("executed_elements",0)
        trace=[]
        def event(e):
            if e["event"]=="service":
                trace.append([e["cycle"]/1300,e["end"]/1300,list(e["work_cycles"])])
        us=Simulator(p,trace=event,trace_ctas=[0]).run()["microseconds"]
        results[w]=us
        if winner is None or us<winner[0]:winner=(us,w,doc,trace,groups)
    if not winner:
        print(case,"no eligible rows",flush=True)
        return
    us,w,doc,trace,groups=winner
    print(case,w,results,flush=True)
    for suffix,data in (("region",doc),("receipt",dict(case=case,us=us,width=w,candidates=results,trace=trace,groups=groups))):
        (HERE/f"{case}.{suffix}.json.gz").write_bytes(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))

if __name__=="__main__":
    main(sys.argv[1])

