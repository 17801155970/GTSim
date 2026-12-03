"""Route global-to-shared staging copies through the PPU L2 async-copy path.

Keep the copy completion dependency, TSM delivery and all original work.
"""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from gtsim_region_model import Program,Profile,default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_tile import compile_bundle

def retarget(doc):
    changed=[]
    for template in doc["templates"]:
        ops=template["operations"]
        for i,op in enumerate(ops[:-1]):
            if op.get("kind")!="memory" or op.get("access")!="read" or op["path"]!="kvd":
                continue
            delivery=ops[i+1]
            if delivery.get("port")!="TSM" or op["id"] not in delivery["depends"]:
                continue
            op["path"]="l2"
            changed.append((template["id"],op["id"]))
    return changed

def run(case):
    source=ROOT/"tests/data/tile_bundles/coverage"
    raw=(source/(case+".json.gz")).read_bytes()
    inputs=json.loads((source/"inputs.json").read_bytes()).get(case,{})
    profile=Profile(default_profile(),model="basic")
    base=compile_bundle(json.loads(gzip.decompress(raw)),profile,inputs,None)
    print(case,base["schema"],flush=True)
    candidate=copy.deepcopy(base)
    changed=retarget(candidate)
    if not changed:
        print("no staging pairs",case,flush=True)
        return
    restored=copy.deepcopy(candidate)
    declared=set(changed)
    for template in restored["templates"]:
        for op in template["operations"]:
            if (template["id"],op["id"]) in declared:
                assert op["path"]=="l2"
                op["path"]="kvd"
    assert restored==base
    control=Program(base,profile)
    prog=Program(candidate,profile)
    assert control.summary()["work"]==prog.summary()["work"]
    trace=[]
    def event(e):
        if e["event"]=="service":
            trace.append([e["cycle"]/1300,e["end"]/1300,list(e["work_cycles"])])
    baseline=Simulator(control,trace=event,trace_ctas=[0]).run()
    control_trace=trace
    trace=[]
    result=Simulator(prog,trace=event,trace_ctas=[0]).run()
    for name,data in (("region",candidate),("receipt",dict(case=case,before=baseline["microseconds"],control_trace=control_trace,us=result["microseconds"],trace=trace,changed=changed,work=prog.summary()["work"],bundle=hashlib.sha256(raw).hexdigest()))):
        (HERE/f"{case}.{name}.json.gz").write_bytes(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))
    print(case,len(changed),result["microseconds"],flush=True)

if __name__=="__main__":
    run(sys.argv[1])

