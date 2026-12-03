"""Time the 13 slide rows from their semantic bundles on the same PPU1.5 profile."""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
from frozen import HERE, Program, Profile, Simulator, default_profile
from gtsim_region_tile import compile_bundle
from gtsim_templates import coordinates

CASES="act_fp8 act_fp8_qdq act_fp8_hidden act_fp4_qdq act_fp4_latent_qdq gemm_fp8 gemm_fp4 gemm_fp4_expert sparse_window sparse_compressed sparse_dynamic mhc_sinkhorn mhc_dynamic".split()

def run(case,out,resume=False):
    source=HERE.parents[1]/"tests/data/tile_bundles/coverage"
    raw=(source/(case+".json.gz")).read_bytes()
    inputs=json.loads((source/"inputs.json").read_bytes()).get(case,{})
    profile=Profile(default_profile(),model="basic")
    base=compile_bundle(json.loads(gzip.decompress(raw)),profile,inputs,None)
    runs={}
    record=out/(case+".json")
    if resume:
        runs=json.loads(record.read_bytes())["us"]
    for mode in (("early-load",) if resume else ("source","panel-4","window-2","early-load")):
        doc=copy.deepcopy(base)
        if mode=="panel-4":
            doc["swizzle"]=4
        if mode=="window-2":
            for phase in doc.get("phases",[]):
                phase["window"]=min(phase.get("window",1),2)
        if mode=="early-load":
            from load_order import schedule
            edits=schedule(doc)
        program=Program(doc,profile)
        points={coordinates(j,doc["grid"],doc.get("swizzle",0)) for j in range(program.ctas)}
        assert len(points)==program.ctas
        stats=program.summary()["work"]
        if mode!="source":
            assert stats==Program(base,profile).summary()["work"]
        else:
            reference=stats
        timing=Simulator(program).run()
        runs[mode]=timing["microseconds"]
        row=dict(case=case,grid=doc["grid"],ctas=program.ctas,sha256=hashlib.sha256(raw).hexdigest(),work=stats,us=runs)
        (out/(case+".json")).write_text(json.dumps(row,indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case",choices=CASES)
    ap.add_argument("out",type=Path)
    ap.add_argument("--resume-load",action="store_true")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.case,args.out,args.resume_load)

