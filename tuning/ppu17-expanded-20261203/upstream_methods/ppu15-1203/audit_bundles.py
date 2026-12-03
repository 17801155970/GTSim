"""Record semantic bundle entry points, launch domains and frontend validation outcomes."""
import gzip
import hashlib
import json
from pathlib import Path
from frozen import HERE, Program, Profile, default_profile
from gtsim_region_tile import compile_bundle

root=HERE.parents[1]/"tests/data/tile_bundles/coverage"
cases=json.loads((root/"cases.json").read_bytes())
inputs=json.loads((root/"inputs.json").read_bytes())
profile=Profile(default_profile(),model="basic")
report={}
for name,case in cases.items():
    if not name.startswith(("mhc_post","mhc_pre","mha_","gqa_","gemm_splitk")):
        continue
    bundle=(root/f"{name}.json.gz").read_bytes()
    record=dict(factory=case["factory"],kwargs=case.get("kwargs"),source=case["source"],bundle_sha256=hashlib.sha256(bundle).hexdigest())
    try:
        doc=compile_bundle(json.loads(gzip.decompress(bundle)),profile,inputs.get(name,{}),None)
        program=Program(doc,profile)
        record.update(grid=doc["grid"],ctas=program.ctas,schema=doc["schema"],validated=True)
    except (ValueError,RuntimeError,KeyError) as exc:
        record.update(validated=False,error=str(exc))
    report[name]=record
    (HERE/"evidence/bundles.json").write_text(json.dumps(report,indent=2))
