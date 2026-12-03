"""Compile the branch's semantic MHA bundles, validate full-grid work and sweep CTA order."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
from frozen import Program, Profile, default_profile, Simulator, HERE
from gtsim_region_tile import compile_bundle

out=Path(sys.argv[1])
for layout in ("bhsd","bshd"):
    bundle=HERE.parents[1]/"tests/data/tile_bundles/coverage"/f"mha_fwd_{layout}.json.gz"
    raw=bundle.read_bytes()
    profile=Profile(default_profile(),model="basic")
    doc=compile_bundle(json.loads(gzip.decompress(raw)),profile,{},None)
    for panel in (0,4,16,32):
        candidate=copy.deepcopy(doc)
        candidate["swizzle"]=panel
        p=Program(candidate,profile)
        if panel==0:
            work=p.summary()["work"]
        assert p.ctas==64 and p.summary()["work"]==work
        lanes={}
        def event(e):
            if e["event"]=="service":
                for key in e["work_cycles"]:
                    if not key.startswith("private:"):
                        lanes.setdefault(key.split(":")[-1],[]).append([e["cycle"]/1300,e["end"]/1300])
        result=Simulator(p,trace=event,trace_ctas=[0]).run()
        (out/f"semantic-{layout}-{panel}.json").write_text(json.dumps(dict(us=result["microseconds"],lanes=lanes,work=work,bundle_sha256=hashlib.sha256(raw).hexdigest())))

