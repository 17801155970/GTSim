"""Replay the unmodified upstream source schedule and compare the saved fork candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

def replay(task):
    root, after, case = task
    sys.path.insert(0,str(root/"scripts"))
    from gtsim_region_tile import compile_bundle
    from gtsim_region_model import Program,Profile,default_profile
    from gtsim_region_runtime import Simulator
    folder=root/"tests/data/tile_bundles/coverage"
    raw=(folder/(case+".json.gz")).read_bytes()
    inputs=json.loads((folder/"inputs.json").read_bytes()).get(case,{})
    profile=Profile(default_profile(),model="basic")
    doc=compile_bundle(json.loads(gzip.decompress(raw)),profile,inputs,None)
    p=Program(doc,profile)
    timing=Simulator(p).run()
    ref=json.loads((after/(case+".json")).read_bytes())
    assert ref["sha256"]==hashlib.sha256(raw).hexdigest() and ref["grid"]==doc["grid"]
    times=ref["us"]
    return dict(case=case,grid=doc["grid"],bundle=ref["sha256"],work_matches=p.summary()["work"]==ref["work"],before=timing["microseconds"],cycles=timing["cycles"],after=min(times.values()),selected=min(times,key=times.get))

if __name__=="__main__":
    import subprocess
    args=argparse.ArgumentParser()
    args.add_argument("upstream_root",type=Path)
    args.add_argument("output",type=Path)
    opts=args.parse_args()
    fork=Path(__file__).resolve().parents[2]
    baseline="9bc05088c72f557938bdbb8edd631d365c1d980e"
    for folder in ("scripts","configs","tests/data/tile_bundles/coverage"):
        entries=subprocess.check_output(["git","ls-tree","-r",baseline,"--",folder],cwd=fork,text=True).splitlines()
        for entry in entries:
            meta,name=entry.split("\t",1)
            expected=meta.split()[2]
            data=(opts.upstream_root/name).read_bytes()
            oid=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            if oid!=expected and not name.endswith(".gz"):
                data=data.replace(b"\r\n",b"\n")
                oid=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            if oid!=expected:
                raise ValueError("Upstream snapshot differs: "+name)
    after=Path(__file__).resolve().parent/"evidence/slide"
    jobs=[(opts.upstream_root.resolve(),after,p.stem) for p in sorted(after.glob("*.json"),key=lambda p:p.stem!="sparse_compressed")]
    from concurrent.futures import as_completed
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(replay,j) for j in jobs]):
            row=future.result()
            rows.append(row)
            print(row["case"],row["before"],row["after"],flush=True)
            opts.output.write_text(json.dumps(dict(upstream="9bc05088c72f557938bdbb8edd631d365c1d980e",optimized="e6a53c68e4355699142ff54a9f8f242a942fef71",rows=sorted(rows,key=lambda r:r["case"])),indent=2))


