"""Independently replay each selected explicit tile program and verify its recorded timing."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from publish_tiling import collect,HERE
pairs,_=collect()
with tempfile.TemporaryDirectory() as directory:
    for row in pairs["rows"]:
        if not row["region"]:continue
        p=Path(directory)/"timing.json"
        subprocess.run([sys.executable,str(HERE.parents[1]/"scripts/gtsim_region.py"),str(HERE/row["region"]),"--model","basic","--report",str(p)],check=True,stdout=subprocess.DEVNULL)
        assert json.loads(p.read_bytes())["microseconds"]==row["after"]
        print(row["case"],row["after"],flush=True)
