"""Try a narrower overlap window while preserving every operation and dependency."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--width",type=int,choices=(1,2),default=2)
    args=p.parse_args()
    doc=json.loads(args.baseline.read_bytes())
    phases=[phase for phase in doc.get("phases",[]) if phase["window"]>args.width]
    if phases:
        for phase in phases:
            phase["window"]=args.width
        args.output.mkdir(exist_ok=True,parents=True)
        path=args.output/f"window-{args.width}.region.json"
        path.write_text(json.dumps(doc))
        runner=Path(__file__).resolve().parents[2]/"scripts/gtsim_region.py"
        subprocess.run([sys.executable,str(runner),str(path),"--report",str(args.output/f"window-{args.width}.json")],check=True)

