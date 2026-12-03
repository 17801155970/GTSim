"""Replay frozen tile programs with the current checkout and collect CTA 0 intervals."""
import gzip
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from gtsim_region_model import Program, Profile, default_profile
from gtsim_region_runtime import Simulator

def main():
    source, output = map(Path, sys.argv[1:])
    doc = json.loads(gzip.decompress(source.read_bytes()))
    lanes = {}
    def event(e):
        if e["event"] == "service":
            for key in e["work_cycles"]:
                if key.startswith("private:"):
                    continue
                lane = lanes.setdefault(key.split(":")[-1], [])
                start, end = e["cycle"]/1300, e["end"]/1300
                if lane and abs(lane[-1][1]-start)<1e-10:
                    lane[-1][1] = end
                else:
                    lane.append([start,end])
    program = Program(doc, Profile(default_profile(), model="basic"))
    result = Simulator(program,trace=event,trace_ctas=[0]).run()
    output.write_text(json.dumps(dict(us=result["microseconds"], lanes=lanes)))

if __name__ == "__main__":
    main()
