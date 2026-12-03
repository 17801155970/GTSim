"""Evaluate an additional four-column CTA panel on the same logical grid."""
from attention_forward import build, Profile, default_profile, Simulator
import json
import sys
from pathlib import Path

for case in ("gqa","sink","sink128","varlen","sparse1","sparse2"):
    out=Path(sys.argv[1])/case
    out.mkdir(parents=True,exist_ok=True)
    grid,fixture=build(case,Profile(default_profile(),model="basic"),4)
    lanes={}
    def event(e):
        if e["event"]=="service":
            for key in e["work_cycles"]:
                if not key.startswith("private:"):
                    lanes.setdefault(key.split(":")[-1],[]).append([e["cycle"]/1300,e["end"]/1300])
    result=Simulator(grid,trace=event,trace_ctas=[0]).run()
    result.update(work=grid.work,ctas=grid.ctas,fixture=fixture)
    (out/"panel-4.json").write_text(json.dumps(result))
    (out/"panel-4.trace.json").write_text(json.dumps(dict(end=result["microseconds"],lanes=lanes)))
