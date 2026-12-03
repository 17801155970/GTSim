"""Replay source-built candidates with this checkout, recording CTA 0 service intervals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
JOBS={
    "forward": [("attention_forward",c,c) for c in ("gqa","sink","sink128","varlen","sparse1","sparse2")],
    "backward": [("backward",c,"bwd-"+c) for c in ("gqa_sink","gqa_sink_window","mha_sink","mha_sink_window","gqa","gqa_varlen","mha_bhsd","mha_bshd")],
    "decode": [("decode","","decode"),("moe","","moe"),("sparse_gemm","","rebuilt_sparse")],
    "quant": [("quantized",c,c) for c in ("kimi-prefill","deepseek-prefill","mimo-prefill","kimi-decode","deepseek-decode","mimo-decode","mxfp4")],
    "bf16": [("bf16","","bf16"),("bf16_pipeline","","bf16")],
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=JOBS)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(ROOT/"scripts"))
    import gtsim_region_runtime as runtime
    original=runtime.Simulator
    for script,case,folder in JOBS[args.group]:
        out=args.out.resolve()/folder
        out.mkdir(exist_ok=True,parents=True)
        counter=0
        class Traced(original):
            def __init__(self,program):
                self.intervals={}
                def event(e):
                    if e["event"]!="service": return
                    for name in e["work_cycles"]:
                        if name.startswith("private:"): continue
                        lane=self.intervals.setdefault(name.split(":")[-1],[])
                        a,b=e["cycle"]/1300,e["end"]/1300
                        if lane and abs(lane[-1][1]-a)<1e-10: lane[-1][1]=b
                        else: lane.append([a,b])
                super().__init__(program,trace=event,trace_ctas=[0])
            def run(self):
                nonlocal counter
                r=super().run()
                if script!="quantized":
                    tr=dict(end=r["microseconds"],lanes=self.intervals)
                    (out/f"{script}-{counter}.trace.json").write_text(json.dumps(tr,separators=(",",":")))
                counter+=1
                return r
        runtime.Simulator=Traced
        # Generators import the runtime through sparse_gemm.
        if "sparse_gemm" in sys.modules:sys.modules["sparse_gemm"].Simulator=Traced
        path=HERE/(script+".py")
        sys.argv=[str(path),*([case] if case else []),str(out)]
        runpy.run_path(str(path),run_name="__main__")


if __name__=="__main__":
    main()
