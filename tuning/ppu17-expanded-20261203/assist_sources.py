"""Two bounded GEMM workers alongside the Attention source-preparation queue."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import argparse
import subprocess
import sys
import baseline_tools as core

ROOT=Path(__file__).resolve().parent


def run(spec):
    folder=ROOT/'source-runs'/spec['name'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return spec['name'],'already complete'
    with (folder/'assist.log').open('w') as log:
        p=subprocess.run([sys.executable,str(ROOT/'run_sources.py'),'--case',spec['name'],'--resume'],stdout=log,stderr=subprocess.STDOUT)
    return spec['name'],p.returncode


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--forward',action='store_true');args=parser.parse_args()
    plan=sorted((s for s in core.read(ROOT/'plan.json') if s['group']=='gemm'),key=lambda s:s['name'],reverse=not args.forward)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for f in as_completed([pool.submit(run,s) for s in plan]):print(*f.result(),flush=True)
