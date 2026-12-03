"""Bounded small-case queue; shares per-case locks with the main campaign."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import subprocess
import sys
import baseline_tools as core

ROOT=Path(__file__).resolve().parent


def run(spec):
    folder=ROOT/'runs'/spec['name'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return spec['name'],'already complete'
    with (folder/'assist.log').open('w') as log:
        result=subprocess.run([sys.executable,str(ROOT/'run_expanded.py'),'--case',spec['name'],'--resume'],stdout=log,stderr=subprocess.STDOUT)
    return spec['name'],result.returncode


if __name__=='__main__':
    # Opposite ordering leaves attention to the original queue, without changing
    # simulation concurrency. This is host process parallelism only.
    plan=sorted((s for s in core.read(ROOT/'plan.json') if s['group']!='attention'),key=lambda s:s['name'],reverse=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(run,s) for s in plan]):print(*future.result(),flush=True)
