"""Resume incomplete, currently idle cases after orchestration failures."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
from pathlib import Path
import subprocess
import sys
import time
import baseline_tools as core

ROOT=Path(__file__).resolve().parent


def resume(spec):
    folder=ROOT/'source-runs'/spec['name'];folder.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return spec['name'],'active; left to existing worker'
        if (folder/'result.json').exists():return spec['name'],'complete'
        fcntl.flock(lock,fcntl.LOCK_UN)
    # The child acquires the same lock before checking/resuming its receipts.
    logpath=folder/('recovery-'+str(time.time_ns())+'.log')
    with logpath.open('w') as log:
        p=subprocess.run([sys.executable,str(ROOT/'run_sources.py'),'--case',spec['name'],'--resume'],stdout=log,stderr=subprocess.STDOUT)
    return spec['name'],p.returncode


if __name__=='__main__':
    plan=[s for s in core.read(ROOT/'plan.json') if s['group'] in ('gemm','attention')]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(resume,s) for s in plan]):print(*f.result(),flush=True)
