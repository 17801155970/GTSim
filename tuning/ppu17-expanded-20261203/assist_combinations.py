"""Run ready combination cases independently; share the coordinator's case lock."""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from combine_panels import ROOT, core, execute

def run(name):
    spec=next(s for s in core.read(ROOT/'plan.json') if s['name']==name)
    panel=core.read(ROOT/'runs'/name/'candidates/prior_best/schedule.json')['mode']
    return execute(spec,panel)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        for f in as_completed([pool.submit(run,name) for name in sys.argv[1:]]):print(f.result(),flush=True)
