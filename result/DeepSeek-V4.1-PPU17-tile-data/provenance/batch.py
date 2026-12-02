import concurrent.futures,json,subprocess,sys,time
from pathlib import Path
root=Path('/home/wch/work/ppu/deepseek-ppu17-20261203')
sim=Path('/home/wch/work/ppu/deepseek-gtsim-audit-BWNB9O/sim')
sys.path.insert(0,str(root/'hardware'))
from model_cases import important_cases
cases=[c for c in important_cases() if c['backend']=='tilelang']
profile=root/'configs/ppu17/device.cfg'
def one(c):
    folder=root/'runs'/c['name'];start=time.monotonic()
    if c['group']=='attention':
        cmd=[sys.executable,str(root/'hardware/parallel_tile_family.py'),str(folder),'--gtsim-root',str(sim),'--profile',str(profile),'--workers','6']
    else:
        cmd=[sys.executable,str(root/'hardware/run_gtsim.py'),'run',str(root/'runs'),'--gtsim-root',str(sim),'--profile',str(profile),'--cases',c['name'],'--workers','1','--timeout','10800']
    (folder/'driver.command.json').write_text(json.dumps(cmd,indent=2))
    with (folder/'driver.log').open('w') as log:
        r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    result=dict(name=c['name'],returncode=r.returncode,wall_seconds=time.monotonic()-start)
    (folder/'driver.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    return result
start=time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as attention, concurrent.futures.ThreadPoolExecutor(max_workers=2) as other:
    # Largest launch-domain jobs first to overlap frontend work with smaller cases.
    ordered=sorted(cases,key=lambda c:(0 if c['options'].get('stage')=='prefill' else 1,c['name']))
    futures=[(attention if c['group']=='attention' else other).submit(one,c) for c in ordered]
    results=[f.result() for f in concurrent.futures.as_completed(futures)]
(root/'batch.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,results=results),indent=2))
records=[json.loads((root/'runs'/c['name']/'run.json').read_text()) for c in cases if (root/'runs'/c['name']/'run.json').exists()]
(root/'runs/summary.json').write_text(json.dumps(records,indent=2))
print('FINISHED',len(results),'failed',sum(r['returncode']!=0 for r in results),flush=True)
raise SystemExit(any(r['returncode']!=0 for r in results))
