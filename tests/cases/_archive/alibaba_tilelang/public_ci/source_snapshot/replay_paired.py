import concurrent.futures,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent/'GTSim-ppu'
OUT=ROOT/'replay';OUT.mkdir(exist_ok=True)
def run(path):
    name=path.name.removesuffix('.json.gz')
    cmd=['python3',str(REPO/'scripts/gtsim_tilelang.py'),str(path),'--sim',str(ROOT/'build/gtsim_ir'),'--jobs','2','--report',str(OUT/(name+'.json')),'--timeline',str(OUT/(name+'.tsv')),'--timeline-blocks','0,1']
    inputs=path.with_name(name+'.inputs.json')
    if inputs.exists():cmd+=['--inputs',str(inputs)]
    start=time.monotonic()
    with (OUT/(name+'.log')).open('w') as log:
        p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    return dict(name=name,returncode=p.returncode,wall_s=time.monotonic()-start,command=cmd)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(run,sorted((ROOT/'tir').glob('*.json.gz'))))
    (ROOT/'replay-status.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
