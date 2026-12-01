"""Sequential native-only replay; full-size matrices, explicitly selected CTAs."""
import hashlib,json,subprocess,time,statistics,sys
from pathlib import Path
root=Path('/mnt/e/ppu/GTSim-ppu'); out=Path('/mnt/e/ppu/retry-validation')
sys.path.insert(0,str(root/'scripts'))
from gtsim_tilelang import record_simulation
before=out/'gtsim_ir_before'
after=Path('/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir')
result={'binaries':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in [('before',before),('after',after)]}}
def run(name,dag,binary,trace=False,mode=None):
    prefix=out/name
    command=[str(binary),'--perf-report',str(prefix)+'.json']
    if mode:command+=['--retry-mode',mode]
    if trace:
        command+=['--timeline',str(prefix)+'.tsv','--residency',str(prefix)+'.residency.tsv',
                  '--fabric-trace',str(prefix)+'.fabric.tsv']
    start=time.perf_counter()
    with dag.open('rb') as stream, prefix.with_suffix('.log').open('w') as log:
        completed=subprocess.run(command,stdin=stream,stdout=log,stderr=subprocess.PIPE,text=True,timeout=600)
    wall=time.perf_counter()-start
    assert completed.returncode==0,completed.stderr
    model={};record_simulation(model,prefix.with_suffix('.log').read_text())
    perf=json.loads(prefix.with_suffix('.json').read_bytes())
    hashes={}
    if trace:
        for suffix in ('.tsv','.residency.tsv','.fabric.tsv'):
            h=hashlib.sha256()
            with Path(str(prefix)+suffix).open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            hashes[suffix]=h.hexdigest()
    print(name,round(wall,3),perf,flush=True)
    return dict(wall=wall,model=model,trace_hashes=hashes,**perf)
dag=out/'splitk-first4.dag'
runs=[]
for repeat in range(3):
    for mode,binary in [('before',before),('after',after)]:
        value=run(f'splitk4-{mode}-{repeat}',dag,binary)
        if runs: assert value['model']==runs[0]['model'],'model changed'
        runs.append(dict(mode=mode,repeat=repeat,**value))
        result['splitk4']=runs
        (out/'final-benchmark.json').write_text(json.dumps(result,indent=2))
# Trace collection is a separate correctness run, outside timing medians.
first=run('splitk4-trace-before',dag,before,True)
second=run('splitk4-trace-after',dag,after,True)
assert first['model']==second['model']==runs[0]['model']
assert first['trace_hashes']==second['trace_hashes']
result['trace_comparison']=dict(exact=True,hashes=first['trace_hashes'])
result['splitk64_after']=run('splitk64-final-after',out/'splitk-first64.dag',after)
(out/'final-benchmark.json').write_text(json.dumps(result,indent=2))
