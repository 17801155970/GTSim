import hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/mnt/e/ppu/GTSim-ppu'); OUT=Path('/mnt/e/ppu/issue10-validation'); DATA=Path('/mnt/e/ppu/public-perf-review-20261130/tir')
SIM='/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir'
records=[]
for mode in ['before','after','cached']:
    frontend=OUT/'before/gtsim_tilelang.py' if mode=='before' else ROOT/'scripts/gtsim_tilelang.py'
    prefix=OUT/('mha-'+mode)
    command=[sys.executable,str(frontend),str(DATA/'mha_fwd_bhsd.json.gz'),'--inputs',str(DATA/'mha_fwd_bhsd.inputs.json'),'--sim',SIM,'--jobs','4','--report',str(prefix.with_suffix('.json')),'--timeline',str(prefix.with_suffix('.tsv')),'--timeline-blocks','0,1,63','--residency',str(prefix.with_suffix('.residency.tsv')),'--fabric-trace',str(prefix.with_suffix('.fabric.tsv'))]
    if mode!='cached':command+=['--dag',str(prefix.with_suffix('.dag'))]
    if mode!='before':command+=['--cache-dir',str(OUT/'full-cache')]
    if mode=='cached':command+=['--stats']
    started=time.perf_counter()
    with prefix.with_suffix('.log').open('w') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    row=dict(mode=mode,returncode=result.returncode,seconds=time.perf_counter()-started,command=command)
    records.append(row);(OUT/'full-wall.json').write_text(json.dumps(records,indent=2));print(json.dumps(row),flush=True)
    assert result.returncode==0
    if mode=='before':baseline=json.loads(prefix.with_suffix('.json').read_bytes())
    else:
        actual=json.loads(prefix.with_suffix('.json').read_bytes())
        ignored={'status','returncode','jobs','adaptor_sha256','adaptor_modules','wall_seconds','simulator'}
        for key in baseline.keys()-ignored:
            assert actual[key]==baseline[key],key
        for suffix in ['.tsv','.residency.tsv','.fabric.tsv']:
            assert (OUT/('mha-before'+suffix)).read_bytes()==prefix.with_suffix(suffix).read_bytes(),suffix
        if mode=='after':
            assert (OUT/'mha-before.dag').read_bytes()==prefix.with_suffix('.dag').read_bytes()
        else:assert actual['dag_cache']['hit'] and actual['wall_seconds']['dag_build_and_serialize']==0
print('All common model fields, full DAG, selected node timelines, full residency and fabric traces match',flush=True)
