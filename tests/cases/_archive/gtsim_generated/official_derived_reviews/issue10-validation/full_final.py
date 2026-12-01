import hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/mnt/e/ppu/GTSim-ppu'); OUT=Path('/mnt/e/ppu/issue10-validation'); DATA=Path('/mnt/e/ppu/public-perf-review-20261130/tir')
SIM='/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir'
baseline=json.loads((OUT/'mha-before.json').read_bytes()); records=[]
for mode in ['final','final-cached']:
    prefix=OUT/('mha-'+mode)
    command=[sys.executable,str(ROOT/'scripts/gtsim_tilelang.py'),str(DATA/'mha_fwd_bhsd.json.gz'),'--inputs',str(DATA/'mha_fwd_bhsd.inputs.json'),'--sim',SIM,'--jobs','4','--report',str(prefix.with_suffix('.json')),'--timeline',str(prefix.with_suffix('.tsv')),'--timeline-blocks','0,1,63','--residency',str(prefix.with_suffix('.residency.tsv')),'--fabric-trace',str(prefix.with_suffix('.fabric.tsv')),'--cache-dir',str(OUT/'final-cache'),'--stats']
    if mode=='final':command+=['--dag',str(prefix.with_suffix('.dag'))]
    started=time.perf_counter()
    with prefix.with_suffix('.log').open('w') as log: result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    row=dict(mode=mode,returncode=result.returncode,seconds=time.perf_counter()-started,command=command)
    records.append(row);(OUT/'full-final-wall.json').write_text(json.dumps(records,indent=2));print(json.dumps(row),flush=True)
    assert result.returncode==0
    actual=json.loads(prefix.with_suffix('.json').read_bytes())
    for key in baseline.keys()-{'status','returncode','jobs','adaptor_sha256','adaptor_modules','wall_seconds','simulator'}:
        assert actual[key]==baseline[key],key
    for suffix in ['.tsv','.residency.tsv','.fabric.tsv']:
        assert (OUT/('mha-before'+suffix)).read_bytes()==prefix.with_suffix(suffix).read_bytes(),suffix
    if mode=='final':assert (OUT/'mha-before.dag').read_bytes()==prefix.with_suffix('.dag').read_bytes()
    else:assert actual['dag_cache']['hit'] and actual['wall_seconds']['dag_build_and_serialize']==0
print('Final implementation matches all model fields, DAG and traces',flush=True)
