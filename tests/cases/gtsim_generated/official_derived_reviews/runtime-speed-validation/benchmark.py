import hashlib, json, subprocess, time
from pathlib import Path

OUT=Path('/mnt/e/ppu/runtime-speed-validation')
BINS={'before':OUT/'gtsim_ir_before','after':OUT/'build/gtsim_ir'}
CASES={'splitk4':Path('/mnt/e/ppu/cta-template-validation/template4.dag'),
       'splitk64':Path('/mnt/e/ppu/cta-template-validation/template64.dag'),
       'mha':Path('/mnt/e/ppu/issue10-validation/mha-final.dag')}
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as s:
        for b in iter(lambda:s.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

result={'binaries':{k:digest(v) for k,v in BINS.items()},'runs':[]}
expected={}
def run(case,mode,repeat,trace=False):
    tag=f'{case}-{mode}-{repeat}'
    command=[str(BINS[mode]),'--perf-report',str(OUT/(tag+'.json'))]
    if trace:
        for flag in ('timeline','residency','fabric-trace'):command+=['--'+flag,str(OUT/(tag+'.'+flag+'.tsv'))]
    start=time.perf_counter()
    with CASES[case].open('rb') as source,(OUT/(tag+'.log')).open('w') as log:
        p=subprocess.run(command,stdin=source,stdout=log,stderr=subprocess.PIPE,text=True,timeout=300)
    assert p.returncode==0,p.stderr
    elapsed=time.perf_counter()-start
    perf=json.loads((OUT/(tag+'.json')).read_bytes())
    fingerprints={'stdout':digest(OUT/(tag+'.log'))}
    if trace:
        for flag in ('timeline','residency','fabric-trace'):fingerprints[flag]=digest(OUT/(tag+'.'+flag+'.tsv'))
    for key,value in fingerprints.items():
        assert expected.setdefault((case,key),value)==value,(case,key,'changed')
    entry=dict(case=case,mode=mode,repeat=repeat,trace=trace,process_wall_seconds=elapsed,**perf)
    result['runs'].append(entry)
    (OUT/'benchmark.json').write_text(json.dumps(result,indent=2))
    print(case,mode,repeat,'loop',perf['wall_seconds']['simulation_loop'],'rss',perf['peak_rss_bytes'],flush=True)

for case in CASES:
    for repeat in range(2):
        for mode in ('before','after') if repeat==0 else ('after','before'):
            run(case,mode,repeat)
for mode in ('before','after'):run('splitk64',mode,'trace',True)
result['fidelity']={f'{case}:{field}':value for (case,field),value in expected.items()}
(OUT/'benchmark.json').write_text(json.dumps(result,indent=2))
print('All stdout hashes and complete split-K 64 CTA traces match',flush=True)
