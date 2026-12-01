import gzip,json,subprocess,sys,time,hashlib,statistics
from pathlib import Path
root=Path('/mnt/e/ppu/GTSim-ppu'); out=Path('/mnt/e/ppu/retry-validation')
sys.path.insert(0,str(root/'scripts'))
import gtsim_tilelang as f
before=out/'gtsim_ir_before'
after=Path('/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir')
dag=out/'splitk-first64.dag'
if not dag.exists():
    source=Path('/mnt/e/ppu/public-perf-review-20261130/tir/gemm_splitk.json.gz')
    document=json.loads(gzip.decompress(source.read_bytes()))
    ir=f.TIR(document,{})
    grid,threads=f.launch_geometry(ir); warps=(threads+31)//32
    import itertools
    t=time.perf_counter(); peak=0; nodes=0
    def groups():
        global peak,nodes
        for i,(group,p) in enumerate(itertools.islice(f.block_groups(document,{},ir,grid,warps,4,True),64)):
            peak=max(peak,p); nodes+=len(group)
            if i%8==0:print('built splitk',i,flush=True)
            yield group
    with dag.open('w') as stream:
        stream.writelines(f.dag_lines((64,warps,ir.shared),groups(),register_peak=lambda:peak))
    (out/'splitk-build.json').write_text(json.dumps(dict(original_grid=grid,selected_ctas=64,nodes=nodes,
        bytes=dag.stat().st_size,seconds=time.perf_counter()-t,source=str(source)),indent=2))
    print('splitk built',nodes,dag.stat().st_size,flush=True)
cases={'mha':Path('/mnt/e/ppu/issue10-validation/mha-final.dag'),'splitk64':dag}
result={}
for name,path in cases.items():
    runs=[]; reference=None
    for repeat in range(3):
        for mode,binary in [('before',before),('grouped',after)]:
            prefix=out/f'{name}-{mode}-{repeat}'
            command=[str(binary),'--perf-report',str(prefix)+'.json']
            if repeat==0:
                command+=['--timeline',str(prefix)+'.tsv','--residency',str(prefix)+'.residency.tsv',
                          '--fabric-trace',str(prefix)+'.fabric.tsv']
            start=time.perf_counter()
            with path.open('rb') as stream, prefix.with_suffix('.log').open('w') as log:
                run=subprocess.run(command,stdin=stream,stdout=log,stderr=subprocess.PIPE,text=True,timeout=600)
            wall=time.perf_counter()-start
            assert run.returncode==0,run.stderr
            report={}; f.record_simulation(report,prefix.with_suffix('.log').read_text())
            if reference is None: reference=report
            assert report==reference, (name,mode,'simulation report changed')
            if repeat==0:
                hashes={}
                for suffix in ('.tsv','.residency.tsv','.fabric.tsv'):
                    digest=hashlib.sha256()
                    with Path(str(prefix)+suffix).open('rb') as stream:
                        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
                    hashes[suffix]=digest.hexdigest()
                if mode=='before':expected=hashes
                else:assert hashes==expected,(name,'trace mismatch')
            perf=json.loads(prefix.with_suffix('.json').read_bytes())
            runs.append(dict(mode=mode,repeat=repeat,wall=wall,**perf))
            print(name,mode,repeat,'wall',round(wall,3),'loop',perf['wall_seconds']['simulation_loop'],
                  perf.get('memory_retries',{}),flush=True)
            result[name]=dict(runs=runs,total_cycles=report['total_cycles'])
            (out/'benchmark.json').write_text(json.dumps(result,indent=2))
