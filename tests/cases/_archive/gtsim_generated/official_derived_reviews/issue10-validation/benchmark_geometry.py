import gzip,hashlib,importlib.util,json,statistics,sys,time
from pathlib import Path
ROOT=Path('/mnt/e/ppu/GTSim-ppu'); OUT=Path('/mnt/e/ppu/issue10-validation')
sys.path.insert(0,str(ROOT/'scripts'))
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module
modules={'before':load('before_geometry',OUT/'before/gtsim_tilelang.py'),'after':load('after_geometry',ROOT/'scripts/gtsim_tilelang.py')}
source=Path('/mnt/e/ppu/public-perf-review-20261130/tir')
results=[]
for name in ['mha_fwd_bhsd','mhc_post','mhc_pre_fuse']:
    doc=json.loads(gzip.decompress((source/(name+'.json.gz')).read_bytes()))
    inputs=json.loads((source/(name+'.inputs.json')).read_bytes())
    for repeat in range(3):
        for mode in (['before','after'] if repeat%2==0 else ['after','before']):
            m=modules[mode];ir=m.TIR(doc,inputs);grid,threads=m.launch_geometry(ir)
            m.fragment_offsets.cache_clear() if hasattr(m.fragment_offsets,'cache_clear') else m.fragment_geometry.cache_clear()
            start=time.perf_counter();nodes,peak=m.build_block(ir,grid,(threads+31)//32,0,True);elapsed=time.perf_counter()-start
            dag=m.serialize((1,(threads+31)//32,ir.shared),nodes)
            row=dict(name=name,repeat=repeat,mode=mode,seconds=elapsed,nodes=len(nodes),peak=peak,dag_sha256=hashlib.sha256(dag.encode()).hexdigest())
            results.append(row);print(json.dumps(row),flush=True)
            del nodes,dag,ir
    relevant=[r for r in results if r['name']==name]
    assert len({(r['dag_sha256'],r['peak']) for r in relevant})==1
summary={name:{mode:statistics.median(r['seconds'] for r in results if r['name']==name and r['mode']==mode) for mode in modules} for name in {r['name'] for r in results}}
(OUT/'geometry-benchmark.json').write_text(json.dumps(dict(runs=results,median_seconds=summary),indent=2))
print(json.dumps(summary,indent=2))
