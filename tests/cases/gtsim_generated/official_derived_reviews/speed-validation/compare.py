import gzip, hashlib, importlib.util, json, sys, time
from pathlib import Path
root=Path('/mnt/e/ppu')
sys.path.insert(0,str(root/'GTSim-ppu/scripts'))
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod
before=module('before',root/'speed-validation/gtsim_tilelang_before.py')
after=module('after',root/'GTSim-ppu/scripts/gtsim_tilelang.py')
cases=sys.argv[1:] or ['mhc_post','gemm_splitk','mhc_pre_gemm']
records=[]
for name in cases:
    path=root/'public-perf-review-20261130/tir'/(name+'.json.gz')
    inp=path.with_name(name+'.inputs.json')
    inputs=json.loads(inp.read_bytes()) if inp.exists() else None
    doc=json.loads(gzip.decompress(path.read_bytes()))
    runs=[]
    for label,mod in [('before',before),('after',after)]:
        ir=mod.TIR(doc,inputs);grid,threads=mod.launch_geometry(ir)
        start=time.perf_counter()
        nodes,peak=mod.build_block(ir,grid,(threads+31)//32,0,True)
        elapsed=time.perf_counter()-start
        digest=hashlib.sha256(mod.serialize((1,(threads+31)//32,ir.shared),nodes).encode()).hexdigest()
        record=dict(case=name,version=label,seconds=elapsed,nodes=len(nodes),peak=peak,sha256=digest)
        runs.append(record);print(json.dumps(record),flush=True)
        del nodes
    assert runs[0]['sha256']==runs[1]['sha256'] and runs[0]['peak']==runs[1]['peak'],name
    records.extend(runs)
(root/'speed-validation/comparison.json').write_text(json.dumps(records,indent=2))
