import gzip, importlib.util, json, subprocess, sys
from collections import Counter
from pathlib import Path
repo=Path('/mnt/e/ppu/GTSim-ppu'); out=Path(__file__).resolve().parent
source=Path('/mnt/e/ppu/public-perf-review-20261130/tir')
sys.path.insert(0,str(repo/'scripts'))
rows=[]
for label,path in [('before',Path('/mnt/e/ppu/issue9-bind-fix/baseline_adaptor.py')),('after',repo/'scripts/gtsim_tilelang.py')]:
    spec=importlib.util.spec_from_file_location('review_'+label,path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    doc=json.loads(gzip.decompress((source/'mhc_pre_fuse.json.gz').read_bytes()))
    ir=module.TIR(doc,json.loads((source/'mhc_pre_fuse.inputs.json').read_text()))
    grid,threads=module.launch_geometry(ir)
    nodes,peak=module.build_block(ir,grid,(threads+31)//32,0,True)
    dag=module.serialize((1,(threads+31)//32,ir.shared),nodes)
    result=subprocess.run(['/mnt/e/ppu/issue9-review/build/gtsim_ir'],input=dag,text=True,capture_output=True,check=True)
    cycles=int(next(line.split(':')[1] for line in result.stdout.splitlines() if line.startswith('Total cycles:')))
    row=dict(label=label,grid=grid,scope='original-shape CTA 0 only',nodes=len(nodes),register_peak=peak,counts=dict(Counter(n.op for n in nodes)),cycles=cycles)
    rows.append(row);print(json.dumps(row),flush=True)
assert rows[0]['nodes']-rows[1]['nodes']==64
assert rows[0]['register_peak']==rows[1]['register_peak']
assert {k:v for k,v in rows[0]['counts'].items() if k!='move'}=={k:v for k,v in rows[1]['counts'].items() if k!='move'}
(out/'fuse-result.json').write_text(json.dumps(rows,indent=2))
