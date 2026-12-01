import collections, gzip, importlib.util, json, subprocess, sys, time
from pathlib import Path
ROOT=Path('/mnt/e/ppu/GTSim-ppu'); OUT=Path('/mnt/e/ppu/issue9-bind-fix')
SOURCE=Path('/mnt/e/ppu/public-perf-review-20261130')
SIM='/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir'
sys.path.insert(0,str(ROOT/'scripts'))
def frontend(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module; spec.loader.exec_module(module)
    return module
old=frontend('before_bind',OUT/'baseline_adaptor.py')
new=frontend('after_bind',ROOT/'scripts/gtsim_tilelang.py')
results=[]
for item in json.loads((SOURCE/'module-inventory.json').read_bytes()):
    name=item['name']
    for kernel in item['functions']:
        row=dict(name=name,kernel=kernel,scope='complete CTA 0, original shape and tiling')
        for label,mod in [('before',old),('after',new)]:
            started=time.monotonic()
            try:
                doc=json.loads(gzip.decompress((SOURCE/'tir'/f'{name}.json.gz').read_bytes()))
                inputs=json.loads((SOURCE/'tir'/f'{name}.inputs.json').read_bytes())
                ir=mod.TIR(doc,inputs,kernel); grid,threads=mod.launch_geometry(ir)
                nodes,peak=mod.build_block(ir,grid,(threads+31)//32,0,True)
                dag=mod.serialize((1,(threads+31)//32,ir.shared),nodes)
                native=subprocess.run([SIM],input=dag,text=True,capture_output=True,check=True,timeout=120)
                cycles=int(next(line.split(': ')[1] for line in native.stdout.splitlines() if line.startswith('Total cycles: ')))
                row[label]=dict(status='passed',grid=grid,nodes=len(nodes),ops=dict(collections.Counter(n.op for n in nodes)),peak_bytes_per_thread=peak,cta_cycles=cycles)
                del nodes,dag
            except ValueError as error:
                row[label]=dict(status='blocked',error=str(error))
            row[label]['wall_seconds']=time.monotonic()-started
        assert row['before']['status']==row['after']['status'],row
        if row['before']['status']=='blocked':
            assert row['before']['error']==row['after']['error'],row
        else:
            before=row['before']['ops'].copy(); after=row['after']['ops'].copy()
            before.pop('move',None); after.pop('move',None)
            assert before==after,row
        results.append(row)
        (OUT/'official-cta-comparison.json').write_text(json.dumps(results,indent=2)+'\n')
        print(json.dumps(row),flush=True)
