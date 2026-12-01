"""Archive original sources and split multi-kernel modules for import diagnostics."""
import gzip,json,shutil,hashlib
from pathlib import Path
from tilelang import tvm
ROOT=Path(__file__).resolve().parent
COMPILER=Path('/home/wch/work/ppu/tilelang')
records=[]
for entry in json.loads((ROOT/'tir/status.json').read_text()):
    source=COMPILER/'examples'/entry['source']
    dest=ROOT/'sources'/entry['source']
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,dest)
    entry['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    path=ROOT/'tir'/(entry['name']+'.json.gz')
    if not path.exists():continue
    with gzip.open(path,'rt') as f:mod=tvm.ir.load_json(f.read())
    row=dict(name=entry['name'],functions=[str(gv.name_hint) for gv in mod.functions])
    if len(mod.functions)>1:
        row['split_diagnostics']=[]
        for i,(gv,fn) in enumerate(mod.functions.items()):
            name=entry['name']+f'__part{i}'
            single=tvm.IRModule({gv:fn},attrs=mod.attrs)
            with gzip.open(ROOT/'tir'/(name+'.json.gz'),'wt') as f:f.write(tvm.ir.save_json(single))
            (ROOT/'tir'/(name+'.tir')).write_text(single.script())
            row['split_diagnostics'].append(name)
    records.append(row)
(ROOT/'module-inventory.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
