import copy,csv,gzip,json,subprocess,sys
from collections import Counter
from pathlib import Path
R=Path('/mnt/e/ppu/GTSim-ppu'); OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'scripts'))
from gtsim_tilelang import TIR,build,serialize,build_block,launch_geometry
doc=json.loads(gzip.decompress((R/'tests/data/tilelang/copy_fp16.json.gz').read_bytes()))
modified=copy.deepcopy(doc); ir=TIR(modified)
def append(kind,data):
    ir.nodes.append(dict(type=kind,data=data));return len(ir.nodes)-1
site=next(i for i,e in enumerate(ir.nodes) if e['type']=='tirx.BufferStore')
stmt=copy.deepcopy(ir.data(site)); src=stmt['value']
var=append('tirx.Var',dict(dtype=ir.data(src)['dtype'],name=append('ffi.String','bound_copy_value')))
bind=append('tirx.Bind',dict(var=var,value=src))
store=append('tirx.BufferStore',{**stmt,'value':var})
ir.nodes[site]=dict(type='tirx.SeqStmt',data=dict(seq=append('ffi.Array',[bind,store])))
results=[]
for name,value in [('direct',doc),('bind',modified)]:
    launch,nodes=build(value)
    model=TIR(value); grid,threads=launch_geometry(model)
    _,peak=build_block(model,grid,(threads+31)//32,0,True)
    dag=serialize(launch,nodes)
    (OUT/(name+'.dag')).write_text(dag)
    p=subprocess.run([str(OUT/'build/gtsim_ir'),'--timeline',str(OUT/(name+'.tsv'))],input=dag,text=True,capture_output=True,check=True)
    (OUT/(name+'.log')).write_text(p.stdout+p.stderr)
    timeline=list(csv.DictReader((OUT/(name+'.tsv')).open(),delimiter='\t'))
    result=dict(name=name,launch=launch,register_peak_bytes_per_thread=peak,nodes=Counter(n.op for n in nodes),cycles=next(s for s in p.stdout.splitlines() if s.startswith('Total cycles:')),
        edges=[dict(op=n.op,deps=sorted(n.deps)) for n in nodes[:5]])
    results.append(result)
(OUT/'bind-probe.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
