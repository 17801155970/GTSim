import copy, gzip, hashlib, json, subprocess, sys
from collections import Counter
from pathlib import Path

repo = Path('/mnt/e/ppu/GTSim-ppu')
out = Path(__file__).resolve().parent
sys.path.insert(0, str(repo/'scripts'))
from gtsim_tilelang import TIR, build, serialize

original = json.loads(gzip.decompress((repo/'tests/data/tilelang/copy_fp16.json.gz').read_bytes()))
bound = copy.deepcopy(original)
ir = TIR(bound)
def add(kind,data):
    ir.nodes.append(dict(type=kind,data=data)); return len(ir.nodes)-1
site = next(i for i,e in enumerate(ir.nodes) if e['type']=='tirx.BufferStore')
stmt = copy.deepcopy(ir.data(site)); value = stmt['value']
var = add('tirx.Var',dict(dtype=ir.data(value)['dtype'],name=add('ffi.String','captured_copy')))
binding = add('tirx.Bind',dict(var=var,value=value))
store = add('tirx.BufferStore',{**stmt,'value':var})
ir.nodes[site]=dict(type='tirx.SeqStmt',data=dict(seq=add('ffi.Array',[binding,store])))
rows=[]
for name,doc in [('direct',original),('bound',bound)]:
    launch,nodes=build(doc)
    dag=serialize(launch,nodes)
    result=subprocess.run(['/mnt/e/ppu/issue9-review/build/gtsim_ir'],input=dag,text=True,capture_output=True,check=True)
    cycles=int(next(s.split(':')[1] for s in result.stdout.splitlines() if s.startswith('Total cycles:')))
    rows.append(dict(name=name,launch=launch,counts=dict(Counter(n.op for n in nodes)),cycles=cycles,sha256=hashlib.sha256(dag.encode()).hexdigest()))
    (out/(name+'.dag')).write_text(dag)
    (out/(name+'.log')).write_text(result.stdout)
assert rows[0]['counts']==rows[1]['counts']
assert rows[0]['cycles']==rows[1]['cycles']
(out/'result.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
