import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path('/mnt/e/ppu/GTSim-ppu')
sys.path.insert(0, str(root / 'scripts'))
from gtsim_tilelang import Node, serialize

out = Path('/mnt/e/ppu/issue7-review/revision1')
out.mkdir(exist_ok=True)
cfg = out / 'profiles/ppu15/device.cfg'
cfg.parent.mkdir(parents=True, exist_ok=True)
baseline = (root / 'configs/ppu15/device.cfg').read_text()
sim = '/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir'
results = {}

def run(name, nodes, config=baseline):
    cfg.write_text(config)
    dag = serialize((1, 1, 0), nodes)
    (out / (name + '.dag')).write_text(dag)
    p = subprocess.run([sim, '--timeline', str(out / (name + '.tsv'))],
                       input=dag, text=True, capture_output=True,
                       env={**os.environ, 'GTSIM_CONFIG_DIR': str(cfg.parent.parent)}, timeout=30)
    (out / (name + '.log')).write_text(p.stdout + p.stderr)
    rows = list(csv.DictReader(io.StringIO((out / (name + '.tsv')).read_text()), delimiter='\t')) if p.returncode == 0 else []
    results[name] = dict(returncode=p.returncode, rows=rows, error=p.stderr)
    print(name, p.returncode, [{k:r[k] for k in ('op','issue','end','fu_service_cycles','cost_source','execution_elements')} for r in rows], p.stderr[:180])

def mma(op):
    return Node(op, 0, 0, dtype='float32', tile=(0,0,16,16,0),
                matrix_input='bfloat16', matrix_shape=(16,16,16), logical_matrix=op=='matrix_tile')

for mode, config in [('baseline', baseline), ('cube_updated', baseline.replace(
        'cube.bfloat16.float32=16 16 16 1 16 1', 'cube.bfloat16.float32=16 16 16 2 32 1'))]:
    for op in ('mma', 'mma.bfloat16.float32', 'matrix_tile'):
        run(mode + '_' + op, [mma(op)], config)

legacy = baseline + '\nconversion.float32.float16.1=SIMD 8 10\n'
exact = '\ncost.cast.float32.float16.1=SIMD 64 1 1 2 element_op 0 explicit_new_cost\n'
cast = Node('cast',0,0,dtype='float32',result_dtype='float16',conversion_pack=1,tile=(0,0,1,64,0))
run('cast_new_cost',[cast],baseline+exact)
run('cast_new_and_legacy',[cast],legacy+exact)
run('invalid_add_output',[Node('add',0,0,dtype='float16',result_dtype='float64',tile=(0,0,1,256,0))])
(out/'summary.json').write_text(json.dumps(results,indent=2))
