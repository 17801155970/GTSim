from pathlib import Path
import json
import random
import subprocess
import sys
sys.path.insert(0, '/mnt/e/ppu/GTSim-ppu/scripts')
from gtsim_tilelang import Node, serialize, record_simulation

root = Path('/mnt/e/ppu/issue6-kvd-review/flow-review/effective')
root.mkdir(exist_ok=True)
binary = '/mnt/e/ppu/issue6-kvd-review/build/gtsim_ir'

def verify(name, accesses):
    nodes = []
    resident = [set(), set(), set()]
    expect = [dict(request=0, downstream_read=0, downstream_write=0,
                   read_request_bytes=0, read_hit_bytes=0, hit=0) for _ in resident]
    for i, (op, start, count) in enumerate(accesses):
        node = Node(op, 0, 0, dtype='uint8', tile=(0, start, 1, count, 4096))
        if i:
            node.deps.add(('D', i-1))
        nodes.append(node)
        pending = set(range(start, start + count))
        for level, known in enumerate(resident):
            row = expect[level]
            row['request'] += len(pending)
            row['hit'] += len(pending & known)
            if op == 'store':
                if level < 2:
                    row['downstream_write'] += len(pending)
                else:
                    known.update(pending)
            else:
                row['read_request_bytes'] += len(pending)
                row['read_hit_bytes'] += len(pending & known)
                missing = pending - known
                known.update(pending)
                row['downstream_read'] += len(missing)
                pending = missing
    dag = serialize((1, 1, 0), nodes, 1024)
    (root / f'{name}.dag').write_text(dag)
    result = subprocess.run([binary], input=dag, capture_output=True, text=True, check=True)
    (root / f'{name}.log').write_text(result.stdout)
    report = {}
    record_simulation(report, result.stdout)
    levels = [report['cache'][key] for key in ('KVD cache 0', 'Local cache 0', 'Device cache')]
    for idx, (actual, expected) in enumerate(zip(levels, expect)):
        for key, value in expected.items():
            assert actual[key] == value, (name, idx, key, actual[key], value)
    summary = dict(name=name, nodes=len(nodes), hbm_read=levels[-1]['downstream_read'],
                   expected=expect, actual=levels)
    (root / f'{name}.json').write_text(json.dumps(summary, indent=2))
    print(name, 'PASS', 'nodes=', len(nodes), 'HBM_read=', summary['hbm_read'])

verify('cold16', [('vector_load',0,16)])
verify('store_read16', [('store',0,16),('vector_load',0,16)])
verify('partial16_32', [('vector_load',0,16),('vector_load',0,32)])
verify('neighbor16', [('vector_load',0,16),('vector_load',64,16)])
verify('cross_boundary', [('store',120,32),('vector_load',112,64),('vector_load',120,32)])
for seed in range(4):
    rng = random.Random(seed)
    verify(f'mixed_{seed}', [(rng.choice(['vector_load','vector_load','store']),
                            rng.randrange(0,2000),rng.randrange(1,150)) for _ in range(120)])

