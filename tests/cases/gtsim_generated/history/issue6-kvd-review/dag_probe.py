from pathlib import Path
import sys
import subprocess
sys.path.insert(0, '/mnt/e/ppu/GTSim-ppu/scripts')
from gtsim_tilelang import Node, serialize

root = Path('/mnt/e/ppu/issue6-kvd-review')
for name, ops in [('cold_read', ['vector_load']), ('store_read', ['store', 'vector_load'])]:
    nodes = []
    for i, op in enumerate(ops):
        node = Node(op, 0, 0, dtype='float32', tile=(0, 0, 1, 4, 4))
        if i:
            node.deps.add(('D', i - 1))
        nodes.append(node)
    raw = serialize((1, 1, 0), nodes, 1024)
    (root / (name + '.dag')).write_text(raw)
    result = subprocess.run([str(root / 'build/gtsim_ir')], input=raw, text=True, capture_output=True, check=True)
    (root / (name + '.log')).write_text(result.stdout)
    print(name)
    for line in result.stdout.splitlines():
        if line.startswith(('Global source', 'Device cache', 'Kernel completion')):
            print(line)
