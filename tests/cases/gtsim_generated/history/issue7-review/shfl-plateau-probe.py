import csv
import os
from pathlib import Path
import subprocess
import sys

root = Path('/mnt/e/ppu/GTSim-ppu')
out = Path('/mnt/e/ppu/issue7-review')
sys.path.insert(0, str(root / 'scripts'))
from gtsim_tilelang import Node, serialize

nodes = [Node('shuffle_xor', 0, 0, dtype='float32', tile=(0, 0, 1, 32, 0),
              deps={('D', i-1)} if i else set()) for i in range(16)]
dag = serialize((1, 1, 0), nodes)
(out / 'shfl-plateau.dag').write_text(dag)
sim = '/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir'
run = subprocess.run([sim, '--timeline', str(out / 'shfl-plateau.tsv')],
                     input=dag, text=True, capture_output=True,
                     env={**os.environ, 'GTSIM_CONFIG_DIR': str(root / 'configs')}, timeout=30)
assert run.returncode == 0, run.stderr + run.stdout
with (out / 'shfl-plateau.tsv').open() as stream:
    rows = list(csv.DictReader(stream, delimiter='\t'))
print([{k: r[k] for k in ('issue', 'end')} for r in rows[:5]])
print('dependent issue intervals:', sorted(set(int(b['issue'])-int(a['issue']) for a,b in zip(rows, rows[1:]))))
