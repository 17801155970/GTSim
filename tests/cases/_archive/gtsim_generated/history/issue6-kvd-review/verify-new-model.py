from pathlib import Path
import json
import os
import subprocess
import sys

root = Path('/mnt/e/ppu/GTSim-ppu')
sys.path.insert(0, str(root / 'scripts'))
from gtsim_tilelang import Node, serialize, record_simulation

result = Path('/mnt/e/ppu/issue6-kvd-review/new-model')
profile = result / 'ppu15'
profile.mkdir(parents=True, exist_ok=True)
config = (root / 'configs/ppu15/device.cfg').read_text().replace('cu_count=39', 'cu_count=2')
sim = '/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir'
nodes = [Node('add', block, 0, dtype='float32', tile=(0,0,1,size,0))
         for block, size in enumerate((128000,128,128000,128))]
for mode in ('fixed','dynamic'):
    (profile / 'device.cfg').write_text(config.replace('block_placement=dynamic', 'block_placement=' + mode))
    replay = subprocess.run([sim, '--timeline', str(result / (mode + '.tsv')),
                             '--residency', str(result / (mode + '.residency.tsv'))],
                            input=serialize((4,1,262144), nodes, 1024), capture_output=True, text=True,
                            env={**os.environ, 'GTSIM_CONFIG_DIR': str(result)}, check=True)
    (result / (mode + '.log')).write_text(replay.stdout)
    report = {}
    record_simulation(report, replay.stdout)
    (result / (mode + '.json')).write_text(json.dumps(report, indent=2))
    print(mode, report['completion_cycle'], report['block_placement'])
