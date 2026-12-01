from collections import Counter
import os
from pathlib import Path
import random
import subprocess
import sys

root = Path('/mnt/e/ppu/GTSim-ppu')
sys.path.insert(0, str(root / 'scripts'))
from gtsim_tilelang import Node, record_simulation, serialize

sim = Path('/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir')
for seed in range(10):
    randomizer = random.Random(seed)
    nodes = []
    cached = [set(), set(), set()]
    levels = [Counter() for _ in cached]
    source = Counter()
    for index in range(100):
        op = randomizer.choice(('vector_load', 'vector_load', 'store', 'aiu_load'))
        tensor = randomizer.randrange(3)
        if op == 'aiu_load':
            row = randomizer.randrange(4)
            col = randomizer.randrange(56)
            width = randomizer.randrange(1, 9)
            cols = {(row + delta) * 64 + col + i for delta in range(2) for i in range(width)}
            node = Node(op, 0, 0, tensor=tensor, tile=(row, col, 2, width, 64), copy_destination_byte=0)
        else:
            width = randomizer.randrange(1, 5)
            lanes = tuple(randomizer.randrange(300) for _ in range(randomizer.randrange(1, 9)))
            cols = {base + element for base in lanes for element in range(width)}
            node = Node(op, 0, 0, tensor=tensor, tile=(0, 0, 1, len(lanes) * width, 0), lanes=lanes)
        if index:
            node.deps.add(('D', index - 1))
        nodes.append(node)

        payload = {(tensor, 2 * col + byte) for col in cols for byte in range(2)}
        source[('ppu15.' + op, str(tensor))] += len(payload)
        entry = 1 if op == 'aiu_load' else 0
        for level in range(entry, 3):
            valid = cached[level]
            stats = levels[level]
            resident = len(payload & valid)
            stats['request'] += len(payload)
            stats['hit'] += resident
            if op == 'store':
                if level == 2:
                    valid.update(payload)
                else:
                    stats['downstream_write'] += len(payload)
                continue
            stats['read_request_bytes'] += len(payload)
            stats['read_hit_bytes'] += resident
            missing = payload - valid
            stats['downstream_read'] += len(missing)
            valid.update(missing)
            payload = missing

    env = {**os.environ, 'GTSIM_CONFIG_DIR': str(root / 'configs')}
    reply = subprocess.run([sim], input=serialize((1, 1, 2048), nodes, 1024), capture_output=True,
                           text=True, env=env)
    assert reply.returncode == 0, reply.stderr
    output = {}
    record_simulation(output, reply.stdout)
    actual_source = {(key, tensor): amount for key, tensors in output['global_source_request_bytes'].items()
                     for tensor, amount in tensors.items()}
    assert actual_source == source, (seed, actual_source, source)
    for expected, name in zip(levels, ('KVD cache 0', 'Local cache 0', 'Device cache')):
        actual = output['cache'][name]
        for metric in ('request', 'hit', 'read_request_bytes', 'read_hit_bytes', 'downstream_read', 'downstream_write'):
            assert actual[metric] == expected[metric], (seed, name, metric, actual[metric], expected[metric])

print('10 seeds, 1000 mixed transactions checked against independent byte-set oracle')
