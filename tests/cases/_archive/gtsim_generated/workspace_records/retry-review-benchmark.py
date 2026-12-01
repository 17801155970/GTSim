import hashlib, json, os, statistics, subprocess, time
from pathlib import Path

root = Path('/mnt/e/ppu')
out = root / 'retry-review-benchmark'
out.mkdir(exist_ok=True)
binaries = {'before': root/'retry-validation/gtsim_ir_before',
            'after': root/'GTSim-ppu/build/gtsim_ir'}
env = {**os.environ, 'GTSIM_CONFIG_DIR': str(root/'GTSim-ppu/configs')}
summary = {'binaries': {k: hashlib.sha256(v.read_bytes()).hexdigest() for k,v in binaries.items()}, 'runs': []}
def run(mode, blocks, index, trace=False):
    prefix = out / f'{blocks}-{mode}-{index}'
    command = [str(binaries[mode]), '--perf-report', str(prefix)+'.json']
    if trace:
        command += ['--timeline', str(prefix)+'.tsv', '--residency', str(prefix)+'.residency.tsv',
                    '--fabric-trace', str(prefix)+'.fabric.tsv']
    start = time.perf_counter()
    with (root/f'retry-validation/splitk-first{blocks}.dag').open('rb') as inp, prefix.with_suffix('.log').open('wb') as log:
        p = subprocess.run(command, stdin=inp, stdout=log, stderr=subprocess.PIPE, env=env, timeout=300)
    assert p.returncode == 0, p.stderr.decode()
    result = {'mode':mode, 'blocks':blocks, 'trace':trace, 'wall':time.perf_counter()-start,
              'perf':json.loads(prefix.with_suffix('.json').read_text()),
              'output_sha':hashlib.sha256(prefix.with_suffix('.log').read_bytes()).hexdigest()}
    if trace:
        result['trace_sha'] = {s:hashlib.sha256(Path(str(prefix)+s).read_bytes()).hexdigest()
                               for s in ('.tsv','.residency.tsv','.fabric.tsv')}
    summary['runs'].append(result)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(mode, blocks, index, 'loop', result['perf']['wall_seconds']['simulation_loop'], flush=True)
    return result

for i in range(3):
    a = run('before',4,i)
    b = run('after',4,i)
    assert a['output_sha'] == b['output_sha']
a = run('before',4,'trace',True)
b = run('after',4,'trace',True)
assert a['output_sha'] == b['output_sha'] and a['trace_sha'] == b['trace_sha']
run('after',64,0)
print('all comparisons passed',flush=True)
