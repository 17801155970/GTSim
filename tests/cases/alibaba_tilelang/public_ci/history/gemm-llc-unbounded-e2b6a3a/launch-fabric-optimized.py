from pathlib import Path
import json, subprocess, hashlib, shutil, os
r=Path('/home/wch/work/ppu/gemm-llc-unbounded-e2b6a3a')
base=Path('/home/wch/work/ppu/gemm-speed-e2b6a3a')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert '100% tests passed, 0 tests failed out of 48' in (r/'fabric-ctest.log').read_text()
assert (r/'fabric-fidelity.log').read_text().count('exact replay passed')==15
checks=json.loads((r/'fabric-gemm-fidelity/verification.json').read_text());assert len(checks)==4
for i in (0,2):assert checks[i]['hashes']==checks[i+1]['hashes']
assert sha(r/'fabric-stock.log')==sha(r/'fabric-grouped.log')
out=r/'fabric-optimized-run';out.mkdir(exist_ok=False)
shutil.copytree(r/'profiles',out/'profiles')
binary=r/'fabric-optimized-build/gtsim_ir'
subprocess.run(['c++','-std=c++17','-I'+str(r/'fabric-optimized-repo/include'),str(base/'progress-offsets.cpp'),'-o',str(r/'fabric-offsets')],check=True)
exp=json.loads((r/'optimized-run/experiment.json').read_text())
exp['progress_offsets']=list(map(int,subprocess.check_output([str(r/'fabric-offsets')],text=True).split()))
exp.update(binary_variant='isolated_atomic_and_fabric_host_optimization',expected_binary_sha256=sha(binary),fabric_optimization_diff_sha256=sha(r/'fabric-optimization.diff'))
exp['validation'].update(fabric_randomized_cases=24,fabric_event_sha256=sha(r/'fabric-stock.log'))
(out/'experiment.json').write_text(json.dumps(exp,indent=2))
runner=(r/'optimized-run/run.py').read_text().replace(str(r/'optimized-build/gtsim_ir'),str(binary))
(out/'run.py').write_text(runner)
with (out/'runner.log').open('wb') as log:
    child=subprocess.Popen(['python3',str(out/'run.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(out/'runner.pid').write_text(str(child.pid))
print(json.dumps({'runner_pid':child.pid,'directory':str(out),'experiment':exp}),flush=True)
