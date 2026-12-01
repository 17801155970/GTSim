from pathlib import Path
import json, subprocess, hashlib, shutil, signal, os, time
r=Path('/home/wch/work/ppu/gemm-llc-unbounded-e2b6a3a')
base=Path('/home/wch/work/ppu/gemm-speed-e2b6a3a')
assert '100% tests passed, 0 tests failed out of 48' in (r/'ctest.log').read_text()
assert (r/'fidelity.log').read_text().count('exact replay passed')==15
checks=json.loads((r/'gemm-fidelity/verification.json').read_text()); assert len(checks)==4
for i in (0,2): assert checks[i]['hashes']==checks[i+1]['hashes']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'atomic-stock.log')==sha(r/'atomic-optimized.log')
old=json.loads((r/'status.json').read_text())
pid=old['pid']; proc=Path('/proc')/str(pid)
if proc.exists():
    args=(proc/'cmdline').read_bytes().split(b'\0')
    assert args[0].decode()==str(base/'build/gtsim_ir')
    assert str(r/'gemm_splitk.tsv').encode() in args
    (r/'stopped-for-performance.json').write_text(json.dumps({'reason':'Stock implementation scans active atomic requests; sustained progress below one simulated cycle per second. Replaced only after differential validation.','status_before_stop':old,'progress':json.loads((r/'progress.json').read_text()),'stopped_utc_epoch':time.time()},indent=2))
    os.kill(pid,signal.SIGTERM)
out=r/'optimized-run'; out.mkdir(exist_ok=False)
shutil.copytree(r/'profiles',out/'profiles')
binary=r/'optimized-build/gtsim_ir'
exp=json.loads((r/'experiment.json').read_text())
subprocess.run(['c++','-std=c++17','-I'+str(r/'optimized-repo/include'),str(base/'progress-offsets.cpp'),'-o',str(r/'optimized-offsets')],check=True)
exp['progress_offsets']=list(map(int,subprocess.check_output([str(r/'optimized-offsets')],text=True).split()))
exp.update(binary_variant='isolated_host_optimization',expected_binary_sha256=sha(binary),optimization_diff_sha256=sha(r/'host-optimization.diff'),validation={'ctest_passed':48,'pressure_differential_cases':15,'gemm_caps':[1024,1000000],'atomic_randomized_cases':24,'atomic_event_sha256':sha(r/'atomic-stock.log')})
(out/'experiment.json').write_text(json.dumps(exp,indent=2))
runner=(r/'run.py').read_text()
runner=runner.replace("binary=base/'build/gtsim_ir'",f"binary=pathlib.Path({str(binary)!r})")
runner=runner.replace("s['binary_sha256']==baseline['binary_sha256']","s['binary_sha256']==experiment['expected_binary_sha256']")
(out/'run.py').write_text(runner)
with (out/'runner.log').open('wb') as log:
    child=subprocess.Popen(['python3',str(out/'run.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(out/'runner.pid').write_text(str(child.pid))
print(json.dumps({'runner_pid':child.pid,'directory':str(out),'experiment':exp}),flush=True)
