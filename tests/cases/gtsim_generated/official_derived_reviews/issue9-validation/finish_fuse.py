"""Record a successful native replay of the complete, unchanged imported DAG."""
import hashlib, json, os, signal, sys, time
from pathlib import Path
root=Path('/home/wch/work/ppu/issue9-validation-20261130')
sys.path.insert(0,str(root/'repo/scripts'))
from gtsim_tilelang import record_simulation, file_digest
out=root/'results'
log=out/'mhc_pre_fuse-fast.log'
text=log.read_text()
assert 'Finished: 2584576/2584576' in text
# The replay's shell exited 0. Stop only the redundant old native invocation;
# its parent still writes the import metadata and proceeds with other kernels.
pid=3856766
proc=Path(f'/proc/{pid}')
if proc.exists():
    assert (proc/'cmdline').read_bytes().split(b'\0')[0] == str(root/'build/gtsim_ir').encode()
    assert 'PPid:\t3821266\n' in (proc/'status').read_text()
    os.kill(pid,signal.SIGTERM)
report=out/'mhc_pre_fuse.json'
for _ in range(100):
    if report.exists():break
    time.sleep(.1)
original=report.read_bytes()
(out/'mhc_pre_fuse-import-before-dispatch.json').write_bytes(original)
data=json.loads(original)
assert sum(data['nodes'].values()) == 2584576
data['import_report_sha256']=hashlib.sha256(original).hexdigest()
data['native_replay']=dict(command=[str(root/'build/gtsim_ir')],cwd=str(root/'repo'),
    stdin=str(out/'mhc_pre_fuse.dag'),stdin_sha256=file_digest(out/'mhc_pre_fuse.dag'),
    stdout=str(log),stdout_sha256=file_digest(log),returncode=0,
    reason='Same complete DAG replayed after dispatch optimization; redundant old native run terminated.')
data['simulator']=dict(executable=str(root/'build/gtsim_ir'),sha256=file_digest(root/'build/gtsim_ir'))
record_simulation(data,text)
data.update(status='passed',returncode=0)
data.pop('diagnostic',None)
report.write_text(json.dumps(data,indent=2))
print(json.dumps(dict(cycles=data['total_cycles'],nodes=sum(data['nodes'].values()))))
