import hashlib,json,os,subprocess,sys,time
from pathlib import Path
root=Path('/home/wch/work/ppu/speed-validation-20261130')
old=root.parent/'issue9-validation-20261130'
tir=root.parent/'public-perf-review-20261130/tir'
out=root/'results'
os.environ['TMPDIR']=str(root/'tmp')
def run(name,command,stdin=None):
    start=time.monotonic()
    with (out/(name+'.log')).open('w') as log:
        proc=subprocess.run(command,stdin=stdin,stdout=log,stderr=subprocess.STDOUT,cwd=root/'repo')
    result=dict(name=name,returncode=proc.returncode,seconds=time.monotonic()-start,command=command)
    (out/(name+'-wall.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    assert proc.returncode==0
    return (out/(name+'.log')).read_bytes()
run('mhc_post',[sys.executable,str(root/'repo/scripts/gtsim_tilelang.py'),str(tir/'mhc_post.json.gz'),
    '--inputs',str(tir/'mhc_post.inputs.json'),'--sim',str(root/'build/gtsim_ir'),'--jobs','16',
    '--report',str(out/'mhc_post.json')])
new=json.loads((out/'mhc_post.json').read_bytes())
baseline=json.loads((old/'results/mhc_post.json').read_bytes())
assert new['total_cycles']==baseline['total_cycles']
assert new['nodes']==baseline['nodes']
logs=[]
for version,sim in [('before',old/'build/gtsim_ir'),('after',root/'build/gtsim_ir')]:
    with (old/'results/mhc_pre_fuse.dag').open('rb') as dag:
        logs.append(run('native_fuse_'+version,[str(sim)],dag))
profiles=[next(line.removeprefix('Profile: ') for line in data.decode().splitlines()
               if line.startswith('Profile: ')) for data in logs]
assert hashlib.sha256(Path(profiles[0]).read_bytes()).digest()==hashlib.sha256(Path(profiles[1]).read_bytes()).digest()
normalized=[[line for line in data.decode().splitlines() if not line.startswith('Profile: ')] for data in logs]
assert normalized[0]==normalized[1], 'native output changed'
print('Full mHC post cycles/nodes and native fuse entire output identical',flush=True)
