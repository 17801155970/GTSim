from pathlib import Path
import sys,subprocess,csv,json,os
sys.path.insert(0,'/mnt/e/ppu/GTSim-ppu/scripts')
from gtsim_tilelang import Node,serialize
root=Path('/mnt/e/ppu/issue7-review')
binary='/mnt/e/ppu/issue6-kvd-review/build/gtsim_ir'
results=[]
def n(op,dtype='float32',count=32,deps=()):
    x=Node(op,0,0,dtype=dtype,tile=(0,0,1,count,0));x.deps=set(deps);return x
def run(name,nodes,shared=0,env=None):
    dag=serialize((1,1,shared),nodes,1024)
    (root/(name+'.dag')).write_text(dag)
    p=subprocess.run([binary,'--timeline',str(root/(name+'.tsv'))],input=dag,text=True,capture_output=True,env=env)
    (root/(name+'.log')).write_text(p.stdout+p.stderr)
    result=dict(name=name,code=p.returncode)
    if p.returncode: result['error']=p.stderr.strip()
    else:
        with (root/(name+'.tsv')).open() as f: result['timeline']=list(csv.DictReader(f,delimiter='\t'))
    results.append(result)
    print(name, 'ERROR '+p.stderr.strip() if p.returncode else [(r.get('op'),r.get('start'),r.get('end'),r.get('fu_service_cycles')) for r in result['timeline']])
for dtype in ['float16','float32','float64','bfloat16','int64']:
    run('add_'+dtype,[n('add',dtype,1024)])
for dtype in ['float16','float32']:
    run('exp_'+dtype,[n('exp',dtype,32)])
run('fma_fp32',[n('fma')])
run('fork_join',[n('add'),n('exp'),n('mul',deps=[('D',0),('D',1)])])
run('serial',[n('add'),n('exp',deps=[('D',0)]),n('mul',deps=[('D',1)])])
run('same_fu',[n('add',count=1024),n('mul',count=1024)])
run('tsm_bidir',[n('shared_load',count=32),n('shared_store',count=32)],shared=4096)
# Separate port service from front-end request splitting with an explicit pure-byte profile.
cfg=Path('/mnt/e/ppu/GTSim-ppu/configs/ppu15/device.cfg').read_text().replace('shared_requests_per_cycle=1','shared_requests_per_cycle=0')
p=root/'profiles'/'ppu15';p.mkdir(parents=True,exist_ok=True);(p/'device.cfg').write_text(cfg)
env=dict(os.environ,GTSIM_CONFIG_DIR=str(p.parent))
run('tsm_bulk_128B',[n('shared_load',count=32)],4096,env)
run('tsm_split_8x16B',[n('shared_load',count=4) for _ in range(8)],4096,env)
(root/'summary.json').write_text(json.dumps(results,indent=2))
