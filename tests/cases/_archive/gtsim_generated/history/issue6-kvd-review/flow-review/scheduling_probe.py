from pathlib import Path
import os,sys,subprocess,csv,json
sys.path.insert(0,'/mnt/e/ppu/GTSim-ppu/scripts')
from gtsim_tilelang import Node,serialize
root=Path('/mnt/e/ppu/issue6-kvd-review/flow-review/placement')
profile=root/'profiles'/'ppu15'
profile.mkdir(parents=True,exist_ok=True)
cfg=Path('/mnt/e/ppu/GTSim-ppu/configs/ppu15/device.cfg').read_text()
(profile/'device.cfg').write_text(cfg.replace('cu_count=39','cu_count=2'))
env=dict(os.environ,GTSIM_CONFIG_DIR=str(profile.parent))
nodes=[Node('add',b,0,dtype='float32',tile=(0,0,1,size,0))
       for b,size in enumerate([128000,128,128000,128])]
# Each block consumes all TSM capacity, so only one block can reside per CU.
dag=serialize((4,1,262144),nodes,1024)
(root/'placement.dag').write_text(dag)
out=subprocess.run(['/mnt/e/ppu/issue6-kvd-review/build/gtsim_ir',
                    '--residency',str(root/'placement.tsv'),
                    '--timeline',str(root/'placement-timeline.tsv')],
                   input=dag,env=env,text=True,capture_output=True,check=True)
(root/'placement.log').write_text(out.stdout)
print((root/'placement.tsv').read_text())
for line in out.stdout.splitlines():
    if line.startswith('Kernel completion'): print(line)
balanced=[Node('add',b,0,dtype='float32',tile=(0,0,1,size,0))
          for b,size in enumerate([128000,128,128,128000])]
alternate=serialize((4,1,262144),balanced,1024)
(root/'placement-balanced.dag').write_text(alternate)
result=subprocess.run(['/mnt/e/ppu/issue6-kvd-review/build/gtsim_ir'],input=alternate,
                      env=env,text=True,capture_output=True,check=True)
(root/'placement-balanced.log').write_text(result.stdout)
print('Same four workloads, balanced fixed placement:')
for line in result.stdout.splitlines():
    if line.startswith('Kernel completion'): print(line)

