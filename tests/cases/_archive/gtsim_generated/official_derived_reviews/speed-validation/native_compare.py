import hashlib,subprocess,sys,time
from pathlib import Path
root=Path('/mnt/e/ppu/speed-validation')
sys.path.insert(0,'/mnt/e/ppu/GTSim-ppu/scripts')
from gtsim_tilelang import Node,serialize
nodes=[]
for block in range(256):
    nodes.append(Node('add',block,0,dtype='float32',tile=(0,0,1,12800*(1+block%7),0)))
    nodes.append(Node('store',block,0,dtype='float32',tile=(0,0,1,32,0),
                      lanes=tuple(range(block*32,(block+1)*32)),deps={('D',2*block)}))
dag=serialize((256,1,262144),nodes)
logs=[]
for name,sim in [('before',root/'gtsim_ir_before'),
                 ('after',Path('/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir'))]:
    start=time.perf_counter()
    p=subprocess.run([str(sim),'--timeline',str(root/(name+'.tsv')),
                      '--residency',str(root/(name+'-residency.tsv'))],input=dag,text=True,capture_output=True)
    assert p.returncode==0,p.stderr
    (root/(name+'-native.log')).write_text(p.stdout)
    logs.append(p.stdout)
    print(name,time.perf_counter()-start,flush=True)
assert logs[0]==logs[1]
for suffix in ('.tsv','-residency.tsv'):
    assert (root/('before'+suffix)).read_bytes()==(root/('after'+suffix)).read_bytes()
print('All native output, node events and block residency identical for 256 imbalanced CTAs')
