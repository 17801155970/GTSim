import gzip,json,subprocess,sys,time
from pathlib import Path
root=Path('/home/wch/work/ppu/issue9-validation-20261130')
sys.path.insert(0,str(root/'repo/scripts'))
from gtsim_tilelang import TIR,launch_geometry,build_block,serialize
out=root/'results'
for name in ('gemm_splitk','gemm_splitk_vec'):
    start=time.monotonic()
    doc=json.loads(gzip.decompress((root.parent/'public-perf-review-20261130/tir'/(name+'.json.gz')).read_bytes()))
    ir=TIR(doc);grid,threads=launch_geometry(ir)
    nodes,peak=build_block(ir,grid,(threads+31)//32,0,True)
    dag=serialize((1,(threads+31)//32,ir.shared),nodes)
    with (out/(name+'-cta0.log')).open('w') as log:
        p=subprocess.run([str(root/'build/gtsim_ir')],input=dag,text=True,stdout=log,stderr=subprocess.STDOUT)
    print(json.dumps(dict(name=name,scope='one_complete_CTA',original_grid=grid,nodes=len(nodes),register_peak=peak,returncode=p.returncode,wall_s=time.monotonic()-start)),flush=True)
