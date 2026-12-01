import json,subprocess,sys,time,concurrent.futures
from pathlib import Path
root=Path('/home/wch/work/ppu/issue9-validation-20261130')
tir=root.parent/'public-perf-review-20261130/tir'
def run(name):
    cmd=[sys.executable,str(root/'repo/scripts/gtsim_tilelang.py'),str(tir/(name+'.json.gz')),'--sim',str(root/'build/gtsim_ir'),'--jobs','16','--report',str(root/'results'/(name+'.json'))]
    inp=tir/(name+'.inputs.json')
    if inp.exists():cmd+=['--inputs',str(inp)]
    start=time.monotonic()
    with (root/'results'/(name+'.log')).open('w') as log:p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    result=dict(name=name,returncode=p.returncode,wall_s=time.monotonic()-start)
    print(json.dumps(result),flush=True)
    return result
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(run,['mhc_pre_fuse','mhc_pre_gemm','mhc_post','gemm_splitk','gemm_splitk_vec']))
    (root/'results/status.json').write_text(json.dumps(result,indent=2))

