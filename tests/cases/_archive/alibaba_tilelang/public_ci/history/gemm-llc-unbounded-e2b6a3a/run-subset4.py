import pathlib,os,subprocess,json,time
r=pathlib.Path('/mnt/e/ppu/gemm-llc-unbounded-e2b6a3a')
start=time.perf_counter()
try:
 with open('/mnt/e/ppu/retry-validation/splitk-first4.dag','rb') as inp,(r/'subset4.log').open('wb') as out,(r/'subset4.stderr').open('wb') as err:
  p=subprocess.run(['/mnt/e/ppu/GTSim-ppu/build/gtsim_ir','--perf-report',str(r/'subset4-perf.json')],stdin=inp,stdout=out,stderr=err,env={**os.environ,'GTSIM_CONFIG_DIR':str(r/'profiles')},timeout=120)
 result={'returncode':p.returncode,'wall_seconds':time.perf_counter()-start}
except subprocess.TimeoutExpired:
 result={'status':'timeout','limit_seconds':120,'wall_seconds':time.perf_counter()-start}
(r/'subset4-status.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
