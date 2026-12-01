from pathlib import Path
import subprocess, os, json, hashlib, time
r=Path('/home/wch/work/ppu/gemm-llc-unbounded-e2b6a3a')
base=Path('/home/wch/work/ppu/gemm-speed-e2b6a3a')
out=r/'gemm-fidelity'; out.mkdir(exist_ok=True)
results=[]
for cap in (1024,1000000):
    profile=out/str(cap)/'profiles/ppu15/device.cfg'
    profile.parent.mkdir(parents=True,exist_ok=True)
    profile.write_text((r/'profiles/ppu15/device.cfg').read_text().replace('cache_inflight_requests=1000000\n',f'cache_inflight_requests={cap}\n'))
    expected=None
    for label,binary in [('stock',base/'build/gtsim_ir'),('optimized',r/'optimized-build/gtsim_ir')]:
        prefix=out/str(cap)/label
        cmd=[str(binary),'--timeline',str(prefix)+'.tsv','--residency',str(prefix)+'.residency.tsv','--fabric-trace',str(prefix)+'.fabric.tsv','--perf-report',str(prefix)+'.perf.json']
        start=time.monotonic()
        with (r/'splitk-first4.dag').open('rb') as inp,prefix.with_suffix('.log').open('wb') as log,prefix.with_suffix('.stderr').open('wb') as err:
            p=subprocess.run(cmd,stdin=inp,stdout=log,stderr=err,timeout=600,env={**os.environ,'GTSIM_CONFIG_DIR':str(profile.parents[1])})
        assert p.returncode==0,(label,cap,p.returncode)
        hashes={suffix:hashlib.sha256(Path(str(prefix)+suffix).read_bytes()).hexdigest() for suffix in ('.log','.tsv','.residency.tsv','.fabric.tsv')}
        if expected is None: expected=hashes
        assert hashes==expected,(label,cap,'differential mismatch')
        row={'cap':cap,'binary':label,'wall_seconds':time.monotonic()-start,'hashes':hashes}
        results.append(row); print(json.dumps(row),flush=True)
(out/'verification.json').write_text(json.dumps(results,indent=2))
