"""Differential replay: node events, cache counters, residency and fabric grants."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from gtsim_tilelang import Node, build, serialize


def traffic():
    nodes = []
    for block in range(12):
        for i in range(32):
            warp = i % 4
            op = ('vector_load','store','shared_load','shared_store','cp_async','atomic_add')[i % 6]
            shared = op.startswith('shared')
            atomic = op == 'atomic_add'
            node = Node(op,block,warp,dtype='float32',tensor=0 if atomic else block%3,
                        lanes=(0 if i%2 else 4,) if atomic else tuple(j*4+(0 if shared else i*128) for j in range(32)),
                        tile=(0,0,1,1 if atomic else 128,0))
            if op == 'cp_async':
                node.copy_destination_lanes=tuple(j*16 for j in range(32))
            nodes.append(node)
    return serialize((12,4,8192),nodes,register_bytes=16384)


def main(sim, before=None, output=None):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(output or folder)
        tmp.mkdir(parents=True,exist_ok=True)
        profile=(ROOT/'configs/ppu15/device.cfg').read_text()
        replacements={'cu_count':'4','max_blocks_per_cu':'2','cache_queue_depth':'4',
                      'local_cache_queue_depth':'2','kvd_queue_depth':'2','shared_queue_depth':'2',
                      'cache_inflight_requests':'8','local_cache_inflight_requests':'4','kvd_inflight_requests':'4'}
        for key,value in replacements.items():
            profile='\n'.join(key+'='+value if line.startswith(key+'=') else line for line in profile.splitlines())+'\n'
        path=tmp/'profiles/ppu15/device.cfg'; path.parent.mkdir(parents=True,exist_ok=True)
        cases={'mixed':traffic()}
        for fixture in ('aiu_on','aiu_off','deepseek_v41/gemm_fp8','deepseek_v41/gemm_fp4'):
            doc=json.loads(gzip.decompress((ROOT/'tests/data/tilelang'/f'{fixture}.json.gz').read_bytes()))
            cases[fixture.replace('/','_')]=serialize(*build(doc))
        skipped=0
        for variant in ('kvd','ce','llc_pressure'):
            text=profile
            if variant!='kvd': text=text.replace('cus_per_kvd=1','cus_per_kvd=0')
            if variant=='llc_pressure':
                text=text.replace('cache_queue_depth=4','cache_queue_depth=1').replace('cache_inflight_requests=8','cache_inflight_requests=2')
            path.write_text(text)
            for name,dag in cases.items():
                expected=None
                scan_counters=None
                modes=[('scan',sim),('grouped',sim)]+([('before',before)] if before else [])
                for mode,binary in modes:
                    prefix=tmp/f'{variant}-{name}-{mode}'
                    command=[binary,'--timeline',str(prefix)+'.tsv','--residency',str(prefix)+'.residency.tsv',
                             '--fabric-trace',str(prefix)+'.fabric.tsv','--perf-report',str(prefix)+'.json']
                    if mode!='before': command+=['--retry-mode',mode]
                    result=subprocess.run(command,input=dag,text=True,capture_output=True,timeout=120,
                        env={**os.environ,'GTSIM_CONFIG_DIR':str(tmp/'profiles')})
                    assert result.returncode==0, (variant,name,mode,result.stderr,result.stdout[-1500:])
                    prefix.with_suffix('.log').write_text(result.stdout)
                    artifacts=[result.stdout,*[Path(str(prefix)+suffix).read_bytes()
                                for suffix in ('.tsv','.residency.tsv','.fabric.tsv')]]
                    if expected is None: expected=artifacts
                    assert artifacts==expected,(variant,name,mode,'event, byte, cache or competition mismatch')
                    if mode=='grouped':
                        counters=json.loads(prefix.with_suffix('.json').read_bytes())['memory_retries']
                        skipped+=counters['capacity_skipped']
                        assert counters['eligible']==sum(counters[k] for k in ('attempted','capacity_skipped','issue_limit_skipped'))
                        assert counters['eligible']==scan_counters['eligible']
                        assert counters['accepted']==scan_counters['accepted']
                    elif mode=='scan':
                        scan_counters=json.loads(prefix.with_suffix('.json').read_bytes())['memory_retries']
                print(variant,name,'exact replay passed',flush=True)
        assert skipped>10000, ('insufficient backpressure coverage',skipped)


if __name__=='__main__':
    main(*sys.argv[1:])
