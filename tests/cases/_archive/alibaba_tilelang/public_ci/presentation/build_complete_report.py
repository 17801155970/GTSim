from pathlib import Path
import csv, gzip, hashlib, json, math, subprocess, sys

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'latest-results'
BASE=Path('E:/ppu/public-perf-review-20261130')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def safe(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')

# Each name identifies an unmodified archived official device module.
mapping={
 'example_mhc_post':[('mhc_post','mHC post','mhc_post')],
 'example_mhc_pre':[('mhc_pre_gemm','1. GEMM + sqrsum','mhc_pre_gemm'),('mhc_pre_fuse','2. fuse','mhc_pre_fuse')],
 'example_mha_fwd_bhsd':[('mha_bhsd','MHA BHSD','mha_fwd_bhsd')],
 'example_mha_fwd_bshd':[('mha_bshd','MHA BSHD','mha_fwd_bshd')],
 'example_mha_inference':[('mha_inference_main','1. split attention','mha_inference_ppu'),('mha_inference_combine','2. combine','mha_inference_ppu')],
 'example_fusedmoe_tilelang':[('moe_part0','1. routed projection','moe_routed'),('moe_part1','2. routed output','moe_routed')],
 'example_tilelang_gemm_splitk':[('gemm_splitk','split-K GEMM','gemm_splitk')],
 'example_tilelang_gemm_splitk_vectorize_atomicadd':[('gemm_splitk_vec','split-K GEMM vector atomic','gemm_splitk_vec')],
}
blocked={
 'example_mha_inference':'combine 被未初始化读取阻断：官方源代码对 lse_max_local 执行 reduce_max(clear=False)，没有先初始化该累加器。只展示已完成主核；不与实测两核总时间计算误差。',
 'example_fusedmoe_tilelang':'缺少实测路由数组 group_sizes、group_offset、group_padded_offsets、group_idx_for_bx，无法复现相同访存和任务划分。未用人工路由替代。',
}
baseline=read(BASE/'old_payload.json'); pub=read(BASE/'publisher_metadata.json')
manifest=read(RESULTS/'source-manifest.json')
gemm_manifest=read(RESULTS/'source-manifest-e2b6a3a.json')
manifests={m['commit']:m for m in (manifest,gemm_manifest)}
experiment_manifest=read(RESULTS/'source-manifest-llc-unbounded.json')
manifests[experiment_manifest['variant_id']]=experiment_manifest
local_repo=Path('E:/ppu/GTSim-ppu')
# Verify each archived run against its pinned Git revision, not today's checkout.
for version in manifests.values():
    for filename,digest in version['files'].items():
        if filename in version.get('overrides',{}):
            assert sha(RESULTS/version['override_directory']/filename)==digest,(version['variant_id'],filename)
            continue
        blob=subprocess.run(['git','-C',str(local_repo),'show',version['commit']+':'+filename],
                            check=True,capture_output=True).stdout
        assert hashlib.sha256(blob.replace(b'\r\n',b'\n')).hexdigest()==digest,(version['commit'],filename)
splitk_hashes=[]
for name in ('gemm_splitk','gemm_splitk_vec'):
    p=RESULTS/(name+'.json')
    if p.exists() and read(p).get('status')=='passed':
        splitk_hashes.append(read(p)['dag']['sha256'])
same_splitk_dag=len(splitk_hashes)==2 and splitk_hashes[0]==splitk_hashes[1]
cases=[];traces={}
for source in read(BASE/'comparison.json'):
    key=source['benchmark'];row={k:source[k] for k in ('benchmark','name','shape','source','measured_us')}
    matches=[x for x in baseline['cases'] if x['name']==key and x.get('source',x.get('file'))==row['source']]
    assert len(matches)==1 and math.isclose(matches[0]['latency']*1000,row['measured_us'],rel_tol=1e-12)
    kernels=[]
    for name,label,irname in mapping[key]:
        p=RESULTS/(name+'.json');t=RESULTS/(name+'.tsv')
        entry=dict(key=name,label=label,status='未完成',report=None,simulated_us=None,trace_key=None)
        if p.exists():
            r=read(p)
            if r.get('status')=='passed' and r.get('returncode')==0:
                version=manifests[r.get('simulator_variant',r.get('simulator_commit',manifest['commit']))]
                raw=gzip.decompress((BASE/'tir'/(irname+'.json.gz')).read_bytes())
                assert hashlib.sha256(raw).hexdigest()==r['tir_sha256'],name
                assert r['profile']['sha256']==version['files']['configs/ppu15/device.cfg'],name
                assert r['simulator']['sha256']==version['simulator_sha256'],name
                for module,digest in r['adaptor_modules'].items():
                    assert digest==version['files']['scripts/'+module],(name,module)
                entry.update(status='完整子核',report=r,simulated_us=r['total_cycles']/r['core_frequency_mhz'],report_sha256=sha(p),simulator_commit=version['commit'],simulator_label=version.get('label',version['commit'][:7]))
                if t.exists():
                    with t.open(encoding='utf8',newline='') as f:records=list(csv.reader(f,delimiter='\t'))
                    cols=records[0];rows=records[1:];indices={n:i for i,n in enumerate(cols)}
                    assert rows and all(x[indices['block']]=='0' for x in rows),name
                    assert all(int(x[indices['end']])>=int(x[indices['issue']])>=0 for x in rows),name
                    # These official workloads have uniform CTA instruction counts.
                    assert len(rows)*math.prod(r['grid'])==sum(r['nodes'].values()),(name,len(rows),r['nodes'])
                    traces[name]=dict(columns=cols,rows=rows,sha256=sha(t),filename=t.name,report=r)
                    entry['trace_key']=name
            else:entry.update(status='阻断',error=r.get('diagnostic',r.get('error',r.get('stderr','详见运行日志'))))
        kernels.append(entry)
    complete=all(k['simulated_us'] is not None for k in kernels)
    total=sum(k['simulated_us'] for k in kernels) if complete else None
    row.update(kernels=kernels,simulated_us=total,error_percent=(total/row['measured_us']-1)*100 if complete else None,
        simulator_commits=sorted({k['simulator_commit'] for k in kernels if 'simulator_commit' in k}),
        simulator_labels=sorted({k['simulator_label'] for k in kernels if 'simulator_label' in k}),
        status='完整仿真' if complete else '部分完成' if any(k['simulated_us'] is not None for k in kernels) else '缺少完整结果',
        note=blocked.get(key,('完整 grid 参与仿真；多 kernel 按执行顺序累加，每个 kernel 冷启动。' if len(kernels)>1 else '完整 grid 参与仿真。') if complete else '尚未取得完整 grid 的成功报告，不使用单 CTA 外推耗时。'),
        source_url=f"https://github.com/t-head/tilelang-for-sail/blob/{pub['base_sha']}/{source['source']}")
    if any(k.get('report') and k['report'].get('simulator_variant')==experiment_manifest['variant_id'] for k in kernels):
        row['note']+=' 本次仅将 LLC 并发上限由 1024 放宽至 1,000,000（也放宽原子操作槽位），其余模型参数不变；采用通过一致性验证的隔离加速副本。100 万是敏感性实验值，不是实测硬件容量。'
    if complete and key.startswith('example_tilelang_gemm_splitk') and same_splitk_dag:
        row['note']+=' 两种实现导出的完整 DAG 已通过哈希核对，字节一致；共用这次完整 grid 的仿真结果与 CTA 0 流水，实测耗时分别保留。vector atomic 用例未另跑一次仿真。'
    cases.append(row)

data=dict(cases=cases,traces=traces,ci_url='https://github.com/t-head/tilelang-for-sail/actions/runs/44973887360',publisher=pub,
          baseline_sha256=sha(BASE/'old_payload.json'),date='2026-12-01',
          validation=read(ROOT/'current-coverage.json'),
          provenance=dict(local_commit=gemm_manifest['commit'],
            large_runs='All available complete kernel DAGs were replayed using the same LLC-1000000 profile and isolated host-optimized e2b6a3a binary. GEMM vector atomic reuses its byte-identical DAG result. MHA combine and MoE blockers were rechecked against the archived official TIR and inputs.',
            source_manifests=manifests,
            host_sampling='The completed GEMM run used read-only progress monitoring. Low-frequency perf samples were taken on the slower preceding attempts. Host wall time is distinct from predicted hardware time.',
            remote_dag_directory='/home/wch/work/ppu/latest-traces-bd9c9db/cache',
            splitk_dag_sha256=splitk_hashes,
            configuration='Base sources match pinned Git revisions; experimental headers are reconstructed from the saved diff and checked against recorded source hashes. The experiment changes one profile line. Reports match the corresponding profile and simulator SHA256.',
            aggregation='Serial sum of complete cold-start kernel reports, in source host launch order. No partial/full timing comparison.'))
(ROOT/'complete-comparison-data.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
html=(ROOT/'complete-template.html').read_text(encoding='utf8').replace('__REPORT_DATA__',safe(data))
(ROOT/('preview-complete.html' if '--preview' in sys.argv else 'PPU15-GTSim-vs-Hardware.html')).write_text(html,encoding='utf8')
summary=[{**{k:v for k,v in c.items() if k!='kernels'},'kernels':[{k:v for k,v in q.items() if k!='report'} for q in c['kernels']]} for c in cases]
(ROOT/'complete-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(dict(paired=sum(c['simulated_us'] is not None for c in cases),traces={k:len(v['rows']) for k,v in traces.items()},bytes=len(html.encode())),indent=2))
