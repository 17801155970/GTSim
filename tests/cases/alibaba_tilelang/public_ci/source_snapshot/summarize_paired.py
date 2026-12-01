import hashlib,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
payload=json.loads((ROOT/'old_payload.json').read_text())['cases']
cases=[
 ('mHC post','example_mhc_post','examples/deepseek_mhc/regression_example_mhc.py','n=4096, h=2560, hc=4',['mhc_post']),
 ('mHC pre','example_mhc_pre','examples/deepseek_mhc/regression_example_mhc.py','n=2048, hidden=4096, hc=4, Sinkhorn=10, splits=1',['mhc_pre_gemm','mhc_pre_fuse']),
 ('MHA BHSD','example_mha_fwd_bhsd','examples/flash_attention/regression_example_flash_attention.py','B=1, H=32, Q=256, KV=256, D=64, causal=false',['mha_fwd_bhsd']),
 ('MHA BSHD','example_mha_fwd_bshd','examples/flash_attention/regression_example_flash_attention.py','B=1, H=32, S=256, D=128, causal=false',['mha_fwd_bshd']),
 ('MHA inference PPU','example_mha_inference','examples/ppu/flash_decoding/regression_example_flash_decoding.py','B=1, H=32, Q=128, KV=2048, D=128, causal=false',['mha_inference_ppu']),
 ('routed MoE','example_fusedmoe_tilelang','examples/fusedmoe/regression_example_fusedmoe.py','tokens=1024, hidden=1024, expert=256, experts=8, topk=4',['moe_routed']),
 ('split-K GEMM','example_tilelang_gemm_splitk','examples/gemm_splitk/regression_example_gemm_splitk.py','M=N=K=4096, split_k=4, block=128x128x32',['gemm_splitk']),
 ('split-K GEMM vector atomic','example_tilelang_gemm_splitk_vectorize_atomicadd','examples/gemm_splitk/regression_example_gemm_splitk.py','M=N=K=4096, split_k=4, block=128x128x32',['gemm_splitk_vec']),
]
rows=[]
for name,benchmark,source,shape,kernels in cases:
    matches=[v for v in payload if v['name']==benchmark and v['source']==source]
    assert len(matches)==1,(name,matches)
    reports=[json.loads((ROOT/'replay'/(k+'.json')).read_text()) for k in kernels]
    assert all(r['status']=='failed' for r in reports)
    errors=[(ROOT/'replay'/(k+'.log')).read_text().strip() for k in kernels]
    rows.append(dict(name=name,benchmark=benchmark,source=source,shape=shape,measured_us=matches[0]['latency']*1000,
        simulated_us=None,error_percent=None,status='blocked_before_complete_DAG',kernels=kernels,errors=errors))
(ROOT/'comparison.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
with (ROOT/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=['name','shape','measured_us','simulated_us','error_percent','status','errors'])
    writer.writeheader()
    for r in rows:writer.writerow({k:r[k] for k in writer.fieldnames})
manifest=dict(gtsim_commit='a6783f8b5c6cc7a907a98bff8b5ac5945d730c66',compiler_base='cd65f13dbffffef1d72fed6620c74886cb1ab877',
    ci_run='https://github.com/t-head/tilelang-for-sail/actions/runs/44973887360',baseline_column='Old',
    selected_benchmarks=8,ci_unique_benchmarks=23,complete_simulations=0,compiler_local_patch_files=['compiler-local.patch','tvm-local.patch'],
    files={})
for p in sorted(ROOT.rglob('*')):
    if p.is_file() and (p.parent.name in ('tir','replay') or 'sources' in p.parts or p.name in ('old_payload.json','publisher_metadata.json','export_paired.py','export_more.py','replay_paired.py','compiler-local.patch','tvm-local.patch','gtsim_ir')):
        manifest['files'][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
(ROOT/'experiment-manifest.json').write_text(json.dumps(manifest,indent=2))
for r in rows: print(r['name'],round(r['measured_us'],3),'blocked:', '; '.join(r['errors']))
