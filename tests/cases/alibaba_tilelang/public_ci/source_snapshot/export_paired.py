"""Export unchanged CI kernels using the pinned compiler; no device execution."""
import gzip, importlib.util, json, sys, traceback
from pathlib import Path
import tilelang
from tilelang import tvm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import lower_to_host_device_ir

ROOT=Path('/home/wch/work/ppu/tilelang')
OUT=Path(__file__).resolve().parent/'tir'
OUT.mkdir(exist_ok=True)
CASES=[
 ('mhc_post','deepseek_mhc/example_mhc_post.py','mhc_post_tilelang',dict(hc=4,hidden=2560),{'num_tokens':4096}),
 ('mhc_pre_gemm','deepseek_mhc/example_mhc_pre.py','mhc_pre_gemm_sqrsum_tilelang',dict(hc_mult3=24,hc_hidden_size=16384),{'num_tokens':2048}),
 ('mhc_pre_fuse','deepseek_mhc/example_mhc_pre.py','mhc_pre_big_fuse_tilelang',dict(hidden_size=4096,rms_eps=1e-6,hc_pre_eps=1e-6,hc_sinkhorn_eps=1e-6,hc_post_mult_value=1.,sinkhorn_repeat=10,n_splits=1,hc_mult=4),{'num_tokens':2048}),
 ('mha_fwd_bhsd','flash_attention/example_mha_fwd_bhsd.py','flashattn',dict(batch=1,heads=32,seq_q=256,seq_kv=256,dim=64,is_causal=False,block_M=128,block_N=128,num_stages=2,threads=256),{}),
 ('moe_routed','fusedmoe/example_fusedmoe_tilelang.py','moe_forward_tilelang_routed',dict(dhidden=1024,dexpert=256,n_routed_experts=8,dtype='float16',group_sum=4096,group_count=8,block_token=128,block_dhidden=128,block_dexpert=128,threads=256,num_stages=1),{}),
]
results=[]
for name,file,fn,kwargs,inputs in CASES:
    row=dict(name=name,source=file,function=fn,kwargs=kwargs,inputs=inputs)
    try:
        spec=importlib.util.spec_from_file_location('paired_'+name,ROOT/'examples'/file)
        mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        op=getattr(mod,fn); op=getattr(op,'jit_impl',op)
        target=tvm.target.Target({'kind':'ppu','arch':'ppu_15'})
        cfg=dict(op.pass_configs or {})
        with target,tvm.transform.PassContext(opt_level=3,config=cfg):
            prim=op.get_tir(**kwargs)
            (OUT/(name+'.input.tir')).write_text(prim.script())
            ctx=create_backend_context(target,'c','tvm_ffi')
            _,dev,_,_,_=lower_to_host_device_ir(prim,ctx)
        with gzip.open(OUT/(name+'.json.gz'),'wt') as f:f.write(tvm.ir.save_json(dev))
        (OUT/(name+'.tir')).write_text(dev.script())
        (OUT/(name+'.inputs.json')).write_text(json.dumps(inputs))
        row['status']='lowered'
    except Exception:
        row['status']='lowering_failed';row['error']=traceback.format_exc()
    results.append(row)
    (OUT/'status.json').write_text(json.dumps(results,indent=2))
    print(name,row['status'],row.get('error',''),flush=True)
