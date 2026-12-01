"""Export unchanged CI kernels using the pinned compiler; no device execution."""
import gzip, importlib.util, json, sys, traceback
from unittest.mock import patch
from contextlib import nullcontext
from pathlib import Path
import tilelang
from tilelang import tvm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import lower_to_host_device_ir

ROOT=Path('/home/wch/work/ppu/tilelang')
OUT=Path(__file__).resolve().parent/'tir'
OUT.mkdir(exist_ok=True)
CASES=[
 ('moe_routed','fusedmoe/example_fusedmoe_tilelang.py','moe_forward_tilelang_routed',dict(dhidden=1024,dexpert=256,n_routed_experts=8,dtype='float16',group_sum=4096,group_count=8,block_token=128,block_dhidden=128,block_dexpert=128,threads=256,num_stages=1),{}),
 ('mha_inference_ppu','ppu/flash_decoding/example_mha_inference.py','flashattn',dict(batch=1,heads=32,seqlen_q=128,seqlen_kv=2048,dim=128,is_causal=False,block_M=128,block_N=64),{}),
 ('mha_fwd_bshd','flash_attention/example_mha_fwd_bshd.py','flashattn',dict(batch=1,heads=32,seq_len=256,dim=128,is_causal=False,block_M=128,block_N=128,num_stages=1,threads=128),{}),
 ('gemm_splitk','gemm_splitk/example_tilelang_gemm_splitk.py','matmul',dict(block_M=128,block_N=128,block_K=32,split_k=4),{}),
 ('gemm_splitk_vec','gemm_splitk/example_tilelang_gemm_splitk_vectorize_atomicadd.py','matmul',dict(block_M=128,block_N=128,block_K=32,split_k=4),{}),
]
results=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else []
for name,file,fn,kwargs,inputs in CASES:
    row=dict(name=name,source=file,function=fn,kwargs=kwargs,inputs=inputs)
    try:
        sys.path.insert(0,str((ROOT/'examples'/file).parent))
        spec=importlib.util.spec_from_file_location('paired_'+name,ROOT/'examples'/file)
        mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        op=getattr(mod,fn); op=getattr(op,'jit_impl',op)
        target=tvm.target.Target({'kind':'ppu','arch':'ppu_15'})
        cfg=dict(op.pass_configs or {})
        shapes=patch.object(mod.T,'const',return_value=(4096,4096,4096)) if name.startswith('gemm_splitk') else nullcontext()
        with target,tvm.transform.PassContext(opt_level=3,config=cfg),shapes:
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
    results=[r for r in results if r['name']!=name]+[row]
    (OUT/'status.json').write_text(json.dumps(results,indent=2))
    print(name,row['status'],row.get('error',''),flush=True)
