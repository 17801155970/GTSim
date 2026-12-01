import gzip, importlib.util, json, traceback
from pathlib import Path
import tilelang
from tilelang import tvm
import tilelang.ppu.language as T
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import lower_to_host_device_ir
root=Path("/home/wch/work/ppu/tilelang/examples/ppu")
cases={}
for name,kind,params in [
 ("official_bf16_on","gemm",dict(M=128,N=64,K=96,block_M=64,block_N=64,block_K=32,num_stages=2,dtype=T.bfloat16)),
 ("official_bf16_off","gemm",dict(M=128,N=64,K=96,block_M=64,block_N=64,block_K=32,num_stages=2,dtype=T.bfloat16)),
 ("official_fp16_default","gemm",dict(M=1024,N=1024,K=1024,block_M=128,block_N=128,block_K=32,num_stages=3)),
 ("official_mha","mha",dict(batch=1,heads=1,seq_q=128,seq_kv=256,dim=64,is_causal=False,block_M=128,block_N=128,num_stages=2,threads=256)),
 ("official_mha_causal","mha",dict(batch=1,heads=1,seq_q=128,seq_kv=256,dim=64,is_causal=True,block_M=128,block_N=128,num_stages=2,threads=256))]:
 try:
  path=root/("gemm/ppu_example_gemm.py" if kind=="gemm" else "flash_attention/ppu_example_mha_fwd_bhsd.py")
  spec=importlib.util.spec_from_file_location(kind,path)
  mod=importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  op=getattr(mod,"matmul" if kind=="gemm" else "flashattn")
  op=getattr(op,"jit_impl",op)
  target=tvm.target.Target({"kind":"ppu","arch":"ppu_15"})
  cfg=dict(op.pass_configs or {})
  if name.endswith("_off"):
   cfg[tilelang.PassConfigKey.TL_DISABLE_AIU_LOWER]=True
  with target,tvm.transform.PassContext(opt_level=3,config=cfg):
   prim=op.get_tir(**params)
   ctx=create_backend_context(target,"c","tvm_ffi")
   _,dev,_,_,_=lower_to_host_device_ir(prim,ctx)
   with gzip.open(name+".json.gz","wt") as f: f.write(tvm.ir.save_json(dev))
   Path(name+".tir").write_text(dev.script())
  cases[name]="ok"
 except Exception as e:
  cases[name]=traceback.format_exc()
 print(name,cases[name],flush=True)
Path("status.json").write_text(json.dumps(cases,indent=2))
