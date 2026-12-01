import gzip
import paired
from tilelang import tvm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import lower_to_host_device_ir
for mode in ("on","off"):
 target=tvm.target.Target({"kind":"ppu","arch":"ppu_15"})
 with target,tvm.transform.PassContext(opt_level=3,config={"tl.disable_aiu_lower":mode=="off","tl.disable_ldmat_swzl":False}):
  prim=paired.workload("gemm_aiu_"+mode)[0]
  dev=lower_to_host_device_ir(prim,create_backend_context(target,"c","tvm_ffi"))[1]
  with gzip.open("board_source_"+mode+".json.gz","wt") as f: f.write(tvm.ir.save_json(dev))
