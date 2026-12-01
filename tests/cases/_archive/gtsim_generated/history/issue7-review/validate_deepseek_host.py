import json
import traceback
from pathlib import Path
import torch
import tilelang
from tilelang import tvm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import lower_to_host_device_ir
import deepseek_v41 as bench
from deepseek_v41_data import make_data

torch.set_num_threads(4)
module = bench.load_kernel()
target = tvm.target.Target({'kind': 'ppu', 'arch': 'ppu_15'})
results = []
for case in bench.cases('all'):
    row = dict(case=case['name'])
    try:
        data, ids, expected = make_data(case, 7)
        row['cpu_data'] = [list(t.shape) for t in data]
        row['finite_reference'] = all(bool(torch.isfinite(x).all()) for x in expected)
        assert row['finite_reference']
        with target, tvm.transform.PassContext(opt_level=3, config=module.pass_configs):
            prim, bindings = bench.elaborate(module, case)
            context = create_backend_context(target, 'c', 'tvm_ffi')
            _, device, _, _, _ = lower_to_host_device_ir(prim, context)
        Path('artifacts').mkdir(exist_ok=True)
        Path('artifacts',case['name']+'.json').write_text(tvm.ir.save_json(device))
        row['lowering'] = 'passed'
    except Exception:
        row['error'] = traceback.format_exc()
    results.append(row)
    Path('host-validation.json').write_text(json.dumps(results, indent=2))
    print(case['name'], row.get('lowering', row.get('error')), flush=True)
if any('error' in row for row in results):
    raise SystemExit(1)
