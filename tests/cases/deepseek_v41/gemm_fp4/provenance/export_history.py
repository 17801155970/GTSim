import argparse
import json
import re
import subprocess
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

import tilelang
from tilelang import tvm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import lower_to_host_device_ir, _prepare_device_codegen_mod
from tvm import tirx

import kernel


ROOT = Path(__file__).resolve().parent
SIM = ROOT.parent / "component-model-Kv147F"
MODEL = json.loads((ROOT / "inference-config.json").read_text())
ATTN = (MODEL["n_heads"], MODEL["head_dim"])
SINKHORN = (MODEL["hc_mult"], MODEL["hc_sinkhorn_iters"], 1e-6)
HIDDEN = MODEL["dim"]
CASES = {
    "act_fp8": ("act_quant_kernel", (128, 32), {"scale_dtype": kernel.FE8M0, "round_scale": True}, {"M": 32}),
    "act_fp8_qdq": ("act_quant_kernel", (128, 32), {"scale_dtype": kernel.FE8M0, "round_scale": True, "inplace": True}, {"M": 32}),
    "act_fp4_qdq": ("fp4_quant_kernel", (128, 32), {"scale_dtype": kernel.FE8M0, "inplace": True}, {"M": 32}),
    "act_fp4_latent_qdq": ("fp4_quant_kernel", (128, 16), {"scale_dtype": kernel.FP8, "inplace": True}, {"M": 32}),
    "gemm_fp8": ("fp8_gemm_kernel", (128, 128, 32), {"scale_dtype": kernel.FE8M0}, {"M": 32}),
    "gemm_fp4": ("fp4_gemm_kernel", (128, 128, 32), {"scale_dtype": kernel.FE8M0}, {"M": 32}),
    "act_fp8_hidden": ("act_quant_kernel", (HIDDEN, 32), {"scale_dtype": kernel.FE8M0, "round_scale": True}, {"M": 32}),
    "gemm_fp4_expert": ("fp4_gemm_kernel", (MODEL["moe_inter_dim"], HIDDEN, 32), {"scale_dtype": kernel.FE8M0}, {"M": 32}),
    "sparse_window": ("sparse_attn_kernel", ATTN, {}, {"b": 1, "m": 1, "n": 1024, "topk": MODEL["window_size"]}),
    "sparse_compressed": ("sparse_attn_kernel", ATTN, {}, {"b": 1, "m": 1, "n": 1024, "topk": MODEL["window_size"] + MODEL["index_topk"]}),
    "mhc_sinkhorn": ("hc_split_sinkhorn_kernel", SINKHORN, {}, {"n": 1}),
}


def specialize(prim, shapes):
    dimensions = {dim: tirx.const(shapes[dim.name], dim.dtype)
                  for buf in prim.buffer_map.values() for dim in buf.shape if isinstance(dim, tirx.Var)}
    seen = {dim.name for dim in dimensions}
    if seen != set(shapes):
        raise ValueError(f"Unexpected symbolic dimensions: {seen}, expected {set(shapes)}")
    analyzer = tvm.arith.Analyzer()

    def resolve(expr):
        return analyzer.simplify(tirx.stmt_functor.substitute(expr, dimensions))

    instances = {}
    for param, buf in prim.buffer_map.items():
        if any(isinstance(dim, tirx.Var) for dim in buf.shape):
            instances[param] = tirx.decl_buffer([resolve(d) for d in buf.shape], dtype=buf.dtype, name=buf.name,
                                                strides=[resolve(d) for d in buf.strides])
    return prim.specialize(instances)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("mode", choices=("original", "static", "static-source"))
    args = parser.parse_args()
    name, parameters, options, shapes = CASES[args.case]
    out = ROOT / "runs" / args.case / ("static-shape" if args.mode == "static" else args.mode)
    out.mkdir(parents=True, exist_ok=True)
    report = {"kernel": name, "parameters": parameters, "options": options,
              "shapes": shapes if args.mode != "original" else None, "stages": {}}
    stages = report["stages"]

    def attempt(stage, action):
        try:
            value = action()
        except Exception as error:
            (out / (stage + ".error.txt")).write_text(traceback.format_exc())
            stages[stage] = {"ok": False, "error": str(error).splitlines()[-1] if str(error) else type(error).__name__}
            value = None
        else:
            stages[stage] = {"ok": True}
        (out / "status.json").write_text(json.dumps(report, indent=2) + "\n")
        return value

    def elaborate():
        operator = getattr(kernel, name)
        get_tir = getattr(operator, "jit_impl", operator).get_tir
        if args.mode == "static-source":
            # Bind the shape declarations before elaboration. This also handles
            # generated strides that are products of multiple symbolic extents.
            with patch.object(kernel.T, "symbolic", side_effect=shapes.__getitem__):
                prim = get_tir(*parameters, **options)
        else:
            prim = get_tir(*parameters, **options)
        if args.mode == "static":
            prim = specialize(prim, shapes)
        (out / "input.tir").write_text(prim.script())
        return prim

    def lower(prim, context):
        _, device, _, _, _ = lower_to_host_device_ir(prim, context)
        (out / "device.tir").write_text(device.script())
        (out / "device.json").write_text(tvm.ir.save_json(device))
        return device

    def emit_source(device):
        codegen = _prepare_device_codegen_mod(device)
        result = tvm.ffi.get_global_func("experiment.ppu_source")(codegen)
        (out / "kernel.ppu.cc").write_text(str(result))

    def run_gtsim():
        command = [sys.executable, str(SIM / "source/scripts/gtsim_tilelang.py"), str(out / "device.json"),
                   "--sim", str(SIM / "build/gtsim_ir"), "--dag", str(out / "kernel.dag"),
                   "--timeline", str(out / "timeline.tsv")]
        result = subprocess.run(command, cwd=out, capture_output=True, text=True, timeout=30)
        (out / "gtsim.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise ValueError(result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}")
        completion = re.search(r"Finished: (\d+)/(\d+)", result.stdout)
        if completion is None or completion[1] != completion[2]:
            raise ValueError("GTSim did not finish all nodes")

    target = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})
    with target, tvm.transform.PassContext(opt_level=3, config=kernel.pass_configs):
        context = create_backend_context(target, "c", "tvm_ffi")
        prim = attempt("elaborate", elaborate)
        if prim is not None:
            device = attempt("device_tir", lambda: lower(prim, context))
            if device is not None:
                attempt("ppu_source", lambda: emit_source(device))
                attempt("gtsim", run_gtsim)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
