#!/usr/bin/env python3
"""Sweep strided-batched GEMM concurrency for a fixed skinny MMA shape."""

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch

from mma_bandwidth import DTYPES, allocate_operands, measure, run_gemm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=5)
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--k", type=int, default=16 * 1024)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    parser.add_argument(
        "--batches",
        default="1,2,4,8,16,32,64,128,256,512",
    )
    parser.add_argument(
        "--layouts",
        default="rr",
        help="comma-separated A/B layouts: rr,rc,cr,cc",
    )
    parser.add_argument("--warmup-sec", type=float, default=2.0)
    parser.add_argument("--measure-target-sec", type=float, default=0.5)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def timed_warmup(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    seconds: float,
) -> int:
    start = time.perf_counter()
    launches = 0
    chunk = 10
    while True:
        chunk_start = time.perf_counter()
        for _ in range(chunk):
            run_gemm(a, b, out)
        torch.cuda.synchronize()
        launches += chunk
        now = time.perf_counter()
        if now - start >= seconds:
            return launches
        per_launch = max((now - chunk_start) / chunk, 1.0e-6)
        chunk = max(1, min(1000, int(0.1 / per_launch)))


def main() -> None:
    args = parse_args()
    batches = [int(value) for value in args.batches.split(",")]
    layouts = [value.strip() for value in args.layouts.split(",")]
    if not batches or min(batches) <= 0:
        raise ValueError("all batch values must be positive")
    if not layouts or any(value not in {"rr", "rc", "cr", "cc"} for value in layouts):
        raise ValueError("layouts must contain only rr, rc, cr or cc")

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    dtype = DTYPES[args.dtype]
    element_bytes = torch.empty((), dtype=dtype).element_size()
    flops_per_gemm = 2.0 * args.m * args.n * args.k
    bytes_per_gemm = element_bytes * (
        args.m * args.k + args.k * args.n + args.m * args.n
    )

    results = []
    with torch.inference_mode():
        for layout in layouts:
            for batch in batches:
                a_layout = "row" if layout[0] == "r" else "col"
                b_layout = "row" if layout[1] == "r" else "col"
                a, b, out = allocate_operands(
                    batch,
                    args.m,
                    args.n,
                    args.k,
                    device,
                    dtype,
                    a_layout,
                    b_layout,
                )
                run_gemm(a, b, out)
                torch.cuda.synchronize()

                warmup_launches = timed_warmup(
                    a, b, out, args.warmup_sec
                )

                calibration_iters = 10
                calibration_ms = measure(
                    a, b, out, calibration_iters
                ) * calibration_iters
                one_ms = max(calibration_ms / calibration_iters, 0.001)
                measure_iters = math.ceil(
                    args.measure_target_sec * 1000.0 / one_ms
                )
                measure_iters = max(10, min(measure_iters, 50000))
                avg_ms = measure(a, b, out, measure_iters)

                total_flops = batch * flops_per_gemm
                total_bytes = batch * bytes_per_gemm
                tflops = total_flops / (avg_ms * 1.0e-3) / 1.0e12
                effective_gbs = total_bytes / (avg_ms * 1.0e-3) / 1.0e9
                memory_mib = (
                    (a.numel() + b.numel() + out.numel())
                    * element_bytes
                    / 2**20
                )

                result = {
                    "batch": batch,
                    "layout": layout,
                    "a_stride": list(a.stride()),
                    "b_stride": list(b.stride()),
                    "avg_ms": avg_ms,
                    "tflops": tflops,
                    "minimum_effective_gbs": effective_gbs,
                    "working_set_mib": memory_mib,
                    "warmup_launches": warmup_launches,
                    "measure_iters": measure_iters,
                    "checksum": out.float().sum().item(),
                }
                results.append(result)
                print("RESULT " + json.dumps(result, sort_keys=True), flush=True)

                del a, b, out
                gc.collect()
                torch.cuda.empty_cache()

    summary = {
        "device": args.device,
        "device_name": torch.cuda.get_device_name(args.device),
        "dtype": args.dtype,
        "m": args.m,
        "n": args.n,
        "k": args.k,
        "warmup_sec": args.warmup_sec,
        "measure_target_sec": args.measure_target_sec,
        "layouts": layouts,
        "results": results,
    }
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
