#!/usr/bin/env python3
"""Bandwidth-oriented skinny GEMM/MMA benchmark.

Default problem:
    A[64, 16384] @ B[16384, 64] -> C[64, 64]

Warmup and ordinary timing happen outside the profiler range.  With --profile,
the explicit CUDA profiler range contains exactly one torch.mm call.
"""

import argparse
import time

import torch


DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=5)
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--k", type=int, default=16 * 1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--a-layout", choices=("row", "col"), default="row")
    parser.add_argument("--b-layout", choices=("row", "col"), default="row")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    parser.add_argument("--warmup-sec", type=float, default=2.0)
    parser.add_argument("--measure-iters", type=int, default=1000)
    parser.add_argument("--profile", action="store_true")
    return parser.parse_args()


def run_gemm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    if a.ndim == 2:
        torch.mm(a, b, out=out)
    else:
        torch.bmm(a, b, out=out)


def allocate_operands(
    batch: int,
    m: int,
    n: int,
    k: int,
    device: torch.device,
    dtype: torch.dtype,
    a_layout: str,
    b_layout: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prefix = () if batch == 1 else (batch,)
    if a_layout == "row":
        a = torch.randn(prefix + (m, k), device=device, dtype=dtype)
    else:
        a = torch.randn(prefix + (k, m), device=device, dtype=dtype).transpose(-2, -1)
    if b_layout == "row":
        b = torch.randn(prefix + (k, n), device=device, dtype=dtype)
    else:
        b = torch.randn(prefix + (n, k), device=device, dtype=dtype).transpose(-2, -1)
    out = torch.empty(prefix + (m, n), device=device, dtype=dtype)
    return a, b, out


def warmup(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, seconds: float) -> int:
    start = time.perf_counter()
    launches = 0
    batch = 100
    while True:
        for _ in range(batch):
            run_gemm(a, b, out)
        launches += batch
        torch.cuda.synchronize()
        if time.perf_counter() - start >= seconds:
            return launches


def measure(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    iterations: int,
) -> float:
    if iterations <= 0:
        return 0.0
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        run_gemm(a, b, out)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def main() -> None:
    args = parse_args()
    if min(args.m, args.n, args.k, args.batch) <= 0:
        raise ValueError("M, N, K and batch must be positive")
    if args.warmup_sec < 0:
        raise ValueError("--warmup-sec must be non-negative")
    if args.measure_iters < 0:
        raise ValueError("--measure-iters must be non-negative")

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    dtype = DTYPES[args.dtype]

    with torch.inference_mode():
        a, b, out = allocate_operands(
            args.batch,
            args.m,
            args.n,
            args.k,
            device,
            dtype,
            args.a_layout,
            args.b_layout,
        )

        # Initialize library handles/workspaces before the timed warmup.
        run_gemm(a, b, out)
        torch.cuda.synchronize()

        warmup_launches = warmup(a, b, out, args.warmup_sec)
        avg_ms = measure(a, b, out, args.measure_iters)

        element_bytes = torch.empty((), dtype=dtype).element_size()
        flops_per_gemm = 2.0 * args.m * args.n * args.k
        bytes_per_gemm = element_bytes * (
            args.m * args.k + args.k * args.n + args.m * args.n
        )
        flops = args.batch * flops_per_gemm
        min_bytes = args.batch * bytes_per_gemm
        arithmetic_intensity = flops / min_bytes

        print("============================================================", flush=True)
        print("MMA bandwidth-oriented GEMM", flush=True)
        print(f"Device             : {args.device}", flush=True)
        print(f"Device name        : {torch.cuda.get_device_name(args.device)}", flush=True)
        print(f"Shape              : ({args.m}, {args.n}, {args.k})", flush=True)
        print(f"Batch              : {args.batch}", flush=True)
        print(
            f"Operation          : batch={args.batch}, "
            f"[{args.m},{args.k}] @ [{args.k},{args.n}]",
            flush=True,
        )
        print(f"Dtype              : {args.dtype}", flush=True)
        print(f"A layout/stride    : {args.a_layout} / {a.stride()}", flush=True)
        print(f"B layout/stride    : {args.b_layout} / {b.stride()}", flush=True)
        print(f"Warmup target      : {args.warmup_sec:.3f} s", flush=True)
        print(f"Warmup launches    : {warmup_launches}", flush=True)
        print(f"Measure iterations : {args.measure_iters}", flush=True)
        print(f"Minimum bytes/GEMM : {min_bytes}", flush=True)
        print(f"FLOPs/GEMM         : {flops:.0f}", flush=True)
        print(f"Arithmetic intensity (minimum traffic): {arithmetic_intensity:.3f} FLOP/byte", flush=True)
        if args.measure_iters > 0:
            tflops = flops / (avg_ms * 1.0e-3) / 1.0e12
            effective_gbs = min_bytes / (avg_ms * 1.0e-3) / 1.0e9
            print(f"Average latency    : {avg_ms:.6f} ms", flush=True)
            print(f"Effective compute  : {tflops:.6f} TFLOP/s", flush=True)
            print(f"Minimum effective BW: {effective_gbs:.3f} GB/s", flush=True)

        if args.profile:
            op_name = "torch.mm" if args.batch == 1 else "torch.bmm"
            print(
                f"[PROFILE] Starting explicit range for exactly one {op_name}",
                flush=True,
            )
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            run_gemm(a, b, out)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            print("[PROFILE] Explicit range completed", flush=True)

        # Read after profiler stop so the result remains observable without
        # adding reduction kernels to the captured range.
        checksum = out.float().sum().item()
        print(f"Output checksum     : {checksum:.8e}", flush=True)
        print("============================================================", flush=True)


if __name__ == "__main__":
    main()
