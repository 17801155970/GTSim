#!/usr/bin/env python3
"""FlashAttention-3 prefill benchmark for FP16 / BF16 / FP8."""

import argparse
import json
import math
import os

import torch
import flash_attn_interface


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_PATH = os.path.join(
    SCRIPT_DIR,
    "config",
    # "fa3_compare_with_david.json",
    "power.json",
)

RESULTS = {}


def get_dtype(dtype_str: str):
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float8_e4m3fn": torch.float8_e4m3fn,
    }

    if dtype_str not in dtype_map:
        raise ValueError(
            f"Unsupported dtype: {dtype_str}, "
            f"supported={list(dtype_map.keys())}"
        )

    return dtype_map[dtype_str]


def create_qkv(
    batch,
    seq_len,
    num_heads,
    head_dim,
    dtype,
    device,
):
    shape = (batch, seq_len, num_heads, head_dim)

    # torch.randn 不能直接稳定生成 FP8，
    # 所以先生成 FP16，再转换为 FP8。
    if dtype == torch.float8_e4m3fn:
        q = torch.randn(
            shape,
            dtype=torch.float16,
            device=device,
        ).to(torch.float8_e4m3fn)

        k = torch.randn(
            shape,
            dtype=torch.float16,
            device=device,
        ).to(torch.float8_e4m3fn)

        v = torch.randn(
            shape,
            dtype=torch.float16,
            device=device,
        ).to(torch.float8_e4m3fn)

    else:
        q = torch.randn(
            shape,
            dtype=dtype,
            device=device,
        )
        k = torch.randn_like(q)
        v = torch.randn_like(q)

    return q, k, v


def run_fa(q, k, v, causal):
    return flash_attn_interface.flash_attn_func(
        q,
        k,
        v,
        softmax_scale=None,
        causal=causal,
    )


def benchmark_flash_attention_fa3(
    batch,
    num_heads,
    seq_len,
    head_dim,
    dtype,
    device,
    warmup=10,
    iterations=10,
    min_runtime_sec=0.0,
    max_iters=200000,
    profile=False,
    causal=False,
):
    q, k, v = create_qkv(
        batch=batch,
        seq_len=seq_len,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )

    torch.cuda.synchronize()

    # -------------------------
    # Warmup
    # -------------------------
    out = None

    for _ in range(warmup):
        out = run_fa(q, k, v, causal)

    torch.cuda.synchronize()

    # -------------------------
    # Estimate single latency
    # 用于决定实际迭代次数，
    # 确保 ppu-smi 有机会采到稳定负载。
    # -------------------------
    estimate_start = torch.cuda.Event(enable_timing=True)
    estimate_end = torch.cuda.Event(enable_timing=True)

    estimate_start.record()
    out = run_fa(q, k, v, causal)
    estimate_end.record()

    torch.cuda.synchronize()

    single_latency_ms = estimate_start.elapsed_time(estimate_end)

    actual_iterations = max(1, iterations)

    if min_runtime_sec > 0:
        target_ms = min_runtime_sec * 1000.0

        estimated_iters = math.ceil(
            target_ms / max(single_latency_ms, 0.001)
        )

        actual_iterations = max(
            actual_iterations,
            estimated_iters,
        )

        actual_iterations = min(
            actual_iterations,
            max_iters,
        )

    print(
        f"  Estimated single latency: "
        f"{single_latency_ms:.4f} ms"
    )
    print(
        f"  Benchmark iterations: "
        f"{actual_iterations}"
    )

    # -------------------------
    # Profiling / Benchmark
    # -------------------------
    if profile:
        torch.cuda.cudart().cudaProfilerStart()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()

    for _ in range(actual_iterations):
        out = run_fa(q, k, v, causal)

    end_event.record()

    torch.cuda.synchronize()

    if profile:
        torch.cuda.cudart().cudaProfilerStop()

    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = total_time_ms / actual_iterations

    # Prefill self-attention:
    # QK^T + P@V
    # FLOPs ≈ 4 * B * H * S^2 * D
    flops_per_iter = (
        4
        * batch
        * num_heads
        * seq_len
        * seq_len
        * head_dim
    )

    tflops = (
        flops_per_iter
        / (avg_time_ms / 1000.0)
        / 1e12
    )

    return {
        "avg_latency_ms": avg_time_ms,
        "total_time_ms": total_time_ms,
        "iterations": actual_iterations,
        "tflops": tflops,
        "input_dtype": str(dtype),
        "output_dtype": str(out.dtype),
    }


def run_all_tests(args):
    torch.cuda.set_device(args.device)

    device = torch.device(
        f"cuda:{args.device}"
    )

    print("=" * 80)
    print("FA3 Benchmark Environment")
    print("=" * 80)

    print(
        "GPU:",
        torch.cuda.get_device_name(args.device),
    )
    print(
        "Compute Capability:",
        torch.cuda.get_device_capability(args.device),
    )
    print(
        "PyTorch:",
        torch.__version__,
    )
    print(
        "CUDA:",
        torch.version.cuda,
    )
    print(
        "FA module:",
        flash_attn_interface.__file__,
    )

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    op_name = config["op_name"] + "_fa3"

    shapes = config["shapes"]
    dtypes = config["dtypes"]

    # 单独指定 dtype 时覆盖 config
    if args.dtype is not None:
        dtypes = [args.dtype]

    if args.case_idx >= 0:
        shapes = [shapes[args.case_idx]]

    print("=" * 80)
    print(f"Testing: {op_name}")
    print(f"Shapes: {len(shapes)}")
    print(f"Dtypes: {dtypes}")
    print(f"Warmup: {args.warmup}")
    print(f"Requested iters: {args.iters}")
    print(f"Min runtime: {args.min_runtime_sec}s")
    print(f"Profile: {args.profile}")
    print(f"Causal: {args.causal}")
    print("=" * 80)

    for dtype_str in dtypes:
        dtype = get_dtype(dtype_str)
        dtype_results = []

        print()
        print("#" * 80)
        print(f"DTYPE = {dtype_str}")
        print("#" * 80)

        for shape in shapes:
            batch, num_heads, seq_len, head_dim = shape

            print()
            print(
                f"{dtype_str} | "
                f"B={batch}, "
                f"H={num_heads}, "
                f"S={seq_len}, "
                f"D={head_dim}"
            )

            try:
                metrics = benchmark_flash_attention_fa3(
                    batch=batch,
                    num_heads=num_heads,
                    seq_len=seq_len,
                    head_dim=head_dim,
                    dtype=dtype,
                    device=device,
                    warmup=args.warmup,
                    iterations=args.iters,
                    min_runtime_sec=args.min_runtime_sec,
                    max_iters=args.max_iters,
                    profile=args.profile,
                    causal=args.causal,
                )

                result = {
                    "shape": shape,
                    "dtype": dtype_str,
                    "status": "passed",
                    **metrics,
                }

                print(
                    f"  Latency: "
                    f"{metrics['avg_latency_ms']:.4f} ms"
                )
                print(
                    f"  TFLOPS: "
                    f"{metrics['tflops']:.2f}"
                )
                print(
                    f"  Output dtype: "
                    f"{metrics['output_dtype']}"
                )

            except Exception as e:
                result = {
                    "shape": shape,
                    "dtype": dtype_str,
                    "status": "failed",
                    "error": str(e),
                }

                print(
                    f"  FAILED: {e}"
                )

            dtype_results.append(result)

        RESULTS[dtype_str] = dtype_results

        output_dir = os.path.join(
            SCRIPT_DIR,
            "results",
            op_name,
        )

        os.makedirs(
            output_dir,
            exist_ok=True,
        )

        suffix = (
            f"case{args.case_idx}"
            if args.case_idx >= 0
            else "all"
        )

        output_file = os.path.join(
            output_dir,
            f"{op_name}_{dtype_str}_{suffix}_results.json",
        )

        with open(output_file, "w") as f:
            json.dump(
                dtype_results,
                f,
                indent=2,
            )

        print(
            f"\nSaved results to: "
            f"{output_file}"
        )

    print()
    print("=" * 80)
    print("Test completed")
    print("=" * 80)

    for dtype_str, results in RESULTS.items():
        passed = sum(
            r["status"] == "passed"
            for r in results
        )

        failed = sum(
            r["status"] == "failed"
            for r in results
        )

        print(
            f"{dtype_str}: "
            f"{passed} passed, "
            f"{failed} failed, "
            f"{len(results)} total"
        )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="PyTorch logical CUDA device",
    )

    parser.add_argument(
        "--case-idx",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=[
            "float16",
            "bfloat16",
            "float8_e4m3fn",
        ],
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--iters",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--min-runtime-sec",
        type=float,
        default=2.0,
        help=(
            "Minimum GPU benchmark duration "
            "per case. Useful for ppu-smi sampling."
        ),
    )

    parser.add_argument(
        "--max-iters",
        type=int,
        default=200000,
    )

    parser.add_argument(
        "--profile",
        action="store_true",
    )

    parser.add_argument(
        "--causal",
        action="store_true",
    )

    return parser.parse_args()


if __name__ == "__main__":
    run_all_tests(
        parse_args()
    )