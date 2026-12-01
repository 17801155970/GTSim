#!/usr/bin/env python3
import argparse
import csv
import sys
from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.jit
    def sglang_rms_norm_tiled_onepass(
        y_ptr,
        x_ptr,
        w_ptr,
        SEQ: tl.constexpr,
        DIM: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_SIZE_SEQ: tl.constexpr,
        BLOCK_SIZE_DIM: tl.constexpr,
    ):
        seq_blk_id = tl.program_id(0)
        seq_id = seq_blk_id * BLOCK_SIZE_SEQ
        seq_offset = seq_id + tl.arange(0, BLOCK_SIZE_SEQ)[:, None]
        s_mask = seq_offset < SEQ
        d_offset = tl.arange(0, BLOCK_SIZE_DIM)[None, :]
        d_mask = d_offset < DIM
        y_blk = y_ptr + seq_offset * DIM + d_offset
        x_blk = x_ptr + seq_offset * DIM + d_offset
        mask = s_mask & d_mask
        x = tl.load(x_blk, mask=mask, other=0.0).to(tl.float32)
        mean_square = tl.sum(x * x, axis=1, keep_dims=True) / DIM
        rstd = tl.math.rsqrt(mean_square + EPS)
        w = tl.load(w_ptr + d_offset, mask=d_mask)
        tl.store(y_blk, x * rstd * w, mask=mask)

    def run_sglang_standalone(x, weight, out, eps):
        x_view = x.reshape(-1, x.shape[-1])
        out_view = out.reshape(-1, x.shape[-1])
        seq, dim = x_view.shape
        block_size_seq = min(16, triton.next_power_of_2(max(1, seq // 512)))
        grid = (triton.cdiv(seq, block_size_seq),)
        sglang_rms_norm_tiled_onepass[grid](
            out_view,
            x_view,
            weight,
            seq,
            dim,
            eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(dim),
            BLOCK_SIZE_SEQ=block_size_seq,
        )
        return out

except Exception:
    triton = None


@dataclass
class Backend:
    name: str
    run: object


def load_backends():
    backends = []

    def run_torch(x, weight, out, eps):
        return F.rms_norm(x, (x.shape[-1],), weight, eps)

    backends.append(Backend("torch", run_torch))

    try:
        from flashinfer.triton.norm import rms_norm as flashinfer_rms_norm

        def run_flashinfer(x, weight, out, eps):
            flashinfer_rms_norm(x, weight, out, eps)
            return out

        backends.append(Backend("flashinfer_triton", run_flashinfer))
    except Exception as exc:
        print(f"BACKEND_UNAVAILABLE,flashinfer_triton,{exc!r}", file=sys.stderr)

    if triton is not None:
        backends.append(Backend("sglang_triton_onepass_standalone", run_sglang_standalone))

    try:
        from sglang.jit_kernel.diffusion.triton.rmsnorm_onepass import (
            triton_one_pass_rms_norm,
        )

        def run_sglang(x, weight, out, eps):
            return triton_one_pass_rms_norm(x, weight, eps)

        backends.append(Backend("sglang_triton_onepass", run_sglang))
    except Exception as exc:
        print(f"BACKEND_UNAVAILABLE,sglang_triton_onepass,{exc!r}", file=sys.stderr)

    return backends


def benchmark(backend, rows, hidden, dtype, warmup, iters, eps):
    x = torch.empty((rows, hidden), device="cuda", dtype=dtype)
    weight = torch.ones((hidden,), device="cuda", dtype=dtype)
    out = torch.empty_like(x)
    x.fill_(0.5)

    for _ in range(warmup):
        result = backend.run(x, weight, out, eps)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        result = backend.run(x, weight, out, eps)
    stop.record()
    stop.synchronize()

    ms = start.elapsed_time(stop) / iters
    x_bytes = x.numel() * x.element_size()
    weight_bytes = weight.numel() * weight.element_size()
    io_bytes = 2 * x_bytes + weight_bytes
    # Logical RMSNorm traffic: first input pass, second input pass,
    # per-element weight load, and output store. The tiny weight tensor is
    # normally served from cache, so this is not physical DRAM traffic.
    logical_bytes = 4 * x_bytes
    io_gbps = io_bytes / (ms / 1e3) / 1e9
    logical_gbps = logical_bytes / (ms / 1e3) / 1e9
    checksum = float(result[0, 0].float().item())
    del x, weight, out
    torch.cuda.empty_cache()
    return ms, x_bytes, io_gbps, logical_gbps, checksum


def profile_once(backend, rows, hidden, dtype, warmup, eps):
    x = torch.empty((rows, hidden), device="cuda", dtype=dtype)
    weight = torch.ones((hidden,), device="cuda", dtype=dtype)
    out = torch.empty_like(x)
    x.fill_(0.5)

    for _ in range(warmup):
        result = backend.run(x, weight, out, eps)
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    result = backend.run(x, weight, out, eps)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()

    print(
        "PROFILE_DONE,"
        f"backend={backend.name},rows={rows},hidden={hidden},"
        f"dtype={dtype},x_bytes={x.numel() * x.element_size()},"
        f"checksum={float(result[0, 0].float().item())}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("bench", "profile"), default="bench")
    parser.add_argument("--backend", default="all")
    parser.add_argument("--rows", default="2048,8192,131072,524288")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--eps", type=float, default=1e-6)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false")

    dtype = getattr(torch, args.dtype)
    backends = load_backends()
    if args.backend != "all":
        backends = [b for b in backends if b.name == args.backend]
    if not backends:
        raise RuntimeError(f"No matching backend: {args.backend}")

    props = torch.cuda.get_device_properties(0)
    print(f"DEVICE,{props.name}")
    print(f"TORCH,{torch.__version__}")
    print(f"DTYPE,{args.dtype}")

    rows_list = [int(v) for v in args.rows.split(",") if v]
    if args.mode == "profile":
        if len(backends) != 1 or len(rows_list) != 1:
            raise RuntimeError("profile mode requires one backend and one rows value")
        profile_once(backends[0], rows_list[0], args.hidden, dtype,
                     args.warmup, args.eps)
        return

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "backend", "rows", "hidden", "input_mib", "avg_ms",
        "io_effective_GBps", "rmsnorm_logical_4stream_GBps", "checksum",
    ])
    for backend in backends:
        for rows in rows_list:
            # Keep total runtime reasonable for multi-GiB cases.
            case_iters = args.iters if rows <= 131072 else min(args.iters, 10)
            case_warmup = args.warmup if rows <= 131072 else min(args.warmup, 20)
            ms, x_bytes, io_gbps, logical_gbps, checksum = benchmark(
                backend, rows, args.hidden, dtype,
                case_warmup, case_iters, args.eps,
            )
            writer.writerow([
                backend.name, rows, args.hidden, f"{x_bytes / 2**20:.3f}",
                f"{ms:.6f}", f"{io_gbps:.3f}", f"{logical_gbps:.3f}",
                f"{checksum:.6f}",
            ])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
