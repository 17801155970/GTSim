# MMA bandwidth-oriented test

Default case:

- `A[64, 16384] @ B[16384, 64] -> C[64, 64]`
- FP16 inputs/output
- approximately 2 seconds of warmup outside the profiler range
- one formal `torch.mm` inside an explicit CUDA profiler range
- physical PPU card 5

Run in the PPU container:

```bash
cd /bmcp_lvm_fs/xxy/BM/MMA_BW
DEVICE=5 DTYPE=fp16 WARMUP_SEC=2 ./run_mma.sh
```

Each run is saved below `results/` with `.acurep`, raw CSV, logs, source
snapshot, metadata, and SHA-256 checksums.

Batch sweep for the same per-GEMM shape:

```bash
DEVICE=5 WARMUP_SEC=2 ./run_batch_sweep.sh
```

Profile a selected strided-batched case:

```bash
DEVICE=5 BATCH=128 WARMUP_SEC=2 ./run_mma.sh
```
