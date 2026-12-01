#!/usr/bin/env bash
set -euo pipefail

CARD=${CARD:-4}
GIB=${GIB:-8}
ITERS=${ITERS:-10}
WARMUP=${WARMUP:-2}
PREHEAT_ITERS=${PREHEAT_ITERS:-20}
PATTERN_WARMUP=${PATTERN_WARMUP:-10}
REPEATS=${REPEATS:-3}
THREADS=${THREADS:-512}
MODES=${MODES:-read,write,copy}
OUTDIR=${OUTDIR:-results/card${CARD}_optimized_$(date +%Y%m%d_%H%M%S)}

nvcc -O3 -arch=sm_89 dram_bw.cu -o dram_bw
nvcc -O3 -arch=sm_89 dram_burst_stride.cu -o dram_burst_stride

CUDA_VISIBLE_DEVICES="${CARD}" python3 run_dram_climb.py \
  --dram-exe ./dram_bw \
  --pattern-exe ./dram_burst_stride \
  --outdir "${OUTDIR}" \
  --gib "${GIB}" \
  --iters "${ITERS}" \
  --warmup "${WARMUP}" \
  --preheat-iters "${PREHEAT_ITERS}" \
  --pattern-warmup "${PATTERN_WARMUP}" \
  --repeats "${REPEATS}" \
  --threads "${THREADS}" \
  --modes "${MODES}"
