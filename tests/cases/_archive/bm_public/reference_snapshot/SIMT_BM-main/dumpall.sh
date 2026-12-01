#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="./results/benchmarks_20260924_153743/bin_benchmarks"
OUT_DIR="./results/benchmarks_20260924_153743/dumps"

mkdir -p "$OUT_DIR"

find "$INPUT_DIR" -type f | while read -r f; do
  base=$(basename "$f")
  echo "dump: $f"

  hgobjdump -isa "$f" > "$OUT_DIR/${base}.isa.dump" 2> "$OUT_DIR/${base}.err" || {
    echo "failed: $f"
  }
done