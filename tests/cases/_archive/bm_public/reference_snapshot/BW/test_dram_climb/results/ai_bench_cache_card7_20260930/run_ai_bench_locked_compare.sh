#!/usr/bin/env bash
set -euo pipefail

bench=${BENCH:-./memory_read_bandwidth_benchmark}
out=${OUTDIR:-results/card7_cache_sweep_20260930/locked_1300_compare}
sizes=${SIZES:-"64 96 128 192 256 8192"}
mkdir -p "$out"

restore_clock() {
  nvidia-smi -i 7 -rgc >> "$out/clock_control.log" 2>&1 || true
}
trap restore_clock EXIT

: > "$out/clock_control.log"
nvidia-smi -i 7 -lgc 1300,1300 >> "$out/clock_control.log" 2>&1
nvidia-smi -q -i 7 -d CLOCK >> "$out/clock_control.log" 2>&1

"$bench" 8192 4 2 4 1 2 > "$out/preheat.log" 2>&1

for size_mib in $sizes; do
  for rep in 1 2 3; do
    case_dir="$out/ws_${size_mib}mib_rep${rep}"
    mkdir -p "$case_dir"
    "$bench" "$size_mib" 8 5 4 1 2 > "$case_dir/run.log" 2>&1
    cp simt_hbm_bandwidth_results.csv "$case_dir/results.csv"
  done
done

echo completed > "$out/COMPLETE"
