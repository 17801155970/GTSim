#!/usr/bin/env bash
set -euo pipefail

bench=${BENCH:-./memory_read_bandwidth_benchmark}
out=${OUTDIR:-results/card7_cache_sweep_20260930/hbm_param_sweep_locked}
mkdir -p "$out"

restore_clock() {
  nvidia-smi -i 7 -rgc >> "$out/clock_control.log" 2>&1 || true
}
trap restore_clock EXIT

: > "$out/clock_control.log"
: > "$out/commands.log"
nvidia-smi -i 7 -lgc 1300,1300 >> "$out/clock_control.log" 2>&1

"$bench" 8192 4 2 4 1 2 > "$out/preheat.log" 2>&1

for use_ld_ca in 0 1; do
  for blocks_per_sm in 1 2 4 8; do
    for ilp in 1 2 4 8 16; do
      case_dir="$out/ca${use_ld_ca}_bpsm${blocks_per_sm}_ilp${ilp}"
      mkdir -p "$case_dir"
      echo "$bench 8192 8 3 $blocks_per_sm $use_ld_ca $ilp" | tee -a "$out/commands.log"
      "$bench" 8192 8 3 "$blocks_per_sm" "$use_ld_ca" "$ilp" > "$case_dir/run.log" 2>&1
      cp simt_hbm_bandwidth_results.csv "$case_dir/results.csv"
    done
  done
done

echo completed > "$out/COMPLETE"
