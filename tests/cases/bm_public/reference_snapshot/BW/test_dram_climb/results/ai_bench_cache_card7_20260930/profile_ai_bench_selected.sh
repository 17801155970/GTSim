#!/usr/bin/env bash
set -euo pipefail

bench=${BENCH:-./memory_read_bandwidth_benchmark}
out=${OUTDIR:-results/card7_cache_sweep_20260930/profile_selected}
sizes=${SIZES:-"1 8 16 32 64 256 8192"}
reps=${REPS:-3}

declare -A metric_groups
metric_groups[hits]='kvd__requests_load_hit_rate.pct,kvd__requests_pipe_lsu_mem_global_op_ld.sum,kvd__transactions_pipe_l2_mem_global_op_ld.sum,l2__requests_hit_rate.pct,l2__transactions_pipe_l1_mem_global_op_ld.sum,llc__requests_hit_rate.pct,llc__transactions_pipe_fabric_mem_global_op_ld.sum,ppu__dram_throughput.avg.pct_of_peak_sustained_elapsed'
metric_groups[misses]='l2__transactions_pipe_fabric_mem_global_op_ld.sum,llc__transactions_pipe_dram_mem_global_op_ld_lookup_miss.sum'
metric_groups[kvd_bw]='kvd__bytes_load_pipe_lsu.sum.per_second'
metric_groups[l2_bw]='l2__bytes_load_pipe_l1.sum.per_second'
metric_groups[llc_bw]='llc__bytes_load_pipe_fabric.sum.per_second'
metric_groups[dram]='dram__bytes_read.sum,dram__bytes_read.sum.per_second,dram__sectors_read.sum,dram__bytes_read.sum.pct_of_peak_sustained_elapsed'
groups='hits misses kvd_bw l2_bw llc_bw dram'

mkdir -p "$out"
: > "$out/commands.log"
printf 'sizes_mib=%s\nreps=%s\ngroups=%s\n' "$sizes" "$reps" "$groups" | tee -a "$out/commands.log"

for size_mib in $sizes; do
  for rep in $(seq 1 "$reps"); do
    for group in $groups; do
      case_dir="$out/ws_${size_mib}mib_rep${rep}/${group}"
      mkdir -p "$case_dir"
      metrics=${metric_groups[$group]}
      printf 'SIZE_MIB=%s REP=%s GROUP=%s METRICS=%s\n' "$size_mib" "$rep" "$group" "$metrics" \
        | tee -a "$out/commands.log"
      acu --kernel-name-base function --kernel-name 'regex:^SimtHbmReadBw' \
        --launch-skip 13 --launch-count 1 --kill no --cache-control none \
        --metrics="$metrics" --page raw --csv-file "$case_dir/raw.csv" \
        -o "$case_dir/report" -f \
        "$bench" "$size_mib" 8 3 4 1 2 \
        > "$case_dir/stdout.log" 2> "$case_dir/stderr.log"
      cp simt_hbm_bandwidth_results.csv "$case_dir/results.csv"
    done
  done
done

echo completed | tee "$out/COMPLETE"
