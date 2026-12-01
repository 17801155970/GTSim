# DRAM climb benchmark

This directory contains two complementary tests:

- `dram_bw.cu`: contiguous read/write/copy concurrency ramp. It uses the same optimized kernel, occupancy-derived launch size, and substantial preheating as `BW/test_peak/dram_bw.cu`.
- `dram_burst_stride.cu`: read-only burst/stride sweep. One transaction is a coalesced warp load (`32 lanes × uint4 = 512 B`).

`run_dram_climb.py` records every repetition and writes raw plus median/min/max CSV files. The `equivalent_cus` column is a launch-concurrency normalization:

```text
equivalent_cus = blocks / resident_blocks_per_cu
```

It does not pin blocks to physical CUs. The scheduler remains free to distribute blocks across the whole device.

## Run

```bash
cd BW/test_dram_climb
CARD=4 ./run_dram_core_ramp_full.sh
```

Useful overrides:

```bash
CARD=4 GIB=8 ITERS=10 REPEATS=3 MODES=read,write,copy \
  OUTDIR=results/card4_optimized ./run_dram_core_ramp_full.sh
```

The runner first preheats the device at the auto-occupancy launch size, then sweeps concurrency. It also tests burst lengths `1,2,4,8,16` and stride multipliers `1,2,4,8`.

The old `acu_dram_core_ramp_full*` directories and `extract_dram_core_ramp.py` are retained only for historical comparison. Their `active_cores` label should not be interpreted as actual pinned CU count.

## PPU outstanding / memory-level parallelism probe

`outstanding_probe.cu` measures effective global-load outstanding capacity in
two complementary modes:

- `latency`: one dependent pointer-chasing stream, used as the no-MLP latency
  baseline;
- `mlp`: issues `ILP` independent coalesced warp loads before consuming any
  result, then sweeps both ILP and active warps.

Run a complete sweep with one full ACU report and raw CSV per case:

```bash
CARD=7 \
WORKING_SET_MIB=1024 \
PASSES=8 \
ACU_PASSES=1 \
BLOCKS_PER_SM_LIST="1" \
WARPS_PER_BLOCK_LIST="1 2 4 8 16 32" \
ILP_LIST="1 2 4 8 12 16 24 32" \
CACHE_POLICIES="cg" \
bash ./run_outstanding_full.sh
```

The default `PROFILE_ALL=1` is intentionally expensive: every MLP point gets
its own `--set=full` ACU replay.  Use `PROFILE_ALL=0` for a quick functional
and throughput sweep before starting the full collection.

Each result directory contains `summary.csv`, timestamped `case_events.tsv`,
a global `ppu-smi` log, source snapshots, and one case directory per parameter
point.  Every profiled case directory contains the original `.acurep`, full
`acu_raw.csv`, stdout/stderr, and exact commands.  After collection,
`summarize_outstanding_acu.py` also creates `acu_key_metrics.csv`; this compact
file is only an index and does not replace the full raw files.  Its
`candidate_warp_loads_per_sm` column is
`ILP × warps_per_block × blocks_per_sm`; use it as the sweep's nominal x-axis,
not as a direct hardware-counter reading.

Important interpretation rules:

1. Inspect final SASS and confirm that all loads in the issue phase precede
   their dependent arithmetic.
2. Treat the throughput plateau plus increasing
   `pu__we_average_warps_issue_stalled_memory_throttle_per_issue_active.ratio`
   as the effective-outstanding knee; current raw PMU data has no direct
   outstanding/inflight counter.
3. Check registers/thread, achieved occupancy, cache hit rates, and DRAM
   sectors in every raw CSV.  A plateau caused by register pressure or cache
   traffic is not an outstanding limit.
4. One aligned scalar load per lane requests 128 bytes per warp instruction,
   but the PPU may split it into several transactions/sectors.  Use raw PMU
   transaction counts when converting ILP to an outstanding-request count.
5. `blocks_per_sm` controls the total launch size; it does not pin a block to a
   particular SM/CU.  Confirm the achieved occupancy and waves in the raw ACU
   data before interpreting the nominal per-SM value.
