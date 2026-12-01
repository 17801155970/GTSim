# PPU 1.5 approximate FP32 division experiment

The PPU 1.5 profile charges generic floating-point division at 4 elements per CU per cycle. The archived PPU SIMT microbenchmark reports **42.4723** for `div.approx.f32`, **15.9629** for `div.full.f32`, and **1.8862** for `div.rn.f32`. Its approximate-div kernel uses eight independent register chains per thread. The optional [profile fragment](../configs/ppu15/scenarios/fp32-div-approx.cfg) rounds 42.4723 to the integer rate supported by the cost table. It overrides only FP32 division. Pipeline choice, grain and tail remain inherited assumptions. [Measurements](../tests/cases/_archive/bm_public/reference_snapshot/SIMT_BM-main/results/benchmarks_20260924_153743/result_20260924_153743.csv)

Both archived attention sources enable TileLang fast math. The TIR contains division and the available records do not establish its final PASM lowering. Select this scenario explicitly when investigating approximate division. A reciprocal shared across several numerators, a strict division sequence or mixed lowering within a kernel needs a different model. Compare PASM, instruction counts and a dependent division microbenchmark before adopting it as a hardware default.

## Reproduce on CPU

From the repo root, after building `build/gtsim_ir`, run this Bash snippet. It builds each full 64-CTA DAG once and replays it with both profiles. Each baseline is the archived profile for that case, including the LLC inflight experiment. The two runs use the same native binary, DAG, input and clock. Use a fresh output directory for each experiment.

```bash
set -eu
out=$(mktemp -d)
echo "$out"
for layout in bhsd bshd; do
  k=mha_$layout
  src=tests/cases/alibaba_tilelang/mha_fwd_$layout
  dst=$out/$layout
  mkdir -p "$dst/approx/ppu15"
  python3 scripts/gtsim_tilelang.py "$src/ir/$k.json.gz" \
    --inputs "$src/inputs/$k.json" --build-only --dag "$dst/workload.dag"
  base="$PWD/$src/configs/$k"
  { cat "$base/ppu15/device.cfg"; printf '\n'; cat configs/ppu15/scenarios/fp32-div-approx.cfg; } \
    > "$dst/approx/ppu15/device.cfg"
  GTSIM_CONFIG_DIR="$base" ./build/gtsim_ir < "$dst/workload.dag" > "$dst/baseline.log"
  GTSIM_CONFIG_DIR="$dst/approx" ./build/gtsim_ir < "$dst/workload.dag" > "$dst/approx.log"
  grep '^Total cycles:' "$dst"/*.log
done
```

| Whole kernel | Hardware µs | Baseline cycles | Scenario cycles | Baseline µs | Scenario µs | Relative error before → after |
|---|---:|---:|---:|---:|---:|---:|
| BHSD, B=1, H=32, Q=KV=256, D=64 | 10.8926 | 29,644 | 25,985 | 22.8031 | 19.9885 | +109.34% → +83.50% |
| BSHD, B=1, H=32, S=256, D=128 | 41.6173 | 67,575 | 60,142 | 51.9808 | 46.2631 | +24.90% → +11.16% |

All predictions use 1300 MHz. Each run retires all 536,960 BHSD or 669,184 BSHD nodes. Both kernels still overpredict hardware time. Two related kernels establish sensitivity and an improvement on these cases only. Source baseline: `ffe1ad9e049acad2a13b32803f11089b4d2aa523`.
