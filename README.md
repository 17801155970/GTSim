# GTSim v0.1.0

GTSim (GPU-Tile-Sim) is a tile-centric GPU simulation framework for LLM
hardware-software co-design. It executes a warp-centric tile graph whose nodes
describe tile-level operations and whose edges encode data and order
dependencies.

This repository accompanies [GPU-Tile-Sim: A Tile-Centric GPU Simulation
Framework for LLM Hardware-Software Co-Design](https://arxiv.org/abs/2607.11262). 
This paper is accepted and to appear in the proceedings of **MICRO 2026**.

This public core release provides the graph-driven simulator core and two H100
reference workload builders:

- a persistent two-stage H100 GEMM; and
- an H100 FA3 two-stage pipeline.

It is a scoped, runnable artifact rather than a complete release of every
frontend, workload, runtime optimization, or case-study feature described in
the GTSim paper. See [the v0.1.0 release scope](docs/release-scope.md) before
citing or extending the repository.

## Build and run

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# H100 persistent two-stage GEMM: M N K
./build/gtsim_gemm 512 512 512

# H100 FA3 reference: batch heads_q heads_kv sequence_q sequence_kv
./build/gtsim_fa3 1 32 8 128 128
```

### Architecture selection

GEMM accepts `--arch=h100` (default) and `--arch=ppu15`, before or after the
dimensions. Both the device profile and the kernel graph change with this option.

```bash
./build/gtsim_gemm --arch=h100 512 512 512
./build/gtsim_gemm --arch=ppu15 512 512 512
```

| Architecture | Workloads | Runtime parameters |
| --- | --- | --- |
| H100 SXM | Reference FP16 GEMM and FA3 | [configs/h100/device.cfg](configs/h100/device.cfg) |
| PPU 1.5 | Experimental BF16 GEMM, FP32 accumulation | [configs/ppu15/device.cfg](configs/ppu15/device.cfg) |

Profiles are plain `key=value` files read at launch. Edit the profile and rerun the
same executable. It prints the selected file and calibration status. A build-tree
executable uses the repository's profiles; an installed executable uses
`share/gtsim/configs` relative to its installation prefix. To use another set,
point `GTSIM_CONFIG_DIR` at the directory containing `h100/` and `ppu15/`.
The historical H100 YAML is retained as release metadata.

The PPU builder models one 64 × 64 output tile per block and 32 elements per K
step. It accepts positive multiples of these sizes. One producer feeds two TSM
buffers. Four consumer warps load BF16 register fragments from TSM, issue TC02
16 × 16 × 16 MMA instructions and cast the FP32 accumulators to BF16 for storage.
For one 64 × 64 × 32 tile, the model issues 32 MMA instructions and reports
8 KiB of AIU input, 20 KiB of TSM reads and 8 KiB of output. The
[PPU calibration register](docs/ppu-1.5-calibration.md) tracks kernel mapping,
instruction timing and device assumptions. FA3 currently has an H100 builder only.

### Import a TileLang PPU device module

Pass the device-side TIR serialized by `tvm.ir.save_json(device_mod)` to the
Python frontend. The importer assigns tensor IDs in kernel parameter order and
derives loads, stores, SIMD operations and their data dependencies from buffer
accesses and expressions. It uses the Python standard library and the native
`gtsim_ir` executable.

```bash
python3 scripts/gtsim_tilelang.py tests/data/tilelang/tail_add_fp32.json.gz \
  --sim ./build/gtsim_ir --dag kernel.dag --timeline timeline.tsv
./build/gtsim_ir < kernel.dag
```

The supported PPU 1.5 subset covers static launches and serial/unrolled loops,
flattened compact global buffers of FP16, BF16 or FP32, local fragments,
scalar and contiguous per-lane vector copies, casts, and elementwise add,
subtract and multiply. Static index comparisons in `IfThenElse` select the
participating lanes. Warp formation uses x-fastest thread order across block
dimensions. Each active lane contributes its own addresses and bytes. Distinct
global parameters represent distinct allocations. The importer expects race-free
kernels. Data-dependent branches, reductions and unsupported intrinsics report
an import error.

The BF16 GEMM path supports AIU copies with explicit commit/wait, CTA barriers,
swizzled fragment reads and `m16n16k16` MMA. Time and occupancy estimates use
the selected PPU profile. Supply `--register-bytes-per-block N` when register
allocation is known. By default GEMM uses the profile estimate and other
kernels use zero modeled register bytes, so registers do not limit their
residency. V3 DAGs carry element types, the occupancy override, and all 256
physical TSM element offsets of each supported BF16 x4 fragment. V1/V2 streams
replay with their original fragment timing.

For `tl.tix_ldmatrix_swzl`, mode 1 selects a 64-byte column panel and mode 0
selects a 128-byte panel. The importer handles both transpose settings with
`trans_block=0`, an eight-row-aligned origin and a packet wholly inside one
panel. It checks the touched bytes against block TSM and any known compact view.
The default profile models one 4-byte chunk per destination lane per request.
Different words on the busiest bank serialize, while reads within one word
share service. The hardware bank ports, broadcast behavior and service grouping
still need measurement. [Calibration notes](docs/ppu-1.5-calibration.md)

The compressed device modules in `tests/data/tilelang` come from
`t-head/tilelang-for-sail` revision `cd65f13dbffffef1d72fed6620c74886cb1ab877`.
They include AIU-on/off GEMM, FP16 and BF16 copy, a two-dimensional FP32 copy,
FP32 add with full and partial output tiles, and a fused FP32 expression
`(X + Y) * (X - Y)` with FP16 output. In `tail_add_fp32.json.gz`,
273 elements span three 128-element tiles. The final tile has 17 active lanes.
The DAG and timeline share node IDs so each dependency can be checked against
its simulated issue and completion cycles. The TSV records command acceptance
in `issue` and the actual release of I edges in `issue_release`. For TSM reads
it also reports the bytes and modeled bank penalty of each subrequest.

Run the smoke tests with `ctest --test-dir build --output-on-failure`. The
checked reference outputs are in
[`configs/h100/references.json`](configs/h100/references.json). To
re-run and compare those outputs, use:

```bash
python3 scripts/run_reference.py --build-dir build --verify
```

Run the measured H100 validation suite (8 GEMM and 6 FA3 cases) with:

```bash
python3 scripts/run_validation.py --build-dir build
```

It reports MAPE and Pearson correlation and writes the per-case report to
`validation/results/`. The v0.1.0 result snapshot is in
[`validation/v0.1.0.md`](validation/v0.1.0.md).

## License

The repository is distributed under the MIT license.
