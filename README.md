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

For a compiled BF16 GEMM, pass the device-side TIR serialized by
`tvm.ir.save_json(device_mod)` to the Python frontend. It uses the Python
standard library and the native `gtsim_ir` executable.

```bash
python3 scripts/gtsim_tilelang.py device.json --sim ./build/gtsim_ir \
  --dag kernel.dag --timeline timeline.tsv
./build/gtsim_ir < kernel.dag
```

The frontend expands static loops and full 32-lane warps. It imports the
warp-issued AIU rectangles or per-lane vector copies, explicit group commits
and waits, block barriers, swizzled fragment reads, BF16 `m16n16k16` MMA,
accumulator initialization, casts and output writes. The timeline and replayable
DAG share node IDs. A wait depends on completion of the retired groups. A block
barrier joins participating warps and prior synchronous TSM accesses.

The supported input is the straight-line, static BF16/FP32 GEMM lowering from
`t-head/tilelang-for-sail` revision `cd65f13dbffffef1d72fed6620c74886cb1ab877`.
The two compressed device modules in `tests/data/tilelang` are the AIU-on/off
outputs for M=128, N=64, K=96, tile 64×64×32, two stages. Unsupported statements,
predicated copies and unknown intrinsics produce errors. Register occupancy uses
the profile's per-block estimate. Fragment bank timing, AIU service and control
instruction cost use the existing simulator models. Simulation covers performance
events through output retirement; it does not execute numeric GEMM results.

To replay the included example, use `tests/data/tilelang/aiu_on.json.gz` or
`tests/data/tilelang/aiu_off.json.gz` in place of `device.json` above.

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
