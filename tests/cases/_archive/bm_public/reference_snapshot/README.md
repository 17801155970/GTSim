
````bash

```bash
ssh -o StrictHostKeyChecking=accept-new -J root@121.89.94.208 -p 39899 root@localhost
ssh -J root@8.147.67.98 -p 39899 root@127.0.0.1
nerdctl exec -it xxy-ppu bash
cd /bmcp_lvm_fs/xxy
export TERM=xterm-256color
clear
export CUDA_VISIBLE_DEVICES=1
export LD_LIBRARY_PATH=/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib:/usr/local/lib/python3.12/site-packages/torch/lib

git add . && git commit -m "update" && git push

curl -I --connect-timeout 5 https://github.com
curl -I --connect-timeout 5 https://gitcode.com

git config user.name "xxy"
git config user.email "xxy20183691@163.com"
git reset --hard origin/main
```



### MMA精度支持情况

| 精度       | M890P 实测      |
| -------- | ------------- |
| FP16     | ✅             |
| BF16     | ✅             |
| TF32     | ✅             |
| FP8 E4M3 | ✅             |
| FP8 E5M2 | ✅             |
| INT8     | ✅             |
| MXFP4    | ✅             |
| MXFP8    | **未测**        |
| NVFP4    | **未测**        |
| INT4     | ❌ MMA runtime |
| UINT4    | ❌ MMA runtime |
| FP64 MMA | ❌ runtime     |

| 格式                     | M890P 当前环境    |
| ---------------------- | ------------- |
| FP8 E4M3               | ✅ 实测          |
| FP8 E5M2               | ✅ 实测          |
| FP8 + FP32 block scale | ✅ DeepGEMM 支持 |
| MXFP4                  | ✅ 实测          |
| MXFP8                  | 暂未发现接口        |
| NVFP4                  | 暂未发现接口        |




````

### power

```bash
git clone \\\
&#x20;-b codex/wgmma-persistent-sm90a \\\
&#x20;\--recurse-submodules \\\
&#x20;[https://github.com/GaryLyu0/gpu_power_validation.git](https://github.com/GaryLyu0/gpu_power_validation.git)

# 编译

CUDA_ARCHITECTURES=90 bash scripts/build_workloads.sh

# 运行

python3 -m runner.run_case \\\
&#x20;\--case cases/core/power_gpu_op_tc_000.yaml
```

---

## 结果数据索引

> 本节盘点截至 2026-09-30。测试设备主要为 ZW-M890P（39 CU，Compute Capability 8.9）。下表优先指向已经整理好的汇总；`.acurep`、raw CSV 和日志用于复核原始数据。不同目录的 “TB/s / TOPS / TFLOPS” 统计口径并不完全相同，跨测试比较前请先看对应说明。

| 目录 | 包含的结果 | 建议首先查看 |
| --- | --- | --- |
| [`BW/`](BW/) | L1/KVD、L2、LLC、HBM 层级与容量，DRAM/L2/LLC 峰值，DRAM 并发与参数扫描，RMSNorm 带宽 | [`BW/BW.md`](BW/BW.md)、[LLC 优化结论](BW/test_peak/results/llc_card4_optimized_20260930/README.md)、[AI Bench 缓存报告](BW/test_dram_climb/results/ai_bench_cache_card7_20260930/REPORT.md) |
| [`FA3/`](FA3/) | FlashAttention-3 在 BF16、FP16、FP8 E4M3 下的 10 组 shape 性能、功耗与 ACU profile | `FA3/results/flash_attention_fa3/*.json` |
| [`MMA_BW/`](MMA_BW/) | 小 M/N、大 K 的 MMA/GEMM 带宽测试，含 batch、layout 扫描和 PMU 分析 | [`MMA_BW/MMA_batch_PMU分析_20260930.xlsx`](MMA_BW/MMA_batch_PMU分析_20260930.xlsx)、各 sweep 的 `sweep_results.json` |
| [`POWER/`](POWER/) | Tensor Core duty-cycle 功耗扫描及完整的功耗验证框架 | `POWER/gpu/results/*/summary.json`、`telemetry.csv` |
| [`SIMT_BM-main/`](SIMT_BM-main/) | 128 个 PTX/SIMT 指令变体的吞吐、周期和生成代码 | `SIMT_BM-main/results/benchmarks_20260924_153743/result_20260924_153743.csv` |
| [`tensorcore_peak/`](tensorcore_peak/) | BF16/FP16/TF32/FP8/INT8/MXFP4 Tensor Core 峰值，以及 INT16/DP2A 补充测试 | 各精度目录下的 `result.log` 与 `.acurep` |

### `BW/`：缓存与内存带宽

- `test_l2/`：缓存共享关系与容量扫点。`l2_cluster_shared_512KB/` 扫描 1–20 blocks，用于观察 L2/LLC 命中率拐点；`capacity_private_ws*` 和 `V2_capacity_private_ws*` 扫描每 block 64 KB–32 MB 的工作集。该组访问模式观察到约 4 CU 共享 1 MB L2、约 20 CU 共享约 64 MB LLC 的拐点。每个扫点保留 `.acurep`、CSV、日志和指标图。需要注意：运行时/ACU 同时导出 32 MiB 的 “L2/LLC” 属性，而下述 AI Bench 全卡扫描又观察到 63–95 MiB 的有效 LLC 边界；这些名称、实例范围和访问模式不能直接等同。
- `test_peak/`：
  - `results/dram_card4_final_20260929/` 是卡 4 的 DRAM read 正式结果：未插桩 2117–2122 GB/s，ACU DRAM read 2118 GB/s。
  - `results/dram_card4_diag_20260930/` 包含锁频、预热、kernel 变体和 4–32 GiB 工作集诊断；充分预热后约 2.12–2.19 TB/s，锁定 1300 MHz 未继续提高峰值。
  - [`results/llc_card4_optimized_20260930/`](BW/test_peak/results/llc_card4_optimized_20260930/) 是新增的 LLC read 优化包。32 MiB 工作集、273 blocks × 256 threads 时，未插桩 2.112 TB/s，ACU 关键/full 报告分别为 2.119/2.116 TB/s，LLC hit 99.983%，DRAM read 仅约 0.493–0.497 GB/s；相比旧版约 0.387 TB/s 提升约 5.5 倍。按同次 ACU 百分比反推峰值约 2.662 TB/s，旧文档中的 6.96 TB/s 已不适用。
  - `results/rmsnorm_card4_20260930/` 包含 CUTLASS、PyTorch、FlashInfer、SGLang RMSNorm 对比。逻辑 4-stream 口径最高 3.487 TB/s，但 ACU 实际 DRAM total 最高约 1.242 TB/s，不能把逻辑带宽当作物理 HBM 带宽。
  - `BW.md` 汇总当前推荐命令与指标口径：DRAM read 约 2.12 TB/s、LLC read 约 2.12 TB/s、L2 既有测试值 1.803 TB/s；其中 ACU 的 `% of peak` 反推值只适用于对应报告口径。
- `test_dram_climb/`：
  - `results/card4_optimized_20260930/` 是推荐使用的新结果。8 GiB 工作集下，满载 read 中位数 2.191 TB/s、write 2.123 TB/s、copy（读写合计）1.804 TB/s；read 在约 28 个等效 CU 后进入平台区。
  - 同目录的 burst × stride 扫描显示：多数连续场景约 2.21–2.23 TB/s；`burst=4, stride=8×` 降至 1.719 TB/s，并有 ACU 代表点验证。
  - [`results/ai_bench_cache_card7_20260930/`](BW/test_dram_climb/results/ai_bench_cache_card7_20260930/) 是新增的卡 7 AI Bench 原始 kernel 复现实验。全工作集扫描覆盖 1 MiB–64 GiB：2.44 MiB 主要命中 KVD/L1，7.31 MiB 转向 L2，14.62–63.38 MiB 主要命中 LLC，95.06 MiB 起约 99.7% 逻辑读取到达 DRAM，因此该访问模式的有效 LLC 边界位于 63.38–95.06 MiB。
  - 同一 AI Bench 包还包含 DVFS/锁频和 `ld.ca`/`ld.cg`、blocks/SM、ILP 的 40 组参数扫描。1300 MHz 锁频把 96/128/192 MiB 的短测从约 1.58–1.60 TB/s 提高到 2.17–2.20 TB/s，但 8 GiB 仅从 2.231 提高到 2.241 TB/s；锁频参数扫描最高为 2.2546 TB/s，未达到 2.5 TB/s。优先查看 `REPORT.md`，四份 summary CSV 可二次分析，`.tgz` 是完整原始归档。
  - `acu_dram_core_ramp_full*` 与根部的 `dram_core_ramp_summary.*` 是历史结果；其中 `active_cores` 只是按 occupancy 换算的并发度，不代表物理绑定的 CU 数。

### `FA3/`：FlashAttention-3

- `results/flash_attention_fa3/`：BF16、FP16、FP8 E4M3 各 10 个 shape，全部通过；JSON 记录 shape、延迟、迭代数、TFLOPS 和输入/输出 dtype。当前吞吐范围分别约为 BF16 7.30–239.14 TFLOPS、FP16 7.28–239.38 TFLOPS、FP8 7.42–177.31 TFLOPS。
- `results/power_card3_20260929_172417/`：卡 3 的 FP16 长时间功耗场景，10 个点均通过，性能约 269.7–270.4 TFLOPS，同时保留功耗/时钟日志。
- `results/acu_fa3_compare_card3_warmup10000_20260929_204400/`：BF16/FP16/FP8 的 ACU 对比包，包含 `.acurep`、raw CSV、JSON、运行日志、环境和源码快照。这里每点仅在 profiler 范围内计 1 次，显示的 TFLOPS 不应与普通多迭代 JSON 直接横向比较。
- `acu_fa3/` 是较早的一份 ACU 报告；`config/` 保存 power 和对比实验配置；顶层 CSV、`ppu_power_clock.log` 是原始采样。

### `MMA_BW/`：MMA 带宽导向 GEMM

- 测试主体为 `A[64,16384] @ B[16384,64] -> C[64,64]`，主要在物理卡 5 上测 FP16/BF16。
- `results/mma_fp16_*` 是单点和 batch=128/256/512/4096 的 profile 包；每包含 ACU 报告、raw CSV、benchmark/功耗日志、元数据、源码快照和 SHA-256。
- `results/sweep_fp16_*` 覆盖 batch=1–4096 及 rr/rc/cr/cc layout。FP16 在 batch=4096 时达到约 70.73 TFLOPS、最低有效带宽约 2.215 TB/s；batch=1024 的 layout 对比约 64.15–67.98 TFLOPS。
- `results/sweep_bf16_*` 当前保存 batch=4096、rr layout：约 70.81 TFLOPS、最低有效带宽约 2.217 TB/s。
- `MMA_batch_PMU分析_20260930.xlsx` 汇总了 PMU 分析，`README.md`、脚本和 Python 文件用于复现。

### `POWER/`：功耗曲线

- `gpu/` 是完整的 `gpu_power_validation` 工程，含 case YAML、runner、workload、文档、测试及第三方依赖；真正的本机结果集中在 `gpu/results/`，不要把 `third_party/**/results` 当成本次设备数据。
- `gpu/results/` 有 5 次 `power_gpu_op_tc_000` 运行，分别对应默认卡、GPU 1、GPU 2、GPU 7；其中 3 次有完整 `summary.json`，其余保留 telemetry 和 stdout/stderr。
- GPU 1 的 0%→100% duty-cycle 平均功耗约 233→328 W；GPU 2 约 231→327 W。默认卡那次 0% 点约 439 W 且曲线异常，不适合作为正常基线结论，应结合进程占用和原始 telemetry 排查。
- 每个完整结果目录中：`summary.json` 是聚合统计，`telemetry.csv` 是逐采样功耗/利用率/频率，`case.yaml` 是当次配置，`stdout.log`/`stderr.log` 是运行记录。`POWER/ppu_power_clock.log` 是额外的板卡功耗/时钟日志。

### `SIMT_BM-main/`：SIMT/PTX 指令微基准

- `results/benchmarks_20260924_153743/` 汇总 128 个指令变体，类别包括 add、mul、mad、fma、div、min/max、sqrt、tanh、cos、ex2。
- `result_20260924_153743.csv` 给出实际 PTX 指令、输入/输出类型、线程数、迭代数、总操作数、执行周期、TFLOPS 和 Ops/Cycle/SM。
- 每个变体同时保留生成的 `.cu`、可执行文件、反汇编 `.dump` 和编译错误 `.err`，`run.log` 记录批处理过程；`ex2/acu_reports/` 另有 5 份 ex2 近似指令的 ACU 报告。
- 部分整数行记录了异常小的周期数并得到不合理的超高吞吐，作为对外数字前应先结合 `.dump` 检查编译器是否消除了循环或计时是否有效。

### `tensorcore_peak/`：Tensor Core 与整数峰值

| 结果目录 | 测得吞吐 |
| --- | ---: |
| `results/tf32/` | 185.533 TOPS |
| `results/fp16/` | 369.066 TOPS |
| `results/bf16/` | 369.552 TOPS |
| `results/int8/` | 392.552 TOPS |
| `results/fp8_e4m3/` | 734.833 TOPS |
| `results/fp8_e5m2/` | 734.895 TOPS |
| `results/mxfp4/` | 836.667 TOPS，样本校验通过 |
| `results_v3/int16_mul/` | 127.486 TOPS |
| `results_v3/int16xint8_dp2a/` | 356.437 TOPS（178.219 TMAC/s） |

- `results/` 是主要精度结果；每个目录包含 `result.log`、ACU 运行日志和 `.acurep`，根部 `ppu_smi_device7.log` 记录设备状态。
- `results_v2/` 是 MXFP4 的补充/复测数据；`results_v3/` 是 INT16 MUL、INT16×INT8 DP2A，以及未形成有效 MMA 结果的 `int16_mma` 尝试。
- `build/`、`build_v3/`、顶层源码与运行脚本用于复现，不属于汇总数据本身。

### 常见结果文件说明

| 文件类型 | 用途 |
| --- | --- |
| `README.md` / 汇总 CSV / JSON / XLSX | 已整理的结论和聚合数据，展示时优先使用 |
| `.acurep` | ACU profiler 原始报告，可重新打开检查硬件计数器 |
| `*_raw.csv` / `telemetry.csv` | profiler 或功耗采样的原始表格，用于二次分析 |
| `result.log` / `benchmark.log` / `stdout.log` | 程序参数、计时、吞吐及运行输出 |
| `snapshot/`、`sha256.txt`、源码副本 | 固化当次代码与环境，便于复现和核验 |
