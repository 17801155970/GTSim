# RMSNorm 带宽复现实验（物理卡 4）

## 核心结论

对方所说的 RMSNorm `2.5+ TB/s` 很可能是真实的，但它是按算子逻辑访问量计算的**有效带宽**，不是 ACU 统计的物理 DRAM 带宽，因此与纯 DRAM read benchmark 的 `2.12 TB/s` 不矛盾。

服务器现有 CUTLASS `device_rmsnorm.h` 已在 PPU SDK 上成功编译运行。固定 1 GiB FP16 输入时：

| hidden | 平均时间 | input+output 口径 | RMSNorm 逻辑 4-stream 口径 |
| ---: | ---: | ---: | ---: |
| 512 | 2.236856 ms | 0.960 TB/s | 1.920 TB/s |
| 1024 | 2.259614 ms | 0.950 TB/s | 1.901 TB/s |
| 2048 | 1.680984 ms | 1.278 TB/s | **2.555 TB/s** |
| 4096 | 1.776063 ms | 1.209 TB/s | 2.418 TB/s |
| 8192 | 1.875604 ms | 1.145 TB/s | 2.290 TB/s |
| 16384 | 1.424539 ms | 1.508 TB/s | **3.015 TB/s** |
| 32768 | 1.324697 ms | 1.621 TB/s | **3.242 TB/s** |
| 65536 | 1.231719 ms | 1.744 TB/s | **3.487 TB/s** |
| 131072 | 1.281952 ms | 1.675 TB/s | **3.350 TB/s** |
| 262144 | 1.587886 ms | 1.353 TB/s | **2.705 TB/s** |

这里的“逻辑 4-stream”来自 CUTLASS 源码实际执行的四类指令流：

1. 第一遍读取 input，计算平方和。
2. 第二遍读取 input。
3. 按元素读取 weight。
4. 写 output。

计算公式为 `4 × input_bytes / time`。但 weight 很小且所有行重复使用，input 的第二遍也紧接第一遍执行，因此大量访问命中缓存，不能把这 4 份逻辑字节都算成 HBM 物理流量。

## ACU 实际 DRAM 结果

两组都使用 1 GiB FP16 input：

| 指标 | hidden=4096 | hidden=32768 |
| --- | ---: | ---: |
| ACU DRAM read | 0.434 TB/s | 0.627 TB/s |
| ACU DRAM write | 0.427 TB/s | 0.615 TB/s |
| ACU DRAM total | 0.861 TB/s | **1.242 TB/s** |
| 实际 DRAM read bytes | 1.074 GB | 1.075 GB |
| 实际 DRAM write bytes | 1.056 GB | 1.055 GB |
| L2 hit rate | 20.56% | 40.87% |
| LLC hit rate | 50.09% | **62.16%** |
| PPU DRAM throughput | 26.38% | 37.87% |
| memory-throttle stall | 0 | 0 |

虽然逻辑访问量约为 4 GiB，ACU 只看到约 1.075 GB 读和 1.055 GB 写，总物理流量约 2.13 GB。这直接证明第二遍 input 和 weight 的大部分访问由 L2/LLC 提供。

ACU kernel replay 会降低该次运行的 per-second 值，因此判断缓存复用时应重点看物理字节数和 hit rate。即使按未插桩时间折算，RMSNorm 的物理 DRAM 总带宽也明显低于其 2.5–3.2 TB/s 的逻辑有效带宽。

## 其他库结果（hidden=4096）

大工作集下：

- PyTorch RMSNorm：input+output 约 0.97 TB/s。
- FlashInfer Triton RMSNorm：input+output 约 0.82 TB/s。
- SGLang one-pass Triton：大 shape 约 0.29–0.32 TB/s。
- CUTLASS vectorized RMSNorm：充分升频后的 input+output 约 1.21 TB/s；较冷的首次实验约 0.87 TB/s。

因此并不是任意 RMSNorm 都能达到 2.5+；需要 CUTLASS 实现、合适的 hidden size，并采用逻辑访问量口径。

## 与 DRAM read benchmark 的关系

- `dram_bw.cu` 的 2.12 TB/s 来自 `dram__bytes_read.sum.per_second`，工作集远大于 LLC，LLC hit 接近 0，代表真实 HBM 读流量。
- CUTLASS RMSNorm 的 2.5–3.2 TB/s 来自逻辑字节计数，其中大量读取命中缓存；ACU 实际 DRAM total 约 1.24 TB/s。
- 所以 RMSNorm 的高数字不能用于证明纯 DRAM read 应达到 2.5 TB/s。
- 动态功耗/频率状态会影响短基准的重复性，但不是 RMSNorm 逻辑带宽高于 DRAM 带宽的根因。

## 是否需要锁频

需要把“结果稳定”和“解释 2.5+”分开：

- 建议锁频（如果平台允许）或增加持续预热，用来减少短测试的波动。卡 4 在 `hidden=32768` 的五次独立运行中，即使每次都有 100 次 warmup，时间仍从 `1.714 ms` 逐步降到 `1.333 ms`，逻辑带宽从 `2.506 TB/s` 升到 `3.220 TB/s`。同期功耗从约 `157 W` 升到 `350 W`；管理工具只暴露了固定的 `1600 MHz` memory clock，graphics clock 显示 N/A。
- `hidden=4096` 在设备进入高功耗状态后稳定在 `1.775–1.776 ms`，说明足够长的跨进程预热能改善稳定性。
- 锁频不能把 RMSNorm 的 `3.2 TB/s` 解释成物理 HBM 带宽。ACU 仍只统计到约 `2.13 GB` 的物理 DRAM 流量，而不是 4 GiB 逻辑流量。
- 同一高功耗阶段，纯 DRAM read 程序五次的 `requested_user_BW` 为 `1.798–1.837 TB/s`；此前 ACU 的真实 DRAM read 指标约为 `2.12 TB/s`。两种数值口径也不能混用。

因此，后续正式表格建议：先做数秒级持续预热，能锁则锁定允许的最高稳定频点；同时以 ACU `dram__bytes*.per_second` 作为物理 DRAM 结论，以算子公式值明确标注为“logical/effective bandwidth”。

## 文件说明

- `cutlass_rmsnorm_bench.cu`：CUTLASS RMSNorm 独立基准
- `rmsnorm_bw_bench.py`：PyTorch/FlashInfer/SGLang 对比基准
- `hidden_sweep_cutlass_1gib.log`：hidden 512–32768 扫描
- `hidden_sweep_cutlass_large_1gib.log`：hidden 65536–262144 扫描
- `bench_cutlass.log`：hidden=4096 的工作集扫描
- `bench_all.log`：PyTorch 与 FlashInfer 结果
- `bench_sglang_onepass.log`：SGLang one-pass 结果
- `repeatability_card4.log`：卡 4 功耗状态和 RMSNorm 重复性数据
- `dram_repeat_card4.log`：升频后纯 DRAM read 的五次重复结果
- `cutlass_rmsnorm_h32768_metrics.acurep`：峰值 shape ACU 报告
- `cutlass_rmsnorm_h32768_metrics_raw.csv`：峰值 shape ACU raw CSV
- `cutlass_rmsnorm_h4096_metrics.acurep`：常用 shape ACU 报告
- `cutlass_rmsnorm_h4096_metrics_raw.csv`：常用 shape ACU raw CSV
