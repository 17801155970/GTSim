# LLC 读带宽优化（物理卡 4）

## 结论

旧版 `28 MiB / 5000 iters / 1024 blocks / 256 threads` 的完整 ACU 报告中，`llc__bytes_load_pipe_fabric.sum.per_second` 只有约 `0.387 TB/s`。优化后关键指标报告和 full 报告分别得到 `2.119 TB/s` 和 `2.116 TB/s`，提升约 **5.5 倍**。

最终推荐命令：

```bash
CUDA_VISIBLE_DEVICES=4 ./llc_bw 32 5000 0
```

`blocks=0` 表示自动选择常驻 grid。本卡有 39 个 CU，内核 occupancy 上限为每 CU 8 blocks；实测最佳配置为每 CU 7 blocks，即 `273 blocks`。

## 最终 ACU 结果

| 指标 | 关键指标报告 | full 报告 |
| --- | ---: | ---: |
| LLC load bandwidth | **2.119 TB/s** | **2.116 TB/s** |
| LLC hit rate | 99.983% | 99.983% |
| LLC throughput | 79.581% | 79.484% |
| L2 hit rate | 3.729% | 3.598% |
| L2 load bandwidth | 2.190 TB/s | 2.211 TB/s |
| KVD load bandwidth | 2.907 TB/s | 2.896 TB/s |
| DRAM read bandwidth | 0.493 GB/s | 0.497 GB/s |
| grid / block | 273 / 256 | 273 / 256 |

未插桩运行的程序口径为 `2.112 TB/s`。关键指标和 full 报告互相吻合，且 DRAM 流量接近零，说明测到的是 LLC 命中路径，而不是 HBM。

按 ACU 的百分比反推，本次运行状态下 LLC 峰值约为：

```text
2.119 TB/s / 79.581% = 2.662 TB/s
```

因此旧文档中的 `6.96 TB/s` 理论值不适用于这张卡的当前 ACU 报告口径。

## 旧代码为什么低

1. **1024 blocks 产生多个执行 wave。** 本内核最多常驻 `39 × 8 = 312` blocks。旧 grid 会分成多批执行，而每个 block 在退出前连续完成 5000 轮自己的小分区。这些小分区容易留在 L2，导致旧报告 L2 hit 约 `63.0%`，真正到 LLC 的流量很少。
2. **工作集容量判断错误。** ACU 报告的 `device__attribute_llc_cache_size` 是 `33554432` bytes，即 **32 MiB**，不是原注释中的 64 MB。容量扫描表明 32 MiB 仍保持 99.98% LLC hit；33 MiB 已开始明显落到 DRAM。
3. **旧 offset 周期太短。** `offset = t × 1024` 在 32 MiB `uint4` 工作集上仅 2048 轮就重复映射。5000-iter 长测会重新训练相同的 L2 set。新代码使用奇数步长 `65535`，对二次幂工作集具有完整周期，同时保持 warp 内连续合并访问。
4. **设备空闲功耗状态影响峰值。** 新代码在正式计时和 profiler range 之前运行 1.5 秒 ALU-only 升频内核。它不会访问 LLC 测试数组，也不会提前把目标分区训练到 L2。

## 代码变化

- 默认工作集从 48 MiB 改为 32 MiB。
- 查询 CU 数和内核 occupancy，自动选择 `7 blocks/CU`。
- 对过大的用户 grid 自动限流；旧命令传入 `1024` 时会实际使用 `273 blocks`。
- 轮间偏移步长从 `1024` 改为 `65535`。
- 加入独立功耗预热和短 LLC 装载预热。
- 输出 requested/effective blocks，便于确认实际执行配置。

## 文件

- `llc_bw.cu`：优化后的源码
- `recommended_32m_auto.log`：推荐配置未插桩结果
- `compat_28m_1024.log`：旧命令兼容行为；会自动限流到 273 blocks
- `llc_read_card4_metrics.acurep` / `_raw.csv`：关键指标报告
- `llc_read_card4_full.acurep` / `_raw.csv`：完整报告
- `commands.log`：复现命令
