# DRAM 并发爬坡与 burst/stride 扫描（物理卡 4）

## 测试配置

- 设备：ZW-M890P，物理卡 4
- DRAM 理论峰值：3.27 TB/s
- 工作集：8 GiB
- 编译：`nvcc -O3 -arch=sm_89`
- 每点：10 次正式迭代，3 次独立重复，取中位数
- 线程块：512 threads
- 设备报告：39 CU
- read/write/copy kernel 的 occupancy：4 resident blocks/CU
- 满载启动：156 blocks

程序启动前先以满载配置持续预热。每个测量进程内部另有 2 次 warmup；burst/stride 测试内部有 10 次 warmup。

`equivalent_cus` 定义为 `blocks / resident_blocks_per_cu`，用于表达相对满载并发度。CUDA/PPU 调度器不会把这些 block 固定到指定 CU，因此它不是“物理启用了几个 CU”的直接测量。

## 并发爬坡结果

### Read

| equivalent CU | blocks | 中位带宽 (TB/s) | 相对 3.27 TB/s 利用率 |
| ---: | ---: | ---: | ---: |
| 1 | 4 | 0.072 | 2.2% |
| 4 | 16 | 0.299 | 9.1% |
| 8 | 32 | 0.608 | 18.6% |
| 12 | 48 | 0.889 | 27.2% |
| 16 | 64 | 1.185 | 36.2% |
| 20 | 80 | 1.446 | 44.2% |
| 24 | 96 | 1.673 | 51.2% |
| 28 | 112 | 1.887 | 57.7% |
| 32 | 128 | 1.946 | 59.5% |
| 36 | 144 | 2.095 | 64.1% |
| 39 | 156 | **2.191** | **67.0%** |

完整 read 列表以及 write/copy 数据见 `core_ramp_summary.csv`。

- read 基本随并发度增加，在 28 个等效 CU 后进入平台区。
- 36/39 等效 CU 为 2.095 TB/s，相对 3.27 TB/s 的利用率为 64.1%，同时达到本次实测满载值的 95.6%。
- 满载 read 中位数为 2.191 TB/s，相对 3.27 TB/s 理论值约 67.0%。
- 旧报告的 ACU read 最好值约 1.635 TB/s；新 kernel 的 ACU baseline 为 2.218 TB/s，提升约 35.7%，相对理论峰值利用率为 67.8%。
- burst/stride 扫描最佳值为 2.229 TB/s（burst=2、stride=2），相对理论峰值利用率为 68.2%。
- write 满载为 2.123 TB/s（64.9%）。copy 按 read+write 合计为 1.804 TB/s（55.2%）。
- write/copy 随 block 数存在明显非单调点，说明 grid-stride 与地址/分区映射也影响结果，不能把横轴简单解释为真实 CU 数。

## Burst × stride 结果

定义：每个 warp 的一次合并 `uint4` load 为 512 B transaction。`burst_tx` 表示跳转前连续执行多少个 512 B transaction；`stride_tx` 表示相邻 burst 起点的间隔。所有单次 transaction 都保持 warp 内完全合并。

下表为未插桩的 requested read bandwidth 中位数，单位 TB/s；列是 `stride_tx / burst_tx`：

| burst | burst bytes | 1× | 2× | 4× | 8× |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 B | 2.162 | 2.157 | 2.013 | 1.948 |
| 2 | 1 KiB | **2.229** | 2.212 | 2.205 | 2.130 |
| 4 | 2 KiB | 2.160 | 2.033 | 1.828 | **1.719** |
| 8 | 4 KiB | 2.219 | 2.226 | 2.104 | 2.217 |
| 16 | 8 KiB | 2.210 | 2.210 | 2.215 | 2.203 |

结论：

- 连续覆盖全部 8 GiB 时，burst=2/8/16 都在约 2.21–2.23 TB/s；burst=1 为 2.162 TB/s。更长 burst 并没有继续线性提升。
- burst=4 对大 stride 明显敏感，8× stride 降到 1.719 TB/s；burst=8/16 对同样的 stride multiplier 不敏感。这更像地址/内存分区映射或该模板的请求调度差异，而不是简单的“stride 越大越慢”。
- stride>burst 时每次迭代只访问输入的一部分；CSV 的 `coverage_pct` 明确记录了覆盖率，所以不同 stride 的总时间不能直接比较，只比较按实际 load 字节数计算的带宽。

## ACU 验证

| case | 逻辑请求/iter | ACU DRAM read bytes | ACU DRAM read | 结论 |
| --- | ---: | ---: | ---: | --- |
| burst=1, stride=1 | 8 GiB | 85.901 GB（10 iter） | 2.218 TB/s | 全部是物理 DRAM 流量 |
| burst=4, stride=32 | 1 GiB | 10.740 GB（10 iter） | 1.679 TB/s | stride 降速真实存在，不是计时假象 |
| burst=16, stride=128 | 1 GiB | 10.738 GB（10 iter） | 2.211 TB/s | 高带宽仍是物理 DRAM，不是 LLC 虚高 |

ACU 看到的物理读字节数与 kernel 按指令数计算的请求字节数一致。即使覆盖率只有 12.5%，重复 10 次也没有被缓存口径虚增；burst=4 的下降应继续从分区映射、请求合并/调度和生成指令角度分析。

## 文件

- `core_ramp_raw.csv`：126 次 read/write/copy 原始运行
- `core_ramp_summary.csv`：每点三次重复的中位数/min/max
- `burst_stride_raw.csv`：60 次 burst/stride 原始运行
- `burst_stride_summary.csv`：burst/stride 汇总
- `commands.log`：完整命令与程序输出
- `acu_burst*_raw.csv`、`.acurep`：三个代表点的 ACU 原始结果
- `dram_climb_visualization.xlsx`：基于 3.27 TB/s 重算的利用率、并发爬坡图和 burst/stride 热力图
