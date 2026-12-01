# DRAM 2.5+ TB/s 差距诊断（物理卡 4）

## 结论

锁频不是当前 `2.12 TB/s -> 2.5+ TB/s` 差距的主要原因。锁定 CU 频率可以消除冷启动首轮的 DVFS 抖动，但程序已有 100 次预热时，锁频前后结果相同。HBM 始终运行在唯一支持的 1600 MHz，正式负载期间 CU 已稳定在最高 1300 MHz。

当前更像是 kernel/编译器生成的内存请求发射效率上限，而不是 LLC 命中、功耗墙、温度或 HBM 频率问题。要复现别人测到的 2.5+，最关键的是拿到对方的同一份源码或二进制，并核对其带宽口径。

## 锁频 A/B

| 场景 | 计时前 CU 状态 | 预热 | 带宽 |
| --- | ---: | ---: | ---: |
| 未锁频、冷启动 | 200 MHz | 1 次 | 1580.873 GB/s |
| 未锁频 | 动态升至 1300 MHz | 100 次 | 2123.763 GB/s |
| CU 锁定 1300 MHz | 1300 MHz | 1 次 | 2122.798 GB/s |

因此：

- 短测或只预热 1 次时，锁频很有用。
- 当前正式程序预热 100 次后，锁频没有峰值收益。
- 锁定 1300 MHz 时，即使空闲功耗也从约 157 W 升到约 328 W，不建议长期保持。
- 本次临时锁频测试结束后已执行 `ppu-smi -i 4 -rpc`，恢复默认动态时钟。

## 运行期状态

500 次迭代长跑结果为 `2120.633 GB/s`。运行期采样显示：

- CU：1300 MHz（最高频率）
- HBM：1600 MHz（唯一支持的内存频率）
- CU/Core utilization：100%
- 功耗约 500–512 W，低于 850 W enforced power limit
- ACU memory-throttle stall：0
- 温度：PPU 38°C 左右，显存 56–57°C

没有功耗或温度节流证据。

## Kernel 变体结果

同一 16 GiB 工作集、`156 blocks x 512 threads`、100 次预热：

| 变体 | 带宽 |
| --- | ---: |
| 当前 `uint4 + XOR` | 2121.797 GB/s |
| `ulonglong2 + XOR` | 2119.874 GB/s |
| 2 路分区 ILP | 1238.105 GB/s |
| 4 路分区 ILP | 1047.119 GB/s |
| 4 路顺序 ILP | 1425.789 GB/s |
| 8 路顺序 ILP | 975.818 GB/s |
| volatile 四次 32-bit 强制读 | 486.660 GB/s |

简单 unroll、多累加器或 volatile 读取都更差。分区 ILP 还会因地址映射和额外地址计算产生明显退化。当前 `uint4` 路径已经是这些高层 CUDA C++ 写法中的最佳结果。

## 工作集扫点

| 工作集 | 带宽 |
| ---: | ---: |
| 4 GiB | 1470.977 GB/s |
| 8 GiB | 2148.324 GB/s |
| 12 GiB | 2135.204 GB/s |
| 15 GiB | 2125.431 GB/s |
| 16 GiB | 2128.446 GB/s |
| 17 GiB | 2154.006 GB/s |
| 20 GiB | 2175.086 GB/s |
| 24 GiB | 2180.243 GB/s |
| 32 GiB | 2186.902 GB/s |

16 GiB 不是特殊的 HBM 分区冲突点。更大工作集略升到约 2.19 TB/s，但仍达不到 2.5+。

## 为什么别人可能测到 2.5+

需要逐项核对以下差异：

1. 是否使用厂商手写 load intrinsic/汇编，而不是带 XOR 消费链的普通 CUDA C++ kernel。
2. 报告的是 `dram__bytes_read.sum.per_second`，还是 copy 的读写总和、`dram__bytes.sum.per_second` 或应用层的 2 倍计数。
3. 是否使用同一 SDK/驱动/固件、ECC 状态和同型号卡。
4. 是否是同一工作集、线程布局和重复次数。
5. 是否把 ACU kernel replay 后的 event 时间误用于计算，或只取了预热后的最好一次。

目前 ACU 的实际 DRAM read 约 2.118 TB/s，与程序根据 16 GiB x 20 计算出的 2.12 TB/s 一致，所以本程序不存在明显的字节数虚算。

下一步最有价值的动作不是继续盲扫 block 或长期锁频，而是拿到“2.5+”那份代码/命令/ACU 指标，在同一张 4 号卡、同一驱动环境下直接 A/B。若对方依赖低级加载指令，则需要使用 PPU SDK 对应的 load intrinsic 或厂商带宽样例，而不是继续给当前 XOR kernel 增加 unroll。

## 文件

- `clock_lock_test.log`：锁频与预热 A/B
- `dmon_baseline.csv`：运行期频率、利用率、功耗和温度
- `run_baseline_500.log`：500 次迭代基线
- `workset_sweep.log`：4–32 GiB 工作集扫点
- `run_volatile_156x512.log`：全部 kernel 变体结果
- `dram_read_ilp_diag.cu`：诊断源码，不是正式 benchmark 源码
