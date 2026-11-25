# Issue 005 · PPU 1.5 单卡性能参数与真武 M890P 公开数据核对

**状态：开放，2026-11-25。** 39 CU、每 CU 共享内存及标称显存容量与公开资料相符。BF16/FP8 矩阵峰值的量级和比例有微基准支持。差距最大的是全卡 LLC 读带宽，配置值约为公开峰值的 **2.40 倍**。对 DeepSeek 算子时间影响较大、仍缺同口径验证的还有 HBM 持续带宽、缓存有效容量和寄存器限制下的 block 并驻数。

**核对基线。** 本地工作区的 `configs/ppu15/device.cfg` 与远端 `liteserver-wch:/home/wch/work/ppu/issue4-section11-aYLzhE/source/configs/ppu15/device.cfg` 内容一致，SHA-256 为 `6cd246a3bbe7c82c62bb4c6be656af2ce538c6b89ec1cd17c3b041791c3e6c9a`。同一服务器的 `/home/wch/work/ppu/gtsim` 保留了另一份旧配置（1.0 GHz、96 GiB、1.0 TB/s HBM、320 KiB 寄存器/CU）。复核流水图时应记录实际加载的配置。从本节往下均使用 Issue 4 工作区的 144 GB 配置，带宽按十进制字节/s，缓存端口按核心周期换算。[设备配置](../../configs/ppu15/device.cfg) · [参数校验清单](../ppu-1.5-calibration.md) · [Issue 004](004-deepseek-v41-ppu15-performance-fidelity.md)

## 1. 哪些参数可以对上

| 参数 | GTSim 当前值 | 公开证据与可确认范围 |
| --- | --- | --- |
| CU 和共享内存 | `cu_count=39`，`shared_bytes_per_cu=262144`（256 KiB） | 平头哥 M890 GEMM 文章列出 39 CU、256 KB SMEM/CU、8 WE/CU；独立 M890P 微基准也报告 39 CU。每 CU 的容量标称值相符。TSM 带宽和 bank 时序需分别校准。[平头哥开发者中心，BF16 DenseGemm Memory-Bound](https://developer.t-head.cn/) · [M890P 微基准](https://gitcode.com/xxy20183691/BM) |
| HBM 容量 | `dram_size_bytes=144000000000` | 官方产品单页列出 144 GB HBM。模型采用十进制 GB，与产品标称一致；设备运行时可见字节数另计。[M890 产品单页](https://thead-marketing-public.oss-cn-hangzhou.aliyuncs.com/1784383481261/be3e07e25506b4eeec10d0d865275ad1.pdf) |
| 核心频率 | `core_frequency_mhz=1300` | M890P 微基准有锁频 1300 MHz 的记录，因此该值可对应一个可复现工况。比较微秒数时需记录实测运行频率。[M890P 微基准，BW 锁频实验](https://gitcode.com/xxy20183691/BM) |
| BF16 / FP8 矩阵吞吐 | 415.3 / 830.7 TFLOP/s，全卡理论峰值 | 以 FMA 计 2 FLOP，BF16 为 `39 × 1.3 GHz × 2 × 16 × 16 × 16`，FP8 把指令 K 改为 32。M890P 矩阵微基准报告 BF16 369.552、FP8 E4M3 734.833 万亿次/s，分别约为模型上限的 89.0%、88.5%，实测比例 1.99。该证据支持聚合吞吐量级和精度比例。单条 MMA 的依赖延迟需要独立测量。[M890P 微基准，tensorcore_peak](https://gitcode.com/xxy20183691/BM) |

## 2. 哪些参数对不上，或只有部分证据

| 项目 | 配置与公开值 | 对仿真的影响与判断 |
| --- | --- | --- |
| **全卡 LLC 读带宽** | `device_cache_bytes_per_cycle=4923`，在 1.3 GHz 下为 **6.40 TB/s**。平头哥文章列出峰值 **2.664 TB/s**、实测读 2.25 TB/s。独立测试在 LLC 命中率 99.983% 时测得约 2.12 TB/s，按同次 ACU 利用率反推峰值约 **2.662 TB/s**。[平头哥开发者中心](https://developer.t-head.cn/) · [LLC 微基准](https://gitcode.com/xxy20183691/BM) | 公开的两组峰值一致。若配置字段表示这条全卡 LLC 读路径，同口径取值约 **2049 B/核心周期**。现值会高估缓存命中流量的服务能力，当该端口成为瓶颈时会低估完成时间。写端口需要独立证据。 |
| **HBM 持续读写** | `dram_bandwidth_gbps=3200` 在本模型中表示 **3200 GB/s**。M890P 上 8 GiB 工作集的满载读、写、copy 中位数分别为 **2.191、2.123、1.804 TB/s**，其中 copy 按读写字节合计。产品单页中的 800 GB/s 指片间 ICN，128 GB/s 指主机接口。[DRAM 微基准](https://gitcode.com/xxy20183691/BM) · [M890 产品单页](https://thead-marketing-public.oss-cn-hangzhou.aliyuncs.com/1784383481261/be3e07e25506b4eeec10d0d865275ad1.pdf) | 3.20 TB/s 来源于项目提供的峰值规格；公开产品单页未列出 HBM 理论峰值。公开数据给出了可复现的**持续**带宽目标。需比较同负载的 GTSim 实际 DRAM 字节数和耗时，才能判断流式权重读取是否偏快。 |
| **CE L2 分组和容量** | 每组最多 4 CU，`local_cache_bytes=1572864`（1.5 MiB/组）。公开工作集扫描在约 4 CU 共享、容量约 1 MB 处观察到拐点。模型全卡读预算约 2.795 TB/s，公开仓列有 1.803 TB/s 的 L2 实测值。[缓存工作集扫描与带宽汇总](https://gitcode.com/xxy20183691/BM) | 4 CU 分组有支持，1.5 MiB/组与该扫描拐点有差距。读带宽仍需核对参与组数和饱和度。对同组 block 复用的判断会影响下游 LLC 请求量。 |
| **全卡 LLC 有效容量** | `device_cache_bytes=33554432`（32 MiB，全卡单一资源）。公开运行时/ACU 有 32 MiB 的缓存属性；另一组全卡扫描在 63.38 MiB 时仍主要命中 LLC，至 95.06 MiB 时约 99.7% 的逻辑读取到达 DRAM。[M890P 缓存容量扫描](https://gitcode.com/xxy20183691/BM) | 32 MiB 有属性值依据，其实例范围尚未明确。跨 CE 的地址分布和复用方式会影响有效容量。直接把属性当作整卡唯一容量，可能提前把跨 block 复用流量计入 HBM。 |
| **寄存器容量和 block 并驻** | `register_bytes_per_cu=131072`（128 KiB）。公开技术文章支持 8 WE/CU、512 项/WE；由此换算为字节仍依赖模型假设的 32 B/项。仓内历史截图记录 256 线程/block、40 个寄存器/线程、0 B 共享内存和 52.51 waves。[平头哥开发者中心](https://developer.t-head.cn/) · [仓内 OCC-03 与截图口径](../ppu-1.5-calibration.md) | 按 4 B/线程寄存器，每 block 为 40 KiB，模型最多并驻 **3 个**。若截图来自同一 SKU，且 waves 按 16384 个 block、39 CU 和理论驻留计算，则对应 **8 个**，至少需 320 KiB/CU。截图仅构成有条件的冲突。需核实 SKU、分配单位和 `Block Limit Registers`，再决定 CU 预算。该值直接改变排队轮数。 |

## 3. 仍缺逐项校准的周期参数

| 资源 | 当前假设 | 需要补的观测 |
| --- | --- | --- |
| MMA | BF16、FP8 均按每 CU 一个聚合矩阵实例、发射间隔 1 周期、结果延迟 16 周期、操作数读取 1 周期 | 独立累加链测饱和吞吐，单累加链测依赖延迟，交替覆盖片段测操作数释放。三者分别影响流水图上的发射、等待和覆盖。 |
| SIMD、SFU、归约 | 普通向量操作 128、exp/exp2 为 16、FP32 div 为 4 元素/CU/周期，尾延迟均为 4 周期。shuffle 发射间隔 1、结果延迟 5 周期，CTA barrier 到齐后释放 1 周期 | 对照相同精度和编译选项下的指令序列、独立吞吐和依赖链。公开 SIMT 测试已有 add、div、ex2 等结果目录，本次未核实逐变体数值。转换和打包也需核对其机器指令展开。[M890P SIMT 微基准](https://gitcode.com/xxy20183691/BM) |
| AIU、TSM、load/store | AIU 启动 16 周期、发令间隔 1 周期、64 B/周期；TSM 128 B/周期、延迟 8 周期；普通 load/store 宽 128 B/周期、尾延迟 4 周期 | 以冷热工作集、tile 大小、并发命令数和 bank 冲突模式区分请求发出、目的端写入和消费者可读时刻。 |
| 缓存和显存时序 | L2、LLC、DRAM 延迟分别为 30、100、300 周期；L2/LLC 写预算分别为 128 B/组/周期、1024 B/全卡/周期；显存服务时钟 1000 MHz | 冷热依赖读链测延迟，连续写与混合读写测端口和队列。显存服务 tick 是模拟参数。 |
| CU 驻留与调度 | 上限 8 block、64 warp/CU；TIR 寄存器估算按 4 B 字，warp/block 额外分配取整均为 0；启动和补入 block 的延迟均为 0 | 用编译器实际寄存器分配、不同 block 大小和占用率报告分离寄存器、TSM、warp 和 block 上限。对短 kernel 另测启动与补入开销。[Issue 004](004-deepseek-v41-ppu15-performance-fidelity.md) |

## 4. 验收顺序

- [ ] **LLC 读端口。** 明确 `device_cache_bytes_per_cycle` 所覆盖的路径。回放 LLC 高命中读，记录 LLC/DRAM 实际字节数、用时和吞吐，分别对照约 2.66 TB/s 的峰值与 2.12–2.25 TB/s 的公开实测点。
- [ ] **HBM 及缓存容量。** 对齐 8 GiB 的读、写、copy 三种工作量，记录同一计量口径下的持续带宽。另扫跨 CU 工作集，逐级比较命中、下行字节和容量拐点，区分带宽设置和流量估算造成的偏差。
- [ ] **寄存器驻留。** 在同一 M890P SKU 上扫描每线程寄存器数和 block 大小，保留后端分配与 Asight 占用率报告。用实际限制资源和并驻数核对 GTSim 准入结果。[Asight Launch Statistics 与 Occupancy](https://help.aliyun.com/zh/document_detail/3030030.html)
- [ ] **周期与算子验证。** 用微基准校准矩阵、向量和搬运服务时间，再用未参与拟合的 DeepSeek GEMM、量化和 attention 形状对比耗时。记录频率、编译选项、配置哈希及缓存冷热状态，并在通用设备配置或对应资源模型中落实修正。
