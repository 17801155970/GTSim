# Issue 005 · PPU 1.5 单卡性能参数与真武 M890P 公开数据核对

**开放，更新于 2026-11-26。** 默认 M890P profile 已采用 512 KiB 寄存器/CU、64 block/CU、144 GiB HBM，以及[第 6 节](#bw-20261126)的缓存带宽。CE L2 使用独立的 fabric 读回预算。TSM 与 KVD 是否竞争容量，以及 AIU、TSM 各端口的字节吞吐和延迟仍待校准。[本轮证据及板上验收](#mem-20261126)

**首次内网冒烟结果见第 5 节。** 目标卡的设备属性和 occupancy API 汇总支持 512 KiB 寄存器/CU，且至少一种配置允许 28 个 block/CU。第 1 至 4 节保留冒烟前的公开资料核对基线。

**首次核对基线。** 第 1 至 5 节比较的是 Issue 4 的旧 profile。副本位于 `liteserver-wch:/home/wch/work/ppu/issue4-section11-aYLzhE/source/configs/ppu15/device.cfg`，SHA-256 为 `6cd246a3bbe7c82c62bb4c6be656af2ce538c6b89ec1cd17c3b041791c3e6c9a`。同一服务器的 `/home/wch/work/ppu/gtsim` 保留了另一份旧配置（1.0 GHz、96 GiB、1.0 TB/s HBM、320 KiB 寄存器/CU）。复核流水图时应记录实际加载的配置。带宽按十进制字节/s，缓存端口按核心周期换算。[当前设备配置](../../configs/ppu15/device.cfg) · [参数校验清单](../ppu-1.5-calibration.md) · [Issue 004](004-deepseek-v41-ppu15-performance-fidelity.md)

## 1. 哪些参数可以对上

| 参数 | GTSim 当前值 | 公开证据与可确认范围 |
| --- | --- | --- |
| CU 和共享内存 | `cu_count=39`，`shared_bytes_per_cu=262144`（256 KiB） | 平头哥 M890 GEMM 文章列出 39 CU、256 KB SMEM/CU、8 WE/CU；独立 M890P 微基准也报告 39 CU。每 CU 的容量标称值相符。TSM 带宽和 bank 时序需分别校准。[平头哥开发者中心，BF16 DenseGemm Memory-Bound](https://developer.t-head.cn/) · [M890P 微基准](https://gitcode.com/xxy20183691/BM) |
| HBM 容量 | `dram_size_bytes=144000000000` | 官方产品单页列出 144 GB HBM。模型采用十进制 GB，与产品标称一致；设备运行时可见字节数另计。[M890 产品单页](https://thead-marketing-public.oss-cn-hangzhou.aliyuncs.com/1784383481261/be3e07e25506b4eeec10d0d865275ad1.pdf) |
| 核心频率 | `core_frequency_mhz=1300` | M890P 微基准有锁频 1300 MHz 的记录，因此该值可对应一个可复现工况。比较微秒数时需记录实测运行频率。[M890P 微基准，BW 锁频实验](https://gitcode.com/xxy20183691/BM) |
| BF16 / FP8 矩阵吞吐 | 415.3 / 830.7 TFLOP/s，全卡理论峰值 | 以 FMA 计 2 FLOP，BF16 为 `39 × 1.3 GHz × 2 × 16 × 16 × 16`，FP8 把指令 K 改为 32。M890P 矩阵微基准报告 BF16 369.552、FP8 E4M3 734.833 万亿次/s，分别约为模型上限的 89.0%、88.5%，实测比例 1.99。该证据支持聚合吞吐量级和精度比例。单条 MMA 的依赖延迟需要独立测量。[M890P 微基准，tensorcore_peak](https://gitcode.com/xxy20183691/BM) |

## 2. 哪些参数对不上，或只有部分证据

本节原配置值作为首次核对记录保留。2026-11-26 起采用的缓存带宽见[第 6 节](#bw-20261126)。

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

## 5. 首次内网单卡冒烟测试（2026-11-25）

本节依据用户提供的内网测试汇总。原始 CSV、频率采样及 ACU 报告尚待归档复核。设备属性用于校对容量和标称时钟，occupancy API 给出特定 kernel 的理论驻留上限，设备 event 给出该负载的耗时。[测试方法与输出字段](https://github.com/wang-chonghao/PPU-benchmark/blob/7698c76/README.md)

### 5.1 寄存器容量和 block 驻留

当前 `register_bytes_per_cu=131072` 表示 **128 KiB/CU**。内网 runtime 返回 131072 个寄存器单位。按每单位 4 B 换算得 **524288 B，即 512 KiB/CU**。下面用同一个 **72 寄存器/线程、0 B 动态共享内存**的 kernel 检查这一解释。模型列按实际寄存器用量计算，保留 64 warp/CU 与 8 block/CU 两个独立上限，假设其他资源充足。[GTSim 驻留资源扣减](../../src/sm.cpp)

| 线程/block | 每 block 寄存器用量 | 当前 128 KiB、上限 8 | 仅改为 512 KiB、上限仍为 8 | 内网 occupancy API（block/CU） |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 72 KiB | 1 | 7 | 7 |
| 64 | 18 KiB | 7 | 8 | 28 |

256 线程一行支持把寄存器预算改为 **512 KiB/CU**。64 线程一行可以单独辨认 block 上限：寄存器可容纳 `floor(512/18) = 28` 个 block，64 个 warp 槽可容纳 32 个，固定上限 8 会提前截断。设备报告的 2048 线程/CU 与 `warp_slots_per_cu=64` 相符。在 32 KiB 共享内存/block 的测试点，256 KiB/CU 的共享内存本身也只允许 8 个 block。

**处理建议。** 优先复核并修正寄存器单位。对这张卡，`max_blocks_per_cu` 的硬上限已知至少为 **28**；确切值优先查低寄存器、64 线程、0 B 动态共享内存的 occupancy 行及 ACU 的 Block Limit CU。实际运行中能同时驻留多少个 block，还取决于 grid 大小和资源分配。

### 5.2 显存与矩阵计算

| 配置项 | 内网结果 | 对配置的判断 |
| --- | --- | --- |
| `dram_size_bytes=144000000000` | 设备返回 **154618822656 B = 144 GiB**。 | 该 SKU 可按运行时字节数修正。第 1 节的 144 GB 为产品标称容量。 |
| `memory_frequency_mhz=1000` | 设备属性 `memory_clock_khz=1600000`，即 **1600 MHz**。 | 可按 1600 MHz 登记设备属性，测量时工作频率另查监控。固定 3200 GB/s 与 1300 MHz 核心频率时，显存每 tick 预算由 3200 B 变为 2000 B，两种配置折算后均约为 **2462 B/核心周期**。[带宽换算](../../include/simulator.h) · [DRAM 服务公式](../../include/memory.h) |
| `dram_bandwidth_gbps=3200` | 32 MiB/数组时，读 **1012**、写 **1947**、copy **1218 GB/s**，均为逻辑带宽，copy 合计读写字节。 | 该点不足以确定命中层级或 HBM 持续带宽，暂保留配置。下一轮取 512 MiB/数组点，用 ACU 的 DRAM 读写字节和耗时核对实际流量，再比较同负载的模拟服务率。 |
| TC02 BF16/FP8 聚合吞吐、发射间隔 `II=1` | 4 条独立链、312 个 block、512 步，BF16 **354**、FP8 **709 TFLOP/s**，分别达到配置理论峰值 415.3、830.7 的约 **85%**，实测比为 **2.00**。 | 精度比例相符；约 15% 的差距是实测吞吐到配置峰值的距离。基准发出 `m16n8` 兼容指令，模型按 `m16n16` TC02 计量。判定 II 需同时核对 PASM 展开、动态指令数、运行频率与独立链的饱和吞吐。 |
| `tc02_mma_result_latency_cycles=16` | 冒烟已采集 1 warp、1 条依赖链的多个循环长度，汇总未给出这些行的耗时。 | 从 `mma.csv` 分精度筛出 `blocks=1, threads=32, chains=1`。令 `tN` 为 N 步的每次 launch 时间中位数（µs），用 `(t512 − t128) × 核心频率(MHz) / 384` 估算周期/依赖步，再用 32→128 步的斜率交叉检查。确认机器指令映射后再与 16 周期比较。 |
| `gemm_register_bytes_per_block=16384` | 本轮没有手写 GEMM 对应实现的后端分配报告。 | 16 KiB 是该 builder 的累加器预算。paired GEMM 的编译器报告可校验其对应 TIR；要据此修改手写 builder，还须对齐线程分工和寄存器片段分配。 |

**复核所需数据。** 优先归档本轮的 `device.csv`、`occupancy.csv` 和 `mma.csv`，分别核对容量单位、驻留阶跃与单链斜率；用 `clocks.log` 核查核心频率。HBM 的判断另需较大工作集的 `stream.csv` 与匹配的 ACU 流量报告。第 2 节的 LLC 读端口差异仍待专门的高命中读实验验证。

<a id="bw-20261126"></a>

## 6. 带宽参数更新（2026-11-26）

以下采用十进制 GB/s 和 TB/s。缓存按 1.3 GHz 核心频率换算。BM 的单向参考上限取同次 ACU 报告的字节速率除以该方向的峰值利用率；使用事务百分比时，结果适用于所测连续访问的事务大小。

| 接口及范围 | 采用值与证据 | 模型与待验证项 |
| --- | --- | --- |
| HBM 控制器，全卡 | 单向读与写的参考上限约 3.2–3.3 TB/s，配置沿用 3200 GB/s。 | DRAM 模型共用 3200 GB/s 总预算。单向计数器不足以确定读写混合效率。 |
| LLC fabric，所有活跃 CE 合计 | 读 2.116 TB/s ÷ 79.484% ≈ 2.662 TB/s。16 blocks 的写测试约 1.099 TB/s ÷ 41.284% ≈ 2.66 TB/s。 | 总预算和写上限均取 2048 B/周期。读写同时饱和时的仲裁仍待实测。 |
| CE L2 面向 L1，向量访存，每 CE | 14 GiB 的独立读、写报告对应约 1024、256 B/周期，即单向 1.3312、0.3328 TB/s。由 ACU 的全卡带宽、10 个 CE 和 1.3 GHz 折算。 | 同 CE 的 CU 共用本地 L2，模型先扣写，再由读消费剩余总预算。总预算 1024 B/周期，写上限 256 B/周期。 |
| L2/缓存层级与每 CU TSM 之间的有效搬运 | AIU 的 global→TSM 输入端和 TSM 写入端可分别计数；本轮没有确定该路径的峰值，也没有得到反向搬出的峰值。 | 保留既有 AIU、TSM 的独立建模假设。需分别测搬入、搬出和 CU 内 TSM 访问，核对指令、字节及并发时的争用。 |

BM 固定提交为 `9221f6624d7c3525bb8cd31fd1c7f50967accf01`。读写混合验证应固定核心与显存频率，分别使用 HBM 流量占主导和 LLC 命中占主导的工作集，扫描读写比例。[LLC 读报告](https://gitcode.com/xxy20183691/BM/tree/main/BW/test_peak/results/llc_card4_optimized_20260930) · [HBM 读报告](https://gitcode.com/xxy20183691/BM/tree/main/BW/test_peak/results/dram_card4_final_20260929) · [14 GiB 逐 grid 读写原始报告](https://gitcode.com/xxy20183691/BM/tree/main/BW/test_dram_climb/acu_dram_core_ramp_full_2)

### 6.1 区分 L2 面向 L1 和面向 fabric 的读接口

BM 的同一次 16 GiB 读中，每实例 `l2__transactions_load_pipe_l1.avg` 与 `l2__transactions_load_pipe_fabric.avg` 都约为 5.369 亿笔，对应的 `pct_of_peak_sustained_elapsed` 分别为 15.875% 与 63.499%。按该次连续访问约 64 B/笔折算，两个接口的读参考速率分别约为 1024 和 256 B/周期/CE。后者与 L1 侧**写**上限数值相同，对应不同接口和方向。ACU 的设备字段分别报告 10 个活跃 CE 和 39 个 CU；这些合计数不含 CU 到 CE 的实际映射。[同次采集的原始 CSV](https://gitcode.com/xxy20183691/BM/blob/main/BW/test_peak/results/dram_card4_final_20260929/dram_read_card4_full_raw.csv)

GTSim 将 `local_cache_fabric_read_bytes_per_cycle=256` 用于 LLC → CE L2 的读返回。每个 CE 单独调度返回的缓存行，同一缓存行上合并的 miss 只占一次传输预算。L2 命中直接使用面向 L1 的预算。默认 profile 仍按 128 B 缓存行建模，本次没有用上述 64 B 的计数器粒度替换模拟缓存行大小。fabric 写传输和读写争用仍待校准。[缓存实现](../../include/memory.h)

内网 32/512 MiB 摘要给出的 DRAM 同向字节速率与利用率反推 3.266–3.300 TB/s。512 MiB copy 的读写利用率之和约 40.32%，与总 sector 利用率 40.28% 接近，支持现有的读写合计口径。饱和时的混合效率仍需用不同读写比例验证。摘要中的 L2 读 23.40% 和 20.95% 尚缺完整指标名，待原始 CSV 核实后再登记接口归属。LLC 的 8,388,828 笔按 64 B 折合 512 MiB 加 14,080 B。

<a id="mem-20261126"></a>

## 7. M890P 容量、AIU 路径及 TSM 事务率（2026-11-26）

### 7.1 可落实的设备参数

| 配置项 | 旧值 → 当前 M890P profile | 依据与验收 |
| --- | --- | --- |
| `max_blocks_per_cu` | **8 → 64** | BM 卡 4 和卡 5 均报告 `device__attribute_max_blocks_per_cu=64`、64 warp/CU、39 CU。64 是该 SKU 的设备声明上限。第 5.1 节的 **28** 是 72 寄存器/线程、64 线程/block 时 occupancy API 给出的驻留数。模拟还须同时满足寄存器、线程、warp、TSM 限制。 |
| `register_bytes_per_cu` | **131072 → 524288 B（512 KiB）** | BM 报告每 CU 131072 个寄存器，结合第 5.1 节内网阶跃按 4 B/个换算。用同一 72 寄存器 kernel 回归，256、64 线程/block 的准入数应分别为 7、28。 |
| `dram_size_bytes` | **144000000000 → 154618822656 B（144 GiB）** | 按第 5.2 节目标卡返回的容量。模拟器 memory tick 改用设备标称 1600 MHz，3200 GB/s 仍折合约 2462 B/核心周期，DRAM 延迟仍以核心周期计。 |
| `shared_bytes_per_cu` | **保留 262144 B（256 KiB）** | ACU 的每 CU、每 block 以及每 block opt-in 三项共享存储上限均为 262144 B。按每个驻留 block 的实际 TSM 申请扣减，例如 160 KiB/block 时仅 TSM 就限制为 1 block/CU。 |

复核 block 数时同时保存启动属性和限制资源，避免把某个 kernel 的准入数写成设备常量。[当前配置](../../configs/ppu15/device.cfg) · [卡 4 原始属性](https://gitcode.com/xxy20183691/BM/blob/main/BW/test_peak/results/dram_card4_final_20260929/dram_read_card4_full_raw.csv) · [卡 5 原始属性及事务计数](https://gitcode.com/xxy20183691/BM/blob/main/MMA_BW/results/mma_fp16_m64_n64_k16384_b128_card5_20260930_094417/csv/PPU_mma_fp16_m64_n64_k16384_b128_card5_20260930_094417_raw.csv)

### 7.2 KVD、CE L2 和 LLC 容量

| 层级 | 原始观测 | 对 GTSim 的处理 |
| --- | --- | --- |
| KVD（向量 L1） | BM 启动 4 个 block，每个申请 160 KiB TSM，按 64 B 步长循环读取私有地址 100 轮。每 block 扫 64 KiB 时 KVD 命中 **99.00%**；扫 128 KiB 时降至 **0.70%**，L2 命中升至 **98.94%**。 | 可用两个命中率校验向量全局读的缓存路径。每 CU 一份 KVD 仍是共享范围假设。两点只约束这种访问模式下的拐点，尚不能据此指定物理容量或用 `256 KiB − TSM申请量` 计算 KVD。[64 KiB](https://gitcode.com/xxy20183691/BM/blob/main/BW/test_l2/V2_capacity_private_ws64KB/summary.csv) · [128 KiB](https://gitcode.com/xxy20183691/BM/blob/main/BW/test_l2/V2_capacity_private_ws128KB/summary.csv) |
| 每 CE 的 L2 | 第 2 节引用的 BM 文档把 4 × 256 KiB 点解释为 L2 命中约 99%。同一点旧版和 V2 原始 CSV 的 **L2** 命中分别约 **0.099%、0.014%**，接近 99% 的列是 **LLC**。 | 撤回用此点支持 1 MiB/CE 的判断。现有 1.5 MiB/CE 也保留为假设；用放置可确认的同 CE 工作集扫描复核。[旧版原始行](https://gitcode.com/xxy20183691/BM/blob/main/BW/test_l2/capacity_private_ws256KB/summary.csv) · [V2 原始行](https://gitcode.com/xxy20183691/BM/blob/main/BW/test_l2/V2_capacity_private_ws256KB/summary.csv) |
| LLC | 设备属性为 **32 MiB**。卡 4 的 32 MiB 工作集命中约 99.98%，33 MiB 已出现明显 DRAM 流量。卡 7 的另一访问模式在 63.38 MiB 时 LLC 命中仍为 84.73%，95.06 MiB 时降至 0.38%。 | 保留 32 MiB 属性基线；按地址分布、访问模式验证有效容量。物理分片数量仍待核。[卡 4 扫描](https://gitcode.com/xxy20183691/BM/tree/main/BW/test_peak/results/llc_card4_optimized_20260930) · [卡 7 扫描](https://gitcode.com/xxy20183691/BM/blob/main/BW/test_dram_climb/results/ai_bench_cache_card7_20260930/REPORT.md) |

### 7.3 AIU 源请求与 TSM 端口

**内网 paired GEMM。** 下表依据内网 ACU 摘要，原始报告待归档。BF16 的 M/N/K 为 128/64/96；两个 block 沿 M 切分。A 的 24 KiB 由两块分读，B 的 12 KiB 由两块各读一次。因此两块合计请求 **48 KiB**，不同输入地址合计 **36 KiB**。[paired 源码](https://github.com/wang-chonghao/PPU-benchmark/blob/e38d3fc/paired.py#L37-L51)

| 计数 | AIU 开 | AIU 关 |
| --- | ---: | ---: |
| KVD 域普通 load / AIU `ldgsts` | 0 / 768 笔 | 768 / 0 笔 |
| L2 `pipe_l1` load | 768 笔 | 768 笔 |
| LLC fabric load | 622 笔 | 624 笔 |
| DRAM 读 | 36,864 B | 36,864 B |

本例支持现有 AIU 源请求进入 CE L2、按未命中访问下层的处理。跨 block 复用一份 B 即可解释 12 KiB 的流量差，聚合计数仍无法定位复用发生在哪一级。AIU 省去输入经线程寄存器再显式写 TSM 的中转；KVD 域的 `ldgsts` 计数本身不能确定是否分配普通 KVD 缓存行。第 6.1 节的 256 B/周期约束每 CE 的 fabric 读流量。每 CU 的 AIU 请求速率 `copy_bytes_per_cycle=64`、整 tile 到齐后再写 TSM 的时序均待独立实测。[请求入队](../../src/scheduler.cpp) · [缓存与目的端完成逻辑](../../src/gpu.cpp)

**BM 大 GEMM。** FP16，M/N/K 为 64/64/16384，batch 取 128、256、512、4096。以同一报告的 `transactions.sum ÷ (pct_of_peak_sustained_elapsed / 100) ÷ cu__cycles_elapsed.avg ÷ 39` 还原 ACU 持续峰值的参考事务率。batch 128 的平均经过周期为 361,836。[四组原始报告目录](https://gitcode.com/xxy20183691/BM/tree/main/MMA_BW/results)

| TSM 计数器（省略 `tsm__` 前缀） | batch 128 事务数 | 峰值占比 | 四组反推，笔/CU/周期 |
| --- | ---: | ---: | ---: |
| `transactions_pipe_aiu_mem_shared_op_ldgsts` | 12,582,912 | 22.017894% | 约 4.00–4.05 |
| `transactions_pipe_lsu_mem_shared_op_ld` | 16,826,368 | 14.904727% | 约 8.00 |
| `transactions_pipe_lsu_mem_shared_op_st` | 32,768 | 0.057338% | 约 4.00–4.05 |

这些值可用于核对 AIU 写、LSU 读、LSU 写的逐类计数。换算 B/周期前须核实各方向的每笔字节数，并测并发争用，尤其要复核利用率很低的 LSU 写。当前 `shared_bytes_per_cycle=128` 与 `shared_latency_cycles=8` 是建模假设。计数器也给出 bank conflict 次数，但总次数不足以确定每次冲突的额外周期。

### 7.4 下一轮修改与验收

- [x] 按 7.1 更新 M890P profile。单 CU 准入回归中，72 寄存器/线程用例在 256、64 线程/block 且无 TSM 申请时分别并驻 7、28 个 block。64 线程用例申请 32、160 KiB TSM 时分别并驻 8、1 个 block。
- [ ] 在同一张空闲卡上完成 **TSM 申请量 × 缓存偏好 × KVD 工作集** 扫描。官方 Triton PPU 后端在动态申请和设备 opt-in 上限均超过 48 KiB 时调用 `HG_FUNC_CACHE_PREFER_SHARED`；已检查的 TileLang PPU 启动路径设置动态 shared 上限。两个接口都未给出 KVD 与 TSM 的物理划分表。[Triton PPU 启动代码](https://github.com/t-head/triton-for-sail/blob/main/third_party/ppu/backend/driver.c#L150-L166) · [TileLang PPU 启动代码](https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/src/ppu/codegen/rt_mod_ppu.cc#L195-L215)
- [ ] 按同一实现对齐 AIU 开/关的输入请求量、唯一字节数、下行流量及 TSM 分类事务。独立测冷热 AIU 搬入、TSM 读写及 bank 冲突，确认端口的字节口径和消费者可读延迟后，再修改通用搬运与共享存储模型。向量 shared 访问也应走同一 TSM 资源。

**板上命令。** `PPU-benchmark` 提交 `e38d3fc` 已包含对照测试，主机测试已通过，板上结果待回收。在已有 SAIL SDK 和 ACU 的容器中，先跑 8 个点，再跑默认 80 点并打包。[测试说明与源码](https://github.com/wang-chonghao/PPU-benchmark/tree/e38d3fc)

```bash
python3 run.py board results-kvd-smoke --suite kvd-capacity --acu-cache all --tsm-kib 0 160 --kvd-kib 64 128
python3 run.py board results-kvd-full --suite kvd-capacity --acu-cache all
python3 run.py pack results-kvd-full results-kvd-full.zip
```

同一二进制固定 1 block、128 线程和函数动态共享内存上限。先固定 TSM 和工作集，读取 `kvd-capacity.csv` 的 `hit_delta_from_default_pp` 判断显式偏好的影响；再固定偏好，比对不同 TSM 申请量下的命中率拐点和 `l2_load_transactions_from_l1`。拐点可重复移动且下行流量对应变化，才有依据在 GTSim 引入容量联动。曲线重合只表明此 SDK、函数上限及访问模式下未观察到变化。

### 7.5 模拟回归

远端 Release 构建的 CTest 24/24 通过，包括 H100 参考周期、DeepSeek V4.1 的 TIR 回放，以及 CE fabric 读回限速。两组 CE 共享一个 LLC，各自以配置的速率接收缓存行。测试覆盖同一行的合并请求、L2 热命中及小于一行的每周期带宽。Issue 4 的 sparse attention 在默认 profile 中每 block 扣减 204,800 B 寄存器，TSM 将并驻限制为 1。封顶逻辑另用固定 128 KiB 和更小的测试配置验证。

## 8. d35106b 复核与待修项

本地 Release 完整回归 24/24 通过。已确认 512 KiB 寄存器/CU、64 block/CU、144 GiB HBM 和 256 KiB TSM/CU 生效；256 B/周期的独立限速位于 LLC 向每个 CE 返回读数据的路径。同一行合并请求只消耗一次返回带宽，L2 热命中也通过回归。[驻留回归](../../tests/issue4_performance.py) · [CE 读回回归](../../tests/portability.cpp)

- [ ] **P1，AIU 背压解除时超额投递。** 在 64 B/周期、128 B/事务、2,048 B 命令的微测试中，目标队列连续占满 32 周期后，首个可用周期接收了全部 2,048 B。引擎被拒收时仍逐周期累计额度，会使预取提前发完。公共搬运引擎应保留凑齐一笔事务所需的进度，并限制阻塞期间可积累的额度。验收应同时覆盖无背压、传输中途阻塞和持续拒收，逐笔核对字节、接收周期与消费者就绪事件。[发射循环](../../include/tma.h) · [Issue 2 的复现条件](002-ppu15-performance-model.md)
- [ ] **P1，paired GEMM 输出写入的事务与时间尚未对齐。** 7.3 节同形状 BF16 用例用默认 profile 重放，AIU 开/关分别为 3,993/7,412 周期，均产生 53,248 B DRAM 读；内网摘要两者均为 36,864 B。差额 16,384 B 恰为输出 C 的大小。将两级冷写临时改为 forward，AIU 开启时读量降到 36,864 B，但下行写量为 131,072 B，耗时升至 8,813 周期。当前实现按冷写分配读取整行；上述对照定位了模拟读量差额，尚缺真机同次写事务以判定硬件策略。验收需逐层、分读写核对逻辑 payload、访问扇区、冷写读填充和脏行写回，区分 kernel 完成与最终回写的计数窗口，再比较开关两种模式的时间。不要仅凭读量吻合切换默认写策略。[冷写与事务粒度](../../include/memory.h) · [普通 store 入队](../../src/subpartition.cpp)

### 8.1 TileLang PPU 官方示例重放

在 `tilelang-for-sail@cd65f13d` 已构建的 PPU 环境中，从示例函数执行 `get_tir` 和 `lower_to_host_device_ir`，目标为 `ppu_15`。五组输入均成功导出 device TIR。将各自的 device JSON 交给 `d35106b` 的 `gtsim_tilelang.py` 和 Release `gtsim_ir`，使用默认 PPU profile 和 `--register-policy auto`。本节周期是模拟的整个 kernel 完成周期。[官方 GEMM](https://github.com/t-head/tilelang-for-sail/blob/cd65f13d/examples/ppu/gemm/ppu_example_gemm.py) · [官方 Flash Attention](https://github.com/t-head/tilelang-for-sail/blob/cd65f13d/examples/ppu/flash_attention/ppu_example_mha_fwd_bhsd.py)

| 官方用例 | 编译参数 | 导入与流水结果 |
| --- | --- | --- |
| GEMM，BF16，AIU 开 / 关 | 按板测选择 M/N/K = 128/64/96，tile = 64/64/32，2 stages，128 线程，2 个 block | 810 / 954 个节点，3,993 / 7,412 周期。两种模式各自与对应仓内 paired fixture 的 DAG 和逐节点时间线逐字节相同 |
| GEMM，默认 FP16 | 官方示例的 1024³，tile = 128/128/32，3 stages，128 线程 | 在首个 AIU load 的 FP16 目的指针处退出，诊断为 `expected bfloat16 intrinsic pointer` |
| Flash Attention，非因果 / 因果 | B/H = 1/1，Q/KV 长度 = 128/256，head dim = 64，FP16；采用示例调优配置 128×128，2 stages，256 线程 | 两种均在 Q 的首个 AIU load 退出，诊断为 `expected AIU loads with explicit commit/wait`。均未生成流水 |

- [ ] **P1，官方 FP16 搬运到矩阵计算的整条链路缺失。** Adaptor 给 AIU 及 swizzled fragment load 的指针解码默认传入 BF16，并对源类型另做 BF16 校验。官方 GEMM 的 TIR 明确给出 float16 指针和 FP16×FP16→FP32 的 `m16n16k16`。矩阵指令表也只登记 BF16 和 FP8 两项。应由 TIR 类型、访问宽度和目标指令表共同驱动 AIU、fragment、MMA 及结果转换。验收应覆盖本例的 FP16 路径，并保持已有 BF16/FP8 用例的地址、FLOP、输出类型与依赖正确。[Adaptor 类型表](../../scripts/gtsim_tilelang.py#L37) · [AIU 与 fragment 解码](../../scripts/gtsim_tilelang.py#L809) · [PPU 指令注册](../../src/device_profile.cpp#L147)
- [ ] **P1，异步组解析依赖单个 load 注解，拒绝合法的官方 attention。** Q 的首个 load 没有 `no_implicit_async_commit_wait=1`，紧跟 `ptx_commit_group()`。同一 TIR 的 K/V load 带该注解，也有显式 commit。计算前可以看到 `ptx_wait_group(0)`、`ptx_wait_group(3)` 和 shared barrier。应按 lowering 后的组提交、等待深度和 CTA 同步构建依赖，对未闭合或无法解释的组给出诊断。验收覆盖前导单次 copy、循环内多组预取和多种 wait 深度，核对 QK、softmax、PV 各自读取的 tile 在发布时已经就绪。修复同步后还需通过同一 FP16 端到端用例。[Adaptor 注解校验](../../scripts/gtsim_tilelang.py#L1118) · [上游 AIU lowering](https://github.com/t-head/tilelang-for-sail/blob/cd65f13d/src/ppu/op/copy.cc#L1421)

**一段可核对的 BF16 流水。** AIU 开启时，block 0 在第 30 周期发出首个搬运。首条 MMA（节点 78）的两条 fragment 数据前驱 62、70 分别于第 707、739 周期完成；同 warp 节点 74 于第 741 周期释放发射槽，MMA 在第 742 周期发射。此时 A 的下一段 K 搬运（节点 46，列偏移 32）仍在途，至第 749 周期完成。这一处计算与预取的重叠符合双缓冲依赖。AIU 开/关两份 DAG 共 5,640 条已声明边，逐条核对 A/I/R/D 对应事件与子节点发射周期，未发现提前发射。此检查不能检出构图阶段遗漏的边。

### 8.2 与同实现板测的流量和周期对照

为排除同名算子实现不同的影响，另从板测套件 `PPU-benchmark@e38d3fc` 的 `paired.workload("gemm_aiu_on"/"gemm_aiu_off")` 直接取 PrimFunc，以与板测相同的 pass 配置独立降低、导入、重放。两种模式各自与 8.1 节官方 BF16 示例的整份 `kernel.dag` 和 `timeline.tsv` 逐字节相同。由此确认两份源码在当前编译器下产生相同的模拟工作负载。板上实际运行的二进制、device TIR 哈希与 ACU 原始报告仍待归档。[板测源码及编译入口](https://github.com/wang-chonghao/PPU-benchmark/blob/e38d3fc/paired.py#L37-L83)

| BF16 paired 的计量对象 | GTSim 默认配置 | 内网 ACU 摘要 | 能得出的结论 |
| --- | ---: | ---: | --- |
| 两个 block 的 A+B 输入请求字节 | 49,152 B；唯一地址 36,864 B | 两种模式 L2 `pipe_l1` 均为 768 × 64 B = 49,152 B | **逻辑输入请求量吻合**，B 被两个 block 各读一次 |
| AIU 开启，源端事务 | 48 条 warp 级 AIU 节点共 576 笔，按 128 B 计 73,728 B | KVD 域 AIU 768 笔，按 64 B 计 49,152 B | 默认模型在这一段按更大的粒度占用带宽，折算字节多 50% |
| LLC fabric 侧读，开 / 关 | 两者均有 53,248 B 从 CE 下送给 LLC 的读请求，含输出的冷写读填充 | 622 / 624 × 64 B，即 39,808 / 39,936 B | 模型应按输入读和写分配读分别报告，便于核对计数器口径 |
| DRAM 读，开 / 关 | 53,248 / 53,248 B | 36,864 / 36,864 B | 两种均多 16,384 B，即 **44.4%** |
| kernel 周期，开 / 关 | 3,993 / 7,412 | 此前摘要提及开为 3,264 周期；关缺同口径数 | 若 3,264 为同一次运行、同一时钟域的完整 kernel 周期，则开模式高估 **22.3%**。需原始报告确认计时窗口，真机开关加速比待核 |

- [ ] **P1，源端事务与缓存行使用同一粒度，影响 AIU 的带宽占用。** 固定官方 BF16 的两份 DAG，只改隔离 profile 的 `cache_line_bytes` 为 64：AIU 开变成 768 笔、49,152 B，与 ACU 输入事务吻合；开/关周期变为 3,839/8,174，DRAM 仍各读 53,248 B。另保持 128 B、只把两级冷写改为 forward：开/关变为 8,813/12,232 周期，DRAM 各读 36,864 B，同时各写 131,072 B。**输入端事务、缓存行填充、输出写传输要分别建模与验收。** 建议用同一组对齐/跨扇区/部分写输入，检查每一级的请求次数、实际服务字节、合并数与完成周期。[事务字节与排队](../../include/memory.h#L684) · [搬运引擎扣减字节额度](../../include/tma.h#L84)

### 8.3 DeepSeek V4.1 参考算子交叉检查

以下使用仓内由同版本 TileLang 降低的 DeepSeek 参考 TIR，全部通过当前 CLI 重放。稀疏 attention 固定输入索引，128 项中有 109 个有效项、57 个不同的有效 KV 行，其余为 -1；运行时形状版 Sinkhorn 传入 `n=1`。[参考输入来源](../../tests/data/tilelang/deepseek_v41/README.md) · [地址、计算量与同步回归](../../tests/deepseek_v41.py)

| 算子 | shape | 节点数 | 模拟周期 |
| --- | --- | ---: | ---: |
| FP8 激活量化 / FP4 量化反量化 | 32×128，分组 32 | 884 / 1,012 | 1,533 / 1,578 |
| FP8 GEMM / FP4 权重 GEMM | M/N/K = 32/128/128 | 1,560 / 2,310 | 5,600 / 8,260 |
| 稀疏 attention | 1 个 query，64 头，head dim 512，1,024 行 KV，top-k 128 | 26,938 | 140,780 |
| mHC Sinkhorn，静态 / 运行时形状 | 1 token，4 streams，20 次迭代 | 各 692 | 各 4,134 |

七份时间线合计 34,088 个节点、116,291 条已声明依赖边，均满足前驱指定事件先于后继发射。两个量化 GEMM 各有 64 条 FP8 MMA；稀疏 attention 有 2,048 条 BF16 MMA。它们覆盖了矩阵、向量、归约、shuffle、搬运与同步的组合。现有板测摘要未提供这七份输入对应二进制的端到端时间或逐指令时间线，因此这些周期用于回归，不能据此给出真机延迟误差。稀疏 attention 使用不同的 TIR，与 8.1 节导入失败的官方 dense Flash Attention 分开验收。
