# PPU 1.5 参数校验清单

适用范围为 PPU 1.5 的单卡 BF16 GEMM 和 TileLang 导入算子。设备峰值和容量使用 2026-11-24 用户提供的规格，周期级时序仍标记为 **UNCALIBRATED**。报告实机预测误差需要该 SKU 的微基准和独立验证形状。默认值见 [PPU 配置](../configs/ppu15/device.cfg)，手写 GEMM 的分块、复用和依赖见 [GEMM 构图器](../workloads/gemm/gemm_ppu15.cpp)。

**如何逐项更新**　每一行有固定编号。标为「源码」的部分可由列出的软件实现复核，「条件推断」需同时保留其前提，「假设」是可替换的模型输入，「待建模」表示目前由其他参数合并表示或省略。取得证据后在文末登记编号、设备 SKU、SDK/编译器版本、测量条件、原始报告位置、实测范围和采用值。一个字段的测量结果只更新对应字段。多个字段并列时按配置键分别登记。

## 1. 设备拓扑、调度与驻留

| 编号 | 配置键或结构 | 当前取值与依据 | 如何校验 |
| --- | --- | --- | --- |
| TOP-01 | `cu_count` | 39 个活跃 CU。按用户规格的 4,096 FP16 MAC/CU/周期和 1.3 GHz 反算，全卡 415 TFLOP/s 对应约 39 CU。项目架构图画出 10 CE × 4 CU | 保存目标卡设备属性、可见 CU 数及分区配置 |
| TOP-02 | `cus_per_local_cache` | 按图每 CE 4 CU 共享 L2。模型连续编号分组，39 CU 得到 9 组 4 CU 和 1 组 3 CU，实际屏蔽位置未知 | 对照 SKU 拓扑，在可定位 CU 时比较同 CE 与跨 CE 的缓存复用 |
| TOP-03 | `schedulers_per_cu`、`scheduling_policy` | 1 个聚合调度器/CU，每周期最多发射一条逻辑指令，GTO；多个调度器时按 warp 编号取模。WE 数和调度器数需要分别确认 | 固定一个 CU 上的 block 数，扫描独立 warp 数，核对 issue slot 利用率和饱和拐点 |
| TOP-04 | `matrix_instances_per_cu`、`vector_instances_per_cu`、`copy_command_instances_per_cu` | 规格给出 8 TFU/CU。模型用一个聚合矩阵实例表示 CU 的总发射能力。向量和拷贝入口也各用一个模型实例 | 同一 CU 多 warp 分别发独立 MMA 和 AIU，再同时发两类，比较实际发射、执行单元分配和吞吐 |
| TOP-05 | `startup_delay_cycles`、`block_schedule_latency_cycles` | 均取 0 周期。模型按 block 轮转放置，驻留资源足够时补入 | 比较空 kernel、单 block 和多轮短 block 的设备端周期 |
| OCC-01 | warp 宽度、`warp_slots_per_cu` | 32 线程/warp，64 个驻留 warp/CU。Asight 文档给出此口径，具体设备仍可核对 | 记录 Theoretical Active Warps Per CU 和 Block Limit Warps |
| OCC-02 | `max_blocks_per_cu` | 8 block/CU，暂用作所有形状的上限。截图只约束其对应 kernel | 选低寄存器、低 TSM 的 32/64 线程 block，读取 **Block Limit CU** |
| OCC-03 | `register_bytes_per_cu`、分配粒度 | 将用户规格的 128 KB SIMT 寄存器解释为 128 KiB/CU 可驻留容量。当前按 block 字节数扣减，WE 分区及取整粒度待建模 | 分开扫描每线程寄存器数和 block 大小，记录 Block Limit Registers 的阶跃 |
| OCC-04 | `shared_bytes_per_cu` | 用户规格为 256 KB，按 256 KiB/CU 建模，按 block 扣减 | 扫描动态共享内存字节数，记录单 block 可申请上限和 Block Limit Shared Mem |

历史截图中 16384 个 block、256 线程/block、40 个寄存器/线程、0 B 共享内存、52.51 waves。将 waves 当作按 39 CU 均匀分组且每 CU 驻留 8 个 block 时，声明用量为 `8 × 256 × 40 × 4 = 327680 B`，与本轮规格按 128 KiB/CU 解释的结果冲突。对同一 SKU 使用 Block Limit Registers 和寄存器分配报告复核。[Asight Launch Statistics 与 Occupancy](https://help.aliyun.com/zh/document_detail/3030030.html)

## 2. 矩阵指令、寄存器与 kernel 映射

| 编号 | 指令或参数 | 当前取值与依据 | 如何校验 |
| --- | --- | --- | --- |
| ISA-01 | TC02 BF16 MMA | 源码可核。选用 `m16n16k16.row.col.f32.bf16.bf16.f32`，一个 warp 计算 8192 FLOP。每 lane 的 A/B 各 4 个 32 位输入，C/D 各 8 个 FP32。C 与 D 是指令接口，物理分配可复用 | 核对目标 kernel 的反汇编与动态 MMA 数。不同形状的 TC02 指令需分别绑定 [ACTLIZE 架构 150 分支](https://github.com/t-head/actlize/blob/v1.0.0/include/cute/arch/mma_ppu0010.hpp#L113-L146) |
| ISA-02 | `tc02_mma_issue_interval_cycles` | 1 周期/条/聚合 CU 实例。若 BF16 和 FP16 同峰值，则 8,192 FLOP/周期/CU 在 39 CU、1.3 GHz 下约为 415.3 TFLOP/s | 单 CU 运行足够多的独立 BF16 累加链，增加链数直到吞吐饱和 |
| ISA-03 | `tc02_mma_result_latency_cycles` | 发射至结果可用 16 周期，假设 | 对同一 FP32 累加片段执行不同长度的依赖链，取周期斜率并扣除循环开销 |
| ISA-04 | `tc02_mma_operand_read_cycles` | 发射后 1 周期释放输入寄存器片段，假设。影响下一次片段覆盖 | 固定 MMA 数，比较交替使用两套寄存器和复用一套时的发射间距 |
| KER-01 | tile、warp 分工、K 范围 | **本 kernel 的选择**。64×64×32、TSM 双缓冲、1 个生产 warp 和 4 个消费 warp，每个消费 warp 负责 16 行。M/N 为 64 的倍数，K 为 32 的倍数 | 记录待仿真的 kernel 符号、编译参数、grid/block、静态/动态共享内存和分支路径 |
| KER-02 | TSM → 寄存器复用与布局 | 每个 warp 每段 K=16 读 1 份 A 和 4 份 B。A 横跨 4 个输出片段复用，4 个 warp 各自读 B。按有效 swizzle 计，B 进入 MMA 所需的列布局，额外重排暂计 0 | 对照 TSM 加载、转置、shuffle、寄存器移动及实际地址，按 warp 对账。一个逻辑片段读可对应多条机器指令 |
| KER-03 | `gemm_register_bytes_per_block` | 默认 16384 B/block，等于 64×64 个 FP32 累加器，仅作为本构图的驻留下界。A/B 片段、地址、生产 warp 和分配取整会提高实际用量 | 由编译器寄存器报告和 Asight 交叉确定分配量；检查 spill 后再填写此键 |
| KER-04 | 槽位、同步与输出转换 | A/B 两个槽位各自等旧 TSM 读取完成才覆盖。MMA 等寄存器片段和同一输出片段的累加结果。每个 warp 收齐 4 个最终片段后执行逻辑 cast/store；显式 barrier、地址指令及 spill 待建模 | 在反汇编定位同步、转换、写出指令，按真实发布范围和指令顺序比对 DAG |
| VEC-01 | `vector_batch_elements`、`vector_width_elements_per_cycle`、`vector_tail_cycles` | 普通算术和转换仍按一批 32 元素、32 元素/周期、尾延迟 4 周期。规格给出 FP64/FP32/FP16 峰值 3.2/12.9/25.9 TFLOP/s，FP32/FP16 分别为 128/256 MAC/CU/周期。此值用于约束后续分精度 MAC 模型 | 分开测 MAC、加法、比较和转换的依赖延迟与吞吐，确认打包宽度和发射方式 |
| SFU-01 | `sfu_batch_elements`、`sfu_width_elements_per_cycle`、`sfu_tail_cycles` | 规格给出 FP16 和 FP32 的 EXP 并行度均为 16，峰值均约 0.8 万亿次/s。模型已接入 FP32 `exp2`，每批 32 元素、16 元素/周期。尾延迟 4 周期仍为假设 | 反汇编核对 SFU 指令，再用独立与串联 `exp2f` 测吞吐和结果延迟 |
| VEC-02 | `fp32_div_width_elements_per_cycle`、`fp32_div_tail_cycles` | FP32 除法暂用 SIMD 的有效服务率 4 元素/周期和 4 周期尾延迟 | 按编译选项确认指令路径，测依赖链和独立吞吐 |
| RED-01 | `shuffle_issue_interval_cycles`、`shuffle_result_latency_cycles`、`cta_barrier_result_latency_cycles` | shuffle 发射间隔和结果延迟设为 1、5 周期。CTA 到齐后，屏障释放成本设为 1 周期。归约的 TSM 读写沿用普通访存模型 | 分别测单 warp shuffle 链、独立 shuffle 吞吐和多 warp 屏障，核对到齐等待与释放开销 |

配置中的 TC02 时序键按**单条 16×16×16 指令**计量。已有自定义 PPU profile 的聚合 `matrix_*` 时序需要按新粒度重新填写。源码确认硬件接受该指令，目标算子二进制所选指令和实机时序仍分别按 ISA-01 至 ISA-04 校验。

## 3. AIU、TSM 与 load/store 指令

| 编号 | 参数 | 当前取值与依据 | 如何校验 |
| --- | --- | --- | --- |
| AIU-01 | global → TSM、描述符、命令拆分 | PPU0015 有 16 位元素的 AIU 加载和 swizzle 形式。构图将 A、B 各 4096 B 当作一条逻辑搬运命令。硬件命令数、合法尺寸及对齐依具体接口 | 对照目标 kernel 的 AIU 汇编、描述符、张量布局与步长，统计每 tile 命令数 [PPU0015 AIU 实现](https://github.com/t-head/actlize/blob/v1.0.0/include/cute/arch/copy_ppu0015_aiu.hpp) · [Triton AIU 接口](https://github.com/t-head/triton-for-sail) |
| AIU-02 | `copy_setup_cycles`、`copy_command_interval_cycles` | 启动 16 周期，独立命令间隔 1 周期，假设 | 测小 tile 单次延迟和多条独立命令的发射斜率 |
| AIU-03 | `copy_bytes_per_cycle` | 64 B/周期的请求发出速率，假设；缓存、队列和 TSM 写入仍可限速 | 在缓存热状态下扫 tile 大小和同时在途命令数 |
| AIU-04 | `copy_destination` | `shared_write_port`。模型收到完整源 tile 后占用 CU 的 TSM 写端口，写完后消费者可见。分段直通、专用端口和完成通知语义待核 | 比较纯 AIU、AIU 与普通 TSM store 并发，以及依赖消费者首次可读的周期 |
| TSM-01 | `shared_latency_cycles`、`shared_bytes_per_cycle`、`shared_queue_depth` | 8 周期、128 B/周期、64 个队列项。模型分别维护 CU 的读写服务时间 | 分别测串行读延迟、并发读/写吞吐和增加在途请求后的饱和点 |
| TSM-02 | `tsm_read_bytes_per_lane`、bank/swizzle | TileLang V3 按 64/128 B 布局求物理地址，默认每个目标 lane 每次取 4 B，512 B 分 4 笔。假设 32 个 4 B 单端口 bank，同 word 合并。每笔的数据服务周期取两个下限的较大值，即请求字节数除以读带宽向上取整，以及最忙 bank 的不同 word 数。手写 GEMM 和历史 DAG 仍沿用 swizzle 零罚时近似 | 用连续、同 bank 不同 word、同 word 子字访问和转置微基准，分别核对硬件分拍、bank 数与端口、广播和罚时 |
| LSU-01 | `load_store_batch_bytes`、`load_store_width_bytes`、`load_store_tail_cycles` | LD/ST 流水线默认每批 128 B、128 B/周期、尾延迟 4 周期。具体事务还受访问路径和合并规则约束 | 测不同宽度及对齐的 TSM 读、全局 store，区分指令发射和端口完成 |

## 4. CE L2、全片 LLC、显存与时钟

表内带宽均为字节，缓存时序按模拟器核心周期。当前逐级统计 request/hit/downstream，跨级计数不能直接相加当作显存流量。

| 编号 | 层级与配置键 | 当前取值与依据 | 如何校验 |
| --- | --- | --- | --- |
| L2-01 | `local_cache_bytes`、`local_cache_latency_cycles` | 将估计的容量解释为每 CE 1.5 MiB，命中 30 周期为假设 | 单 CE 扫依赖访问工作集，再跨 CE 测相同地址 |
| L2-02 | `local_cache_bytes_per_cycle`、`local_cache_write_bytes_per_cycle`、`local_cache_queue_depth` | 估计的 2.79 TB/s 按整卡、10 个 CE 均分，折合每 CE 215 B/核心周期。写端口 128 B/周期、128 队列项仍为假设 | 同 CE 多 CU 扫读写比例、并发度，记录上下行流量 |
| L2-03 | `local_cache_write_miss` | `allocate`，冷写缺失分配。模型中的下行读和写回对结果有影响 | 对比冷写、热写、先读后写，检查下层读流量 |
| LLC-01 | `device_cache_bytes`、`device_cache_latency_cycles` | 全片 32 MiB、命中 100 周期，假设。架构图两侧 LLC 合为一个共享资源，Fabric、分片哈希及逐跳延迟待建模 | 选超过 CE L2 的工作集，改变地址分布及跨 CE 的访问组合 |
| LLC-02 | `device_cache_bytes_per_cycle`、`device_cache_write_bytes_per_cycle`、`cache_queue_depth` | 估计全卡 6.4 TB/s 折合 4,923 B/核心周期。写带宽 1,024 B/周期、1,024 队列项仍为假设 | 多 CE 扫并发读写，对比饱和流量与排队延迟 |
| LLC-03 | `device_cache_write_miss` | `allocate`，假设 | 使输出跨过 LLC 容量，分别比对显存读、写事务 |
| MEM-01 | `cache_line_bytes`、`cache_transactions_per_cycle_per_scheduler` | 两级缓存共享 128 B 行；请求模型用 1 事务/周期/调度器。分扇区、端口与物理事务粒度待核 | 扫偏移、步长、小块尺寸和发起 warp 数，对比逻辑字节与各层请求字节 |
| MEM-02 | `dram_size_bytes` 或 `dram_size_gib`、`dram_bandwidth_gbps` | 将 144 GB 按十进制写入 144,000,000,000 B，峰值带宽 3,200 GB/s。规格给出的 4,096 位总线宽记录为设备属性，模型按聚合字节率服务 | 查设备可见容量，分别测超 LLC 连续读、写和混合的持续带宽 |
| MEM-03 | `dram_latency_cycles` | 下层 miss 额外延迟 300 周期，假设；与各级缓存命中时间分开 | 用超 LLC 的冷依赖链测端到端时间，以冷热差值约束 miss 开销 |
| CLK-01 | `core_frequency_mhz`、`memory_frequency_mhz` | 核心采用规格中的 1,300 MHz，显存服务 tick 仍用模型假设 1,000 MHz。3,200 GB/s 折合约 2,462 B/核心周期 | 同次运行记录核心/显存工作频率、负载和功耗状态，再换算微秒 |

## 5. 首轮校验与记录

1. **先校形状和字节。** 执行 `./build/gtsim_gemm --arch=ppu15 64 64 32`。该手写 kernel 应有 32 条 TC02 MMA、262144 FLOP。AIU 搬 8 KiB、TSM 读 20 KiB（A 为 4 KiB，B 被 4 个 warp 分别读取共 16 KiB），最终输出 8 KiB。缓存命中和总周期由配置决定。
2. **再校依赖与驻留。** 执行 `./build/gtsim_gemm --arch=ppu15 128 64 96`。两个 block 各经历三轮 K，覆盖槽位首次复用。对账 192 条 MMA、1572864 FLOP、AIU/TSM 读/输出分别为 49152/122880/16384 B。用同一实机 kernel 的反汇编和 Asight 启动报告校 ISA-01、KER-01 至 KER-04、OCC-01 至 OCC-04。
3. **最后校周期。** 先拟合 ISA-02、ISA-03 及各条搬运路径，再用未参与拟合的形状检查整算子。分别记录最后一个逻辑 store 开始、缓存接收最后一笔输出事务、全部节点完成的周期。与实机对照时标明使用哪一个观察点。固定设备频率、冷热状态、重复次数和离散范围。

| 编号 / 配置键 | SKU、SDK、kernel 版本 | 实验证据与条件 | 观测值及范围 | 采用值 / 状态 |
| --- | --- | --- | --- | --- |
| （待首份实机报告填写） | | | | |

### 规格更新后的仿真对照

使用相同的 TileLang device TIR 重放。本表报告模拟器周期，用于验证参数更新的影响。

| 算子 | DAG 节点 | 旧 profile | 峰值 profile |
| --- | ---: | ---: | ---: |
| BF16 GEMM，AIU 开启 | 810 | 4,425 | 4,308 |
| BF16 GEMM，AIU 关闭 | 954 | 8,080 | 7,904 |
| FP32 Softmax，32 线程 | 30 | 1,046 | 1,040 |
| FP32 Softmax，128 线程 | 177 | 1,260 | 1,236 |
