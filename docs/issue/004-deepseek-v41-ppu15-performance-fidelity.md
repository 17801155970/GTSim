# Issue 004 · DeepSeek V4.1 算子接入 PPU 1.5 后的性能建模与验证

**状态：已补齐仿真侧输入、计数和回归；真实后端证据待补。** 下文第 1 至 6 节记录 `442eb1e` 基线及当时发现的问题，第 7 节记录修改与复验。以下周期均为模拟值。

**检查基线。** 2026-11-24，本地 GTSim `442eb1e`，DeepSeek-V4.1-Flash-1017 参考实现 `1bae0e10`，TileLang PPU fork `cd65f13d`，目标 `ppu_15`。远端原始导出在 `liteserver-wch:/home/wch/work/ppu/deepseek-v41-VB8Ia9/`，本轮仿真产物在同级 `gtsim-v41-sZTveo/replay/`。仓内保存了小型回归输入。[输入版本与形状](../../tests/data/tilelang/deepseek_v41/README.md) · [Issue 003 算子覆盖与基线](003-tilelang-fragment-layout-and-dependencies.md#14-deepseek-v41-flash-1017-算子覆盖2026-11-24)

## 1. 从算子定义到流水图

| 阶段 | 当前实际执行的工作 | 这一层能回答的问题 |
| --- | --- | --- |
| DeepSeek 算子与输入 | 从参考实现的 `kernel.py` 取 FP8 激活量化、FP4 量化、FP8 GEMM、FP8×FP4 GEMM、稀疏 attention、mHC Sinkhorn。实验选择具体形状和精度，部分用例保留符号维度，在导入时绑定。 | 确定单次 kernel 调用的工作量、输入布局与 launch；覆盖范围为算子级。 |
| TileLang → device TIR | 远端 `probe-static.py` 用 `get_tir` 构建 PrimFunc，按 `ppu_15` 调用 `lower_to_host_device_ir`，将 device module 导出为可读的 `device.tir` 和供 adaptor 读取的 `device.json`。 | 可见 block/thread 维度、循环、各地址空间的访问、谓词、矩阵指令、转换与同步。 |
| PPU 源码与设备编译 | 同一 device module 可以生成 `kernel.ppu.cc`。常规设备编译路径再交给 SDK 的 `hgcc` 生成设备二进制；本次导出脚本止于 PPU C++。GTSim 直接读取前一步的 JSON。 | 源码能核对 launch bounds、指令模板和转换展开。最终寄存器分配、spill 和机器指令要到设备编译后才能核对。 |
| device TIR → V4 DAG | Python adaptor 展开 block、warp 和循环，对活跃 lane 求地址。需要运行时整数值的用例通过 `--inputs` 提供形状或索引。导出计算节点、传输范围、共享内存需求，以及 A/I/R/D 依赖。可选 `--register-bytes-per-block` 写入 DAG 头。 | 可以检查做了多少工作、读写哪些字节、后继应等哪个事件。实际分配的寄存器量仍需另行提供。[建图与 CLI](../../scripts/gtsim_tilelang.py#L1075) |
| DAG → 周期与 TSV | `gtsim_ir` 导入 DAG，按设备 profile 处理 CU 驻留、组件吞吐、缓存和存储服务，输出各节点的发射、发射释放、操作数读取与完成时刻。 | 可检验这个模型里的资源竞争、事件顺序和完成周期。时间线上的节点对应 adaptor 建模的操作，粒度可以是一条矩阵指令，也可以是一组元素的转换。[原生回放与时间线](../../workloads/tilelang/main.cpp#L199) · [PPU profile](../../configs/ppu15/device.cfg) |

远端基线记录为 **22/22 项 CTest 通过**。此前逐边复核了 11 份 TSV 的 **224,008 个节点、772,247 条依赖边**，其后继均在指定事件释放后发射。小型 FP4 GEMM 再次运行得到逐字节相同的 TSV。这验证了已有图的回放一致性。图中是否涵盖后端新增工作，以及各操作的周期是否匹配实机，需要下面的独立证据。[现有端到端断言](../../tests/deepseek_v41.py)

## 2. 优先处理：每个 block 的寄存器用量与 CU 驻留

**实际编译选择。** TileLang 的 PPU codegen 在 `src/ppu/codegen/codegen_ppu.cc` 中将 `min_blocks_per_sm` 默认为 1，读取 TIR 的 `kMinBlocksPerSM` 可覆盖该值。已核对 FP4 expert GEMM、FP8 hidden 量化生成 `__launch_bounds__(128, 1)`，sparse window 生成 `__launch_bounds__(256, 1)`。第一项为线程数，第二项是给编译器的最低驻留目标。grid 包含 4 个 block 本身不会将该目标改为 4；目标为 1 也推不出实际寄存器用量、无 spill 或只能驻留 1 个 block。

**当前缺口。** 缺省预算时，原生导入器对含 MMA 的 kernel 使用 `gemm_register_bytes_per_block`，其他 kernel 使用 0。于是 sparse window 和 FP4 expert 均报告 16,384 B/block，而 FP8 hidden 量化报告 0 B/block。模型已有按 block 检查资源的路径，但默认输入抹去了算子间真实的寄存器压力差异。[默认值选择](../../workloads/tilelang/main.cpp#L199) · [资源检查](../../src/placement.cpp#L119) · [分配粒度与校准假设](../ppu-1.5-calibration.md)

**可区分的实验。** 固定 `act_fp8_hidden` 的 160 个 block、35,360 个节点、所有依赖和 profile，仅将每 block 预算由 0 改为 64 KiB，完成周期由 **2,813 增至 4,370**。64 KiB 是敏感性测试输入。这里改变的只有驻留约束。

- [x] 为所有 kernel 接入同一种资源描述。采用匹配编译版本、线程数和目标架构的后端分配报告时，保留显式覆盖入口。缺少报告时记录估算方法、单位和分配粒度，将“未知”与报告中的 0 区分开。
- [x] 固定单 CU 的寄存器容量为 128 KiB，配置 4 个待执行 block，并让其他资源充足。每 block 按实际分配占 64 KiB 时最多并驻 2 个，占 32 KiB 时最多并驻 4 个。用准入与释放事件核对驻留数，并验证一个 block 结束释放资源后，等待的 block 即可补位。联合测试再加入 TSM、warp 槽位和最大 block 数限制。

## 3. 编译器 spill/reload 尚未进入执行时间线

后端可以通过调整指令、重算或溢出到 spill slot 来满足寄存器约束。当前 adaptor 读的是寄存器分配前的 TIR。如果后端插入额外读写，这些指令及其访存依赖不会随 `--register-bytes-per-block` 自动进入 DAG。把同一张图的预算从 64 KiB 降到 32 KiB，只能探索并驻数变化；直接用这张图预测一个高 spill 编译版本，可能高估收益。现有实验没有取得这批 kernel 的最终 spill 量。

- [ ] 用同一算子、形状和目标实际编译，留存寄存器报告以及可定位 spill/reload 的反汇编或 trace。分别记录静态指令位置和执行次数依据；栈帧大小不能直接换算成动态搬运字节数。
- [ ] 用确认无 spill 和有 spill 的编译产物交叉验证。一项断言检查分配量与驻留，另一项检查实际新增的读写、地址空间、依赖和流量。只有资源报告时报告驻留结果，并标明 spill 时间覆盖情况。

## 4. 稀疏 attention 的周期需要附带索引分布

这是负载代表性问题。固定 `sparse_window` 的 128 个索引位置和相同的 19 个 `-1` 掩码，只改变其余 109 个位置引用的 KV 行。每行 512 个 BF16，占 1,024 B。

| 对照 | 不同有效 KV 行 | 本地缓存下行字节 | MMA | 完成周期 |
| --- | ---: | ---: | ---: | ---: |
| 远端存档输入 | 57 | 190,208 | 2,048 | 142,197 |
| 109 个有效位置各取不同行 | 109 | 243,456 | 2,048 | 152,086 |

两次节点数和逻辑搬运量相同。多出的 52 行与额外的 53,248 B 下行流量吻合，周期增加约 7%。`sparse_compressed` 基线的 640 个索引同样只覆盖 57 个不同的有效行。两个输入适合验证重复地址和掩码；解释真实推理吞吐还需对应请求的索引样本。

- [x] 性能结果附输入样本，记录非负索引数、唯一非负行数、负值掩码和各级缓存流量。重复行与不同行的成对回归使用相同掩码。

## 5. 低精度转换的执行资源和时序仍需校准

混合 GEMM 按打包 FP4 读取权重，TIR 显式执行 `FP4 → FP32 → FP8`，矩阵单元执行 FP8 `m16n16k32`。生成的 PPU C++ 对成对的 FP4 使用 `__tl_cvt_fp4x2_to_float2`，当前模板内部经过 `half2`；转回 FP8 时又使用成对转换。adaptor 能保留逻辑转换和类型，但当前普通 `cast` 使用通用 SIMD 服务模型。模板的源码步骤也不能直接当成硬件 µop 数。[转换建图](../../scripts/gtsim_tilelang.py#L633) · [设备绑定](../../src/device_profile.cpp#L178)

小型 FP4 权重 GEMM 有 544 个普通 `cast` 节点，耗时 8,359 周期；相同 M/N/K 的 FP8 GEMM 为 5,675 周期，两者均有 64 条 FP8 MMA。差值还包含数据搬运和其他向量操作，不能全部归给转换。

- [ ] 用最终指令或微基准按源类型、目标类型和打包宽度校准转换。用串联转换测结果延迟，用独立转换测持续吞吐，并确定与其他 SIMD 运算是否争用资源。转换可保留为聚合节点，只要能复现这些可观测量；设备配置和调度规则应能供其他算子复用。

## 6. 流水图读法与大图回放边界

小型 FP4 GEMM 中，warp 0 第一条 FP8 片段读在周期 **3,285** 发射、**3,288** 释放发射约束、**3,302** 完成；下一条在 **3,289** 发射。两条 `issue → end` 横条的重叠与这个模型的流水行为一致。累计这种横条长度会把结果返回前的在途时间也算成 FU 忙碌时间。该 GEMM 的输入搬运由普通全局读和 TSM 写组成，日志的 AIU 搬运为 0 B。解释异步重叠时应同时核对拷贝节点和字节量，单独出现 commit/wait 不足以确定使用了 AIU。

完整 FP4 expert 经远端 `verify_large.py` 按 18 个 CTA 分片建图，再合并一次回放；1,507,356 个节点全部完成，46,080 条 FP8 MMA，277,353 周期。常规串行入口在此前 8 分钟窗口内未完成建图。存档包含完整 DAG 和汇总日志，缺少此次大图的逐节点 TSV。动态 mHC 目录则留有早期 `tl.assume` 失败日志，当前二进制以 `n=1` 复跑已完成 692 个节点、4,134 周期。

- [x] 时间线清楚区分发射、释放和完成。单独记录 FU 服务占用，并用独立指令和串行依赖链分别校验。
- [x] 用小网格核对常规入口与分片建图的工作量、地址、边和完成周期。大图用同一入口完成，并保存并行参数、抽样事件、输入、profile、二进制哈希和成功状态。

## 7. 修复后的输入和验证口径

基线复核确认了寄存器预算来源不明、后端 spill 证据缺失、转换共享通用速率，以及大图依赖临时脚本的问题。稀疏索引改变缓存命中的结果符合模型预期。远端环境仍未发现可用的 `hgcc` 和匹配的 PPU 设备编译报告，因此本轮保留各真实算子的未知寄存器和 spill 状态。

- **驻留。** `--backend-report` 提供已分配字节数与可选分配粒度。`--register-bytes-per-block` 可覆盖驻留预算，日志保留覆盖来源。无证据时标为 `unknown`，沿用矩阵 profile 的固定估算，其他算子放开寄存器约束。后端报告填 0 时保留 `backend` 来源。单 CU 回归逐事件核对 128 KiB 容量下 64 KiB/CTA 最多并驻 2 个，32 KiB/CTA 最多并驻 4 个，并加入 TSM、warp 和 block 上限以及释放后补位用例。
- **spill/reload。** 可将已归因的后端动态读写作为独立 DAG 传输节点导入；stack 字节进入普通缓存路径，各 CTA 具有独立地址空间。回归用合成证据验证无 spill、实际插边、显式预算覆盖和形状不匹配的拒绝。真实机器指令的 spill 地址、动态次数和映射仍需要匹配编译产物。
- **稀疏索引。** `--report` 保存输入、非负项及其去重计数、负值样本计数，以及各级 request/hit/downstream 字节。成对回归固定 `-1` 掩码与 MMA 数，验证额外 52 行带来 53,248 B 的 CE L2 下行流量。对同一请求比较架构时复用相同索引。
- **转换。** V5 DAG 保存 TIR 每 lane 的转换元素数。profile 可以用 `conversion.SRC.DST.PACK=COMPONENT ELEMENTS_PER_CYCLE TAIL_CYCLES` 设置对、宽度、共享组件、持续吞吐和尾延迟。用合成参数和独立/串行依赖链验证。实测吞吐与最终指令打包方式仍待校准，默认继续沿用 SIMD 估算。
- **时间线和大图。** TSV 分开发射、发射释放、结果完成和 `fu_service_cycles`。该占用量按组件服务计算，普通 LD/ST 记录流水线前端服务，AIU 和屏障另有事件。串行入口与 `--jobs 2` 的小网格 DAG 逐字节相同。大图使用同一个 CLI，`--timeline-blocks` 仅限制输出的 CTA。

### 复验结果

Linux Release **23/23 项 CTest 通过**。同一模拟器二进制重新完成六类 kernel 的 13 组用例，包括量化和反量化变体、动态 mHC、`topk=70/128/640` 与完整 expert GEMM。11 份有历史 TSV 的用例，所有原有字段逐行一致。默认无后端报告的模型使用与基线相同的容量和转换参数。

| 复验 | 观测 |
| --- | --- |
| FP8 hidden 量化 | 35,360 个节点。未知预算的默认场景为 2,813 周期，显式输入 64 KiB/CTA 为 4,370 周期。 |
| 稀疏 attention 索引对照 | 两组均为 26,938 个节点和 2,048 条 MMA。有效行从 57 种增至 109 种时，CE L2 下行字节从 190,208 增至 243,456，模拟周期从 142,197 增至 152,086。 |
| FP8 × FP4 expert GEMM，32/2304/5120 | 常规 CLI 用 `--jobs 6` 完成 1,507,356 个节点、46,080 条 FP8 MMA，277,353 周期。抽样时间线保留 CTA 0 和 17 的 167,484 个节点。 |

运行清单、日志和时间线在 `liteserver-wch:/home/wch/work/ppu/gtsim-issue4-RTOohU/replay/`。真实算子的寄存器和 spill 状态仍标为未知，现有转换覆写测试验证配置行为，真实低精度转换时序仍待微基准。

### 后端报告格式

`--backend-report` 接受版本 1 JSON。身份字段为 `version=1`、`arch="ppu_15"`、`kernel`（device module 的符号名）、`grid=[x,y,z]`、`threads_per_block`、解压后 device JSON 的 `tir_sha256`、输入 JSON 的 `inputs_sha256`（无输入时可省略）、`compiler` 和 `binary_sha256`。报告应从同一目标、形状和二进制归一化。寄存器字段 `register_bytes_per_block` 的单位为分配后的 **B/CTA**，可附 `register_allocation_granularity_bytes`。未知值应省略。

`spill_status` 可为 `unknown`、`none` 或 `trace`。只有 `trace` 附 `spills` 数组。每个数组项代表一次动态 warp 传输，给出 `block`、`warp`、`op`（`spill_store` 或 `spill_reload`）、`before_node`（当前 CTA 内、插入前的 DAG 节点序号）、`byte_offsets`（该 CTA 内已解析到各活动 lane 的 stack 字节地址）、`bytes_per_lane` 和可选 `depends_on`（此前 CTA 内节点序号，完成后才可执行 spill）。同一 anchor 的记录按数组顺序插入，并在 anchor 发射前完成。报告方需依据实际代码或 trace 将 spill 映射到这些 anchor，并解析线程私有地址。缺少这些信息时应使用 `unknown`。
