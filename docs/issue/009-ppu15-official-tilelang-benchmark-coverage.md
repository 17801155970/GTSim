# ISSUE 9：官方 TileLang PPU 实测对比的输入覆盖与执行语义缺口

记录日期：2026-11-30。GTSim 核对基线：`a6783f8b5c6cc7a907a98bff8b5ac5945d730c66`。

**状态：执行语义修复已实现，42 项回归通过；完整规模配对验证进行中，另有两项外部输入/IR 阻塞。末节记录修复后结果，下文首轮失败描述保留为核对依据。**

本 Issue 记录公开实机测试的具体实现、shape、计时范围，以及当前 GTSim 无法配对重放的原因。
它不表示基础 roofline/缓存/NoC 框架全部失效，也不能根据此前少数 DeepSeek 用例跑通就认定 adaptor 已具有充分的通用覆盖。
修复应面向类型、运算、复制与同步语义，不能按某个 benchmark 名称增加专用分支。

## 1. 实测来源与版本

| 项目 | 本轮使用的来源 |
| --- | --- |
| 官方仓 | [t-head/tilelang-for-sail](https://github.com/t-head/tilelang-for-sail) |
| 真实执行报告 | [PPU 890P CI run 44973887360](https://github.com/t-head/tilelang-for-sail/actions/runs/44973887360)，2026-11-22，ZW-M890P |
| 报告附件 | `ppu-perf-regression-890p-44973887360-1`，内含 `old_payload.json`、`new_payload.json`、`regression_result.md`、`publisher_metadata.json` |
| 比较基线 | **Old** 列；源码与编译器基线 `cd65f13dbffffef1d72fed6620c74886cb1ab877`，不能混用 New 的耗时 |
| 基准清单 | [ppu_perf_890p_allowlist.yaml][allowlist] |
| 实测运行器 | [ppu_run_regression.py][ci-runner]；各用例使用 `cupti` 计时后端 |
| GTSim | 当前源码重新构建 `gtsim_ir`，使用 `configs/ppu15/device.cfg`，核心频率 1300 MHz |

公开比较报告汇总为 23 个基准名称；原始 payload 存在通用目录与 `examples/ppu/` 的同名项。
配对必须使用 **source 路径 + benchmark 名称**，不能只按名称取一个耗时。本轮选择其中 8 个基准，
对应 9 个完整 device module、11 个 device kernel，未声称已经运行全部 23 个基准。

这批例子包含 mHC/MoE/Attention 等模型组件，但不能直接称作“DeepSeek V4.1 全部算子的实测”。
其实现与本仓此前的 DeepSeek V4.1 reference fixtures 并不相同；比较时应原样使用下述官方实现。

## 2. 原始算子实现、测试入口与 shape

以下源码链接固定到 Old 对应的提交。shape 取自 `regression_*.py` 的显式传参和
`run_regression_perf` 的默认值，不能拿文件里的 `main()` 参数替代。

| 基准 / payload 名称 | 算子实现与函数 | 实测入口与关键配置 | Old 实测时间 |
| --- | --- | --- | ---: |
| mHC post / `example_mhc_post` | [example_mhc_post.py][mhc-post]：`mhc_post_tilelang`，计时入口 L108 | [regression_example_mhc.py][reg-mhc]；n=4096、h=2560、hc=4；128 threads；h_blk 经 gcd 得到 512；2 stages；数据 BF16、局部运算 FP32 | 87.986735 µs |
| mHC pre / `example_mhc_pre` | [example_mhc_pre.py][mhc-pre]：`mhc_pre_gemm_sqrsum_tilelang` + `mhc_pre_big_fuse_tilelang`，计时入口 L406 | [regression_example_mhc.py][reg-mhc]；n=2048、hidden=4096、hc=4、Sinkhorn=10、n_splits=1；GEMM hc_mult3=24、K=16384、token_block=32、hidden_block=256；fuse 96 threads、hidden_block=512；各 epsilon=1e-6、hc_post_mult_value=1.0 | 518.538955 µs |
| MHA BHSD / `example_mha_fwd_bhsd` | [example_mha_fwd_bhsd.py][mha-bhsd]：`flashattn`，计时入口 L158 | [regression_example_flash_attention.py][reg-attn]；B=1、H=32、Q=KV=256、D=64、causal=false；block_M=N=128、256 threads、2 stages；FP16、FP32 累加 | 10.892615 µs |
| MHA BSHD / `example_mha_fwd_bshd` | [example_mha_fwd_bshd.py][mha-bshd]：`flashattn`，计时入口 L147 | [regression_example_flash_attention.py][reg-attn] 显式覆盖 batch=1、seq_len=256；H=32、D=128、causal=false；block_M=N=128、128 threads、1 stage；FP16、FP32 累加 | 41.617348 µs |
| PPU MHA inference / `example_mha_inference` | [ppu/flash_decoding/example_mha_inference.py][mha-infer]：`flashattn`，计时入口 L260 | [PPU regression_example_flash_decoding.py][reg-decode]；B=1、H=32、Q=128、KV=2048、D=128、causal=false；block_M=128、block_N=64；FP16；split 与 combine 两核 | 208.928755 µs |
| routed MoE / `example_fusedmoe_tilelang` | [example_fusedmoe_tilelang.py][moe]：`moe_forward_tilelang_routed`，计时入口 L495 | [regression_example_fusedmoe.py][reg-moe]；batch=1、seq=1024、hidden=1024、expert_dim=256、routed_experts=8、shared_experts=1、top-k=4；group_sum=4096、group_count=8；block_token/dhidden/dexpert 均为 128，256 threads、1 stage；FP16 | 175.633163 µs |
| split-K / `example_tilelang_gemm_splitk` | [example_tilelang_gemm_splitk.py][splitk]：`matmul`，计时入口 L51 | [regression_example_gemm_splitk.py][reg-splitk]；M=N=K=4096、split_k=4；tile=128×128×32、128 threads、0 stages；FP16 输入、FP32 累加/输出；逐元素 atomic add | 1314.488304 µs |
| split-K vector atomic / `example_tilelang_gemm_splitk_vectorize_atomicadd` | [example_tilelang_gemm_splitk_vectorize_atomicadd.py][splitk-vec]：`matmul`，计时入口 L50 | [regression_example_gemm_splitk.py][reg-splitk]；shape、dtype、tiling 同上，使用向量化 atomic add 表达 | 1310.400768 µs |

### 2.1 必须保留的计时范围

- mHC pre 的 518.539 µs 是 **GEMM+平方和、big fuse 两次 kernel 调用的计时范围**，不能只算 Sinkhorn 或一个矩阵节点。
- MoE 的 `run_shared_kernel_only` 与 `run_routed_kernel_only` 实际都调用 `moe.routed_kernel`，返回两次计时的均值。
  一次 routed 调用本身生成两个 device kernel。175.633 µs 不含 gating、排序、token 重排，也不含 shared-expert 路径；
  不能按函数名称把两次测量误解为 shared+routed 的总时间。
- PPU MHA inference 包括 split 与 combine 两核，不能拿一个子核与 208.929 µs 相比。
- split-K 包含最终对 C 的原子累加，不能将这部分省略后与原始报告配对。

## 3. 当前实际重放结果

全部选定实现已用 `ppu_15` target 导出 device TIR。mHC 的动态 `num_tokens` 通过 `--inputs` 提供；
split-K 的 `T.const("M, N, K")` 绑定为官方测试的 4096、4096、4096，没有改变 tile、线程和流水设置。

| 用例 | 首个导入阻断 / 拆分诊断 | 结论 |
| --- | --- | --- |
| mHC post | `unsupported intrinsic tl.ptx_cp_async` | 异步复制表达未接入 |
| mHC pre GEMM | `unsupported kernel parameter: expected a supported global pointer, got custom[tfloat32]` | TF32 类型未支持 |
| mHC pre fuse | `unsupported value call tirx.rsqrt (float32) at IR#527` | 数值运算覆盖缺口 |
| MHA BHSD / BSHD | `expected bfloat16 intrinsic pointer` | FP16 矩阵片段路径被 BF16 限制挡住 |
| PPU MHA inference | 原模块：`expected one device PrimFunc`；拆分第一核：BF16 指针限制；第二核：`uninitialized local operand` | 多 kernel 入口、FP16 支持及独立的初始化疑点 |
| routed MoE | 原模块：`expected one device PrimFunc`；拆分两核均报 `expected a directly bound scalar operand` | 多 kernel 入口；还需核对索引表达支持并提供实际专家分配输入，不能仅凭错误文本断言补数组就全部解决 |
| 两种 split-K | `expected bfloat16 intrinsic pointer` | FP16 首先阻断，atomic 路径尚未执行到 |

当前完整仿真耗时和误差率均为“未获得”，不能填 0，不能把 importer 的墙钟运行时间当作模拟时间。
这是本轮首个失败点，不是 exhaustive 的后续错误清单。

## 4. 本轮约定的近似策略

以下按用户 2026-11-30 的明确讨论执行，不要求先完成每个新 dtype/FU 的实卡定参才能推进。

### 4.1 dtype：保持实际存储位宽，计算参数允许显式借用

- TF32 的存储按实际 32 bit 处理，计算参数暂借 FP32 的现有分型、吞吐及延迟。
- FP16/BF16 均按实际 16 bit 存储，可借用已有对应矩阵计算参数，贯通 FP16 输入路径。
- dtype 的存储大小与计算参数来源应分开：保留源 dtype，报告 `parameter_source`/等效说明。
  不应修改原始算子源码、伪造实际 cast 节点，或因借用参数而把 FP16 的数据量按 FP32 收费。
- 这些是本阶段的配置近似，不是硬件真实等价的结论。不要自动推广成“任何同位宽类型的算力都相同”。
- 矩阵计算仍采用已约定的 `ceil(M/m) × ceil(N/n) × ceil(K/k)` 分型模型，不退回只按有效 FLOP 计费。

### 4.2 rsqrt 等 SFU 运算：暂借 exp 的参数

为 `rsqrt` 等本轮需要支持的 SFU 运算增加明确的运算描述，暂借已有 exp 的吞吐、计算粒度、尾延迟参数，
并使用同一 SFU 资源竞争。保留源操作、dtype、实际元素数和数据依赖。
不得将操作直接删除，也不得隐式假定任意未知 intrinsic 都是 exp。
精确 lowering 或实测参数以后可以通过统一硬件表替换。

### 4.3 串行多 kernel：各核冷启动、预测时间相加

当前阶段采用：

```text
算子预测时间 = kernel 0 冷启动预测时间 + kernel 1 冷启动预测时间 + ...
```

由通用运行入口按 host launch 的实际顺序处理多核模块/多次调用，分别传入正确 shape、buffer 元信息和必要索引输入。
不要求本轮保持跨 kernel 缓存驻留，不要求把多个 kernel 合并进同一个 DAG。
该规则只用于串行调用，不用于可能并行的 stream。

相较实机连续执行中的缓存复用，这会倾向于高估搬运时间、低估性能；但其他模型误差仍可能使总预测偏快，不能保证总时间一定比实测长。
报告应注明 `serial_sum_cold_kernels`，逐核列出周期与总和，不把总偏差全部归因于硬件参数。
未测量的 host/launch 开销不通过事后调整参数暗中补入。

## 5. 修复点与代码落点

### 5.1 类型覆盖要贯通 adaptor、DAG 读取端与指令模型

当前限制不仅在 Python：

- `scripts/gtsim_tilelang.py`：`ELEMENT_BITS` 没有 `custom[tfloat32]`；`MMA` 仅登记 BF16/FP8 encoding；
  `access_ptr` 默认 BF16，`tl.tix_ldmatrix_swzl` 使用该默认；`tl.ptx_ldmatrix` 只接受 BF16/FP8。
- `workloads/tilelang/main.cpp`：fragment payload 校验通过操作名称选择 BF16/FP8，缺少通用 dtype 描述。
- `src/device_profile.cpp`：片段搬运、AIU 和矩阵指令登记仍有 BF16/FP8 的专门限制；
  硬件表已有某种 dtype 的算力，不等于指令入口已经能接受该 dtype。
- `configs/ppu15/device.cfg`：按第 4 节补明确借用关系/来源，统一参数入口。

修复要求：从实际 dtype 计算字节量，统一表达片段形状、布局、矩阵分型和累加类型，复用现有 TSM↔寄存器及 Cube 模型。
不能只删除 dtype 校验，留下后端按 BF16 固定解释；不能为每个 benchmark 新写一个搬运或 MMA 分支。

### 5.2 rsqrt 等运算接入统一 cost 表

`scripts/gtsim_tilelang.py` 的 `FLOAT_CALLS` 及 `src/device_profile.cpp` 的指令注册均需对应支持。
识别之后按第 4.2 节映射资源/参数，遵守 ISSUE 8 的服务时间、结果尾延迟和依赖唤醒口径，避免重复计时。
拆分诊断中 MHA combine 还出现 `log2`；后续按其实际运算类别显式登记，不能在导入失败时随意忽略。

### 5.3 异步复制：补表达识别并接入已有分组和等待

当前不是“所有 copy 和同步都不支持”：

- 普通 global/shared load/store、`tl.ppu_aiu_load` 已有支持。
- `tirx.ptx_commit_group`、`tirx.ptx_wait_group` 及部分 CTA barrier 已有支持。
- 本轮 mHC post 出现的 **`tl.ptx_cp_async` 尚未支持**，所以无法形成完整的异步复制依赖链。

在该用例中，源代码 `T.copy(d[...], d_shared)` 对应 global→TSM；设备 TIR 包含复制、commit、wait 和 barrier。
PPU codegen 本身具有 `tl.ptx_cp_async` 的兼容生成路径，不能仅因名字含 `ptx` 就认为目标设备选错。

在本阶段 roofline 近似下，可复用现有 global→TSM 存储层次与带宽竞争模型。
需要正确解码源/目的地址、实际 dtype、每 lane 有效数据量和谓词，再接入既有 group/wait：

1. 发起复制后，无关计算可以继续，不能立即阻塞整个 warp 到搬运结束。
2. commit 表示分组，不表示数据已经到达 TSM；wait 按保留组数等待相应旧组完成。
3. TSM 消费节点必须等待所需数据实际到达；复用缓冲区不能覆盖尚未读完的数据。
4. 保留 CTA 同步的线程范围与语义，不能把所有 barrier 当作相同的全 block 屏障。
5. 沿用“实际有效字节/带宽”的当前搬运约定，不为修复此问题提前引入 cache line 收费。

不要求新增一条 HBM 直达 TSM 的物理旁路，也不要求先做完整 SDK 指令级功能仿真。
不同复制表达可归一到公共传输描述，但不能仅更换名字后丢失 lane 地址或等待语义。

### 5.4 多 kernel 采用通用 runner

现入口 `scripts/gtsim_tilelang.py` 要求一个 device PrimFunc；MoE 与 PPU MHA inference 原始模块各有两个。
按第 4.3 节建立通用 host 调用描述/runner，支持单模块多 kernel 和 mHC pre 这种两次独立调用。
实际执行顺序应来自 host 调用信息，不能把 device module 的枚举顺序默认当作执行顺序。
已有单核模拟器可以复用，当前无需为跨核热缓存增加新模型。

### 5.5 split-K atomic：执行语义待补，非新增存储层级

代码检查未发现完整的原子读改写/同地址竞争建模。本轮先被 FP16 路径阻断，因此这是静态发现的后续验收项，
不能声称已通过实际 atomic 重放确认了具体耗时偏差。

多个 block 对相同 C 地址累加，不能无条件拆成独立的普通 load/add/store 后认为语义等价。
需要通用表达地址范围、读改写类型、同地址冲突与完成事件，复用已有缓存/访存资源；
具体原子吞吐与冲突近似应可配置并注明假设，尚未由本轮讨论确定数值。
不要求本轮模拟完整数值结果，但必须保留影响性能的竞争和先后关系。

## 6. 与模型支持缺口分开的事项

### 6.1 MoE 专家分配输入未公开

完整 shape 不能决定 `group_sizes`、`group_offsets`、`group_padded_offsets`、`group_idx_for_bx`。
这些数组决定实际执行范围、padding 与地址访问。原始 payload 未携带它们。

可以尝试依据官方生成器和 seed 重建，并明确记录得到的数组；但不同环境下的随机数和 gating 计算不应仅凭 seed 就认定一致。
准确配对需要原实测数组或可验证的一致性证据。均匀专家分配可作单独假设实验，不能冒充该公开耗时对应的负载。
这不要求 GTSim 做完整功能仿真；允许由测试端预先生成索引，作为性能仿真的输入。

### 6.2 PPU MHA combine 初始化疑点

官方 `example_mha_inference.py` L137 使用 `T.reduce_max(..., clear=False)`，之前未见对 `lse_max_local` 的初始化。
离线编译器报告 read-before-write，导出的 TIR 读取该旧值，adaptor 也报未初始化局部操作数。

应核对官方编译产物/源码语义，不应在 GTSim 中按 benchmark 名称强行补零或跳过。
如果最终必须修正算子实现，需要对修正版重新取得实测耗时，不能继续将旧报告值当作严格同源基线。

### 6.3 运行条件与离线编译环境

官方 payload 未提供同次运行的锁频、缓存命中及逐 kernel 寄存器/spill 报告。已有 CI 使用预热后的计时，
本阶段接受第 4.3 节的冷启动近似，不能因此把所有偏差都归因于峰值带宽/算力。

本次复用了 `/home/wch/work/ppu/tilelang` 的离线导出环境，编译器提交与 Old 基线一致，但有既有的无 SDK 构建补丁和 TVM 修改。
补丁已归档为 `compiler-local.patch`、`tvm-local.patch`。源码版本相同不代表与 CI 编译产物逐字节相同；
后续数值定参需要对齐实际 device TIR/生成代码，必要时检查 PASM。公共服务器本轮写入仅在 `/home/wch` 内，未改全局环境。

## 7. 复现材料与修复验收

本机完整材料目录：`E:\ppu\public-perf-review-20261130`；远程导出材料：`/home/wch/work/ppu/public-perf-review-20261130`。
以下文件是本地实验产物，**不假定随本 Issue 自动进入 Git 仓**：

- `GTSim-comparison.md`、`comparison.json` / `.csv`：实测来源、全部选定 shape、实际错误及空的仿真时间字段。
- `sources/`：原始 kernel 源码；`tir/`：输入/device TIR、压缩 JSON、动态形状输入及 lowering 状态。
- `replay/*.log` / `*.json`：实际导入结果；`replay-status.json`：命令与进程返回码。
- `module-inventory.json`：kernel 清单；`experiment-manifest.json`：版本与源码、TIR、二进制 SHA256。
- `export_paired.py`、`export_more.py`、`inspect_modules.py`、`replay_paired.py`、`summarize_paired.py`：导出、拆分诊断、重放与统计脚本。
- `old_payload.json`、`publisher_metadata.json`、`tilelang-890p.zip`：公开实测原始证据。

后续验收要求：

1. 先用上述原始完整 shape 重放，不改变官方 tiling，不通过换 BF16 源码、删运算、缩 shape 外推来绕过失败。
2. FP16/BF16/TF32 的类型和参数映射贯通到搬运字节、片段读写、矩阵节点及资源消耗；借用关系可追踪。
3. SFU 借参以配置表达，独立节点仍可重叠，有依赖的节点必须等待结果就绪。
4. 异步复制测试包含独立计算重叠、group/wait、数据到达前禁止读取与双缓冲复用；兼顾不同 dtype 与 lane 地址。
5. 多核报告逐核时间并按串行冷启动求和；任何子核失败，则整体标记失败，不对部分结果计算误差率。
6. MoE 缺失真实索引、MHA 初始化疑点和 atomic 尚未支持等情况继续明确列出；运行成功与严格配对成功分开统计。
7. 得到有效完整仿真后，使用同一 source+name 的 Old 时间计算 `误差=(预测-实测)/实测`；同时列出使用的近似与未对齐条件。
8. 回归此前已支持的 BF16/FP8、向量、搬运与同步用例；不能为新用例修改公共模型后让旧路径悄悄改变。

## 2026-11-30 修复记录

上述首轮失败点已逐项确认。此次按通用执行语义修改，没有按 benchmark 名称分支，也没有
修改原始 shape 或把 FP16/TF32 输入替换成 BF16。

| 问题 | 处理 |
|---|---|
| FP16 矩阵路径被 BF16 guard 拒绝 | 从参数、AIU、两种 ldmatrix、片段寄存器到 MMA/native parser 贯通真实 FP16 类型 |
| TF32 参数、片段和 MMA 缺失 | 独立 TF32 32-bit 存储类型，m16n16k8 编码，显式借用 FP32 Cube 参数；x4 只写每 lane 16B，不把 pointer extent 误作载荷 |
| rsqrt/log2 | 独立 SFU 操作及明确的 `cost.*` 借参来源，未注册函数继续失败 |
| cp.async | 按不同 intrinsic 的元素/字节单位解码；支持 lane 地址、谓词零填充、group/commit/wait 与真实 byte hazards；保留 cache 层级 |
| 部分线程 barrier | 新发现 mHC fuse 使用 `storage_sync("shared",3,64)`；仅同步两个参与 warp，校验 id/count，普通 global/shared 访存及 RMW 完成纳入 rendezvous |
| 动态标量地址 | 在 Bind 处保存运行时值/寄存器依赖；向量逐元素保存，读取一次，后续索引使用绑定结果；整数数组仍须真实输入 |
| multi-PrimFunc | `--kernel` 只遍历选定函数的属性；新增显式 host 顺序 manifest runner，按 `serial_sum_cold_kernels` 汇总，任一核失败则无总预测 |
| atomic_add | device/relaxed/FP32 读改写；LLC 按重叠字节范围持锁至写确认，独立地址并行，同地址 lane 更新不被 coalescing 合并丢失 |

新增 `tests/atomic.cpp`、`tests/issue9_coverage.py` 及原始官方 IR fixtures。
全部 **42/42 CTest** 通过（本地 `E:\ppu\issue9-validation\ctest-final.log`）。测试包括
混合谓词的有效字节、零填充、partial barrier、动态标量索引依赖、atomic 地址互斥/完整完成、
多核顺序和失败传播；原有 BF16/FP8、DeepSeek、NoC/KVD 和延迟测试仍通过。

完整规模验证还发现了调度开销问题：每个 cycle 重扫所有待入驻 block 的节点以查找
placement hint。现在缓存这一不变属性，并在一次 dispatch 内复用相同 placement/resource
类别的失败匹配；下一 cycle 重新匹配，以保留 block 退休、dispatch deadline 与资源释放语义。
相关动态入驻、固定 CU 和大小 block 混合的回归通过。

完整形状回放与单 CTA 语义检查分别归档在 `E:\ppu\issue9-validation` 和
`/home/wch/work/ppu/issue9-validation-20261130`。完整 MHA BHSD 已完成 64 CTA、536,960 节点：
31,858 cycles / 1.3GHz = **24.506154 µs**；对应 Old **10.892615 µs**，误差 **+124.979533%**。
完整 MHA BSHD 已完成 64 CTA：67,575 cycles = **51.980769 µs**，对应 Old **41.617348 µs**。
这些是覆盖成功后的初步性能结果，不能据此宣称延迟、寄存器占用和机器状态已经校准。
完整 mHC pre fuse 已完成 2,048 CTA、2,584,576 节点：247,446 cycles，即 190.343077 µs。
随后完整 mHC pre GEMM 也已完成 64 CTA、8,344,256 节点：511,027 cycles。
两核按冷启动串行相加得到 **583.440769 µs**，与 Old 518.538955 µs 相比误差 **+12.516285%**。
完整 mHC post 已完成 4,096 CTA、14,528,512 节点：404,899 cycles，即 **311.460769 µs**，
相对 Old 87.986735 µs 的误差为 **+253.986051%**。这些偏差尚未通过调参消除。
其余完整规模回放状态以归档报告为准；不能把完整 CTA 检查填写为整核预测。

随后进行了独立的 adaptor 速度优化，见 [构建与原生执行性能](../adaptor-performance.md)。
旧版本尚未完成的两种 Split-K 整核回放已停止；已有完整 CTA 检查保留，整核状态仍为未完成。

仍保留两个明确的外部阻塞：MoE 原实测路由数组缺失；MHA inference combine 的原始 IR
读取未初始化局部值。测试确认它们仍然失败，不填零、不跳过，也不以部分 kernel 时间与 Old
整体计时比较。不同 memory-order、返回旧值及非 FP32 atomic 仍明确拒绝。

参数、物理路径近似和 host manifest 格式详见 [多 kernel 回放与建模假设](../tilelang-host-launches.md)。
尤其是 cp.async 资源复用、TF32/SFU 借参和 atomic 服务速率均显式标为未校准；当前 atomic
采用两段访存往返的保守近似，并非还原实际原子单元和缓存一致性协议。

## 2026-11-30 复核补充：Bind 无条件增加 VALU move（P2，已修复）

### 问题与原因

位置：`scripts/gtsim_tilelang.py` 的 `tirx.Bind` 分支，复核时约第 1234–1245 行。
对包含内存或局部值读取的绑定表达式，当前代码先通过 `expression_operand` 获取结果，
随后无条件调用 `compute_value(..., "move", ...)`，再将绑定槽关联到这个新节点。
即使原加载/计算节点已经产生所需结果，也会额外产生一次占用 VALU、具有结果延迟的 move。

例如以下两种表达在本例中只有中间结果是否命名的区别：

```text
直接表达：B[i] = A[i]          → load A → store B
引入绑定：x = A[i]; B[i] = x   → load A → move → store B（当前实现）
```

`Bind` 的命名/值绑定语义本身不证明硬件需要执行额外复制。这里应让 `x` 关联到已有结果，
并保留 store 对 load 的依赖。问题属于 adaptor 对 IR 语义的计费方式，不是 move 的吞吐或延迟参数不准确。
现有 `store_value` 路径已经有复用已有 producer 的处理，Bind 应遵循一致的结果与依赖建模规则。

### 独立复现结果

以仓内 `tests/data/tilelang/copy_fp16.json.gz` 为输入，复制一份 IR，仅将原 BufferStore 的
读取表达式改写成 `Bind(tmp, 原读取表达式)` 后再存储 `tmp`；地址、搬运字节、dtype、grid 均不变。
两组均使用同一份本轮 Release 构建的 `gtsim_ir`：

| 表达方式 | vector_load 节点 | store 节点 | move 节点 | 总时间 | 估算寄存器峰值/线程 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原直接复制 | 4 | 4 | 0 | 597 cycles | 4 B |
| 增加 Bind 中间名称 | 4 | 4 | 4 | 603 cycles | 4 B |

多出的 move 占用计算资源并延后后继节点，使语义等价的 IR 得到不同时间。
该例没有观察到寄存器峰值变化，不能据此宣称寄存器估算也出现错误。
本地复现材料位于 `E:\ppu\issue9-review`：`probe_bind.py`、`bind-probe.json`、
`direct.dag` / `bind.dag`、对应 `.log` / `.tsv`；这些文件不假定随本 Issue 进入 Git 仓。

### 通用修复方向与验收

1. 将值绑定、依赖跟踪与实际运算计费分开；已有结果可复用时，绑定到原 producer，
   或通过不收费的别名记录表达，不能因出现 Bind 就增加计算工作量。
2. 保留绑定时的值快照、词法作用域、逐 lane/向量分量、局部槽及寄存器生命周期语义。
   后续源变量或存储被覆盖时，不得重新读取变化后的值；地址索引依赖与数据依赖仍须准确。
3. 确实需要数据复制的情况仍按统一规则生成 move，不能简单删除所有 move，
   也不能按 benchmark 名称或专门匹配本例来绕过问题。
4. 增加“直接使用结果”和“Bind 命名同一结果”的等价性回归，覆盖加载结果与运算结果；
   检查实际运算计数和模拟时间一致，并检查索引使用、覆盖后使用及向量绑定的依赖正确。
   测试不能仅以“存在 move 节点”为正确性标准。
5. 修复后重跑现有回归及官方用例，分别记录语义正确性与性能变化。

本轮独立构建的 42/42 CTest 已通过，但未发现上述等价性问题。
完整 MHA BHSD 也已独立重放通过：64 CTA、536,960 节点全部完成，31,858 cycles，
即 24.506154 µs，相对官方 Old 10.892615 µs 为 +124.98%。
这个完整结果与修复记录一致；Bind 小例只证明额外计时存在，**尚不能将 MHA 的全部偏差归因于此**。

### 修复与复测

以上独立复核描述的是修复前行为。现已将 Bind 的命名与指令计费分开：

- 加载或计算已经返回唯一 producer 时，绑定槽直接由它定义，不新增 VALU 指令。
- 不可变绑定的别名共享槽与存活期，不因增加名称重复计算寄存器占用；广播和位重解释
  使用实际 producer 的结果字节数，避免把逻辑向量宽度当成新增存储。
- 从可变 local buffer 捕获值仍生成快照 move，保留源槽被覆盖前的读后写依赖。
  每次动态绑定具有独立的值版本，旧别名在重绑定和内层作用域结束后仍指向原结果。
- 逐线程、逐向量分量保存运行时整数值；索引读依赖实际加载节点，不再依赖多余 move。

新增 `tests/tilelang_bind.py`，比较直接表达、单次命名和连续别名的逐 warp 运算、依赖、
模拟周期及寄存器峰值；覆盖加载、算术、类型转换和广播。另检查重绑定、局部覆盖后的旧值、
部分 lane 的内层作用域和向量分量。原动态索引测试加强为检查同 warp 的真实索引加载依赖。

| 最小用例 | 直接表达 | Bind 命名 | 连续别名 | 寄存器峰值/线程 |
|---|---:|---:|---:|---:|
| FP16 向量复制 | 597 cycles | 597 cycles | 597 cycles | 4 B |
| FP16 加法后存储 | 603 cycles | 603 cycles | 603 cycles | 4 B |
| FP16 → FP32 → FP16 转换后存储 | 609 cycles | 609 cycles | 609 cycles | 8 B |
| 标量加载后广播存储 | 597 cycles | 597 cycles | 597 cycles | 2 B |

仓库重新构建后 **44/44 CTest 通过**，工作负载参数边界检查通过；H100 的 8 个 GEMM 和
6 个 FA3 验证点完成，MAPE 分别为 2.74% 和 7.13%。
原始官方 9 个模块、11 个子核逐个进行了完整 CTA 0 的修复前后构建和原生回放对比：
8 个子核成功，MoE 的两个子核仍缺少实际整数路由输入，MHA combine 仍报告原有未初始化读取。
没有补造路由值或忽略错误。

成功子核中，mHC pre fuse 的 CTA 从 **1,262 → 1,198 节点**，恰好去掉 64 次多余 move，
其他运算计数不变；周期 **36,466 → 36,274**，寄存器峰值保持 **164 B/thread**。
其余成功子核的 CTA 运算计数、周期和寄存器峰值均不变。此处 CTA 周期不是整核预测。

完整 grid 另外重跑 MHA BHSD 和 BSHD，均为原始 64 CTA：分别完成 **536,960 / 669,184 节点**，
仍为 **31,858 / 67,575 cycles**。本次修复未改变这两个 MHA 的预测，不能解释其既有性能偏差。

受影响的 mHC pre fuse 也完成了原始 **2,048 CTA** 的完整回放，全部 **2,453,504 节点**退休，
比旧结果少 **131,072 个 move**；其余运算计数不变。总周期（含 fabric drain）为
**248,279 cycles / 190.983846 µs**，相对历史完整结果 247,446 cycles 增加 **833 cycles / 0.337%**。
已核对 TIR、输入哈希、完整 profile 文本及寄存器估算均相同。记录中 CE 流量分布和缓存统计
发生变化；单 CTA 的周期减少不能直接外推到有动态放置、缓存和带宽竞争的整核。
本次验证证明额外 move 被消除且完整回放通过，不宣称整核一定加速，也未逐事件归因这 833 cycles。

本轮材料在 `E:\ppu\issue9-bind-fix`：`ctest-final.log`、`official-cta-comparison.json`、
两个 `mha_fwd_*.json`、`mhc_pre_fuse.json` 完整回放报告、`full-fuse-comparison.json`、
专项复现与差分脚本。原独立复核材料仍在
`E:\ppu\issue9-review`。本次没有改算力、带宽或指令时序参数。

[allowlist]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/maint/scripts/ppu_perf_890p_allowlist.yaml
[ci-runner]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/maint/scripts/ppu_run_regression.py
[mhc-post]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/deepseek_mhc/example_mhc_post.py
[mhc-pre]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/deepseek_mhc/example_mhc_pre.py
[reg-mhc]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/deepseek_mhc/regression_example_mhc.py
[mha-bhsd]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/flash_attention/example_mha_fwd_bhsd.py
[mha-bshd]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/flash_attention/example_mha_fwd_bshd.py
[reg-attn]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/flash_attention/regression_example_flash_attention.py
[mha-infer]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/ppu/flash_decoding/example_mha_inference.py
[reg-decode]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/ppu/flash_decoding/regression_example_flash_decoding.py
[moe]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/fusedmoe/example_fusedmoe_tilelang.py
[reg-moe]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/fusedmoe/regression_example_fusedmoe.py
[splitk]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/gemm_splitk/example_tilelang_gemm_splitk.py
[splitk-vec]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/gemm_splitk/example_tilelang_gemm_splitk_vectorize_atomicadd.py
[reg-splitk]: https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/examples/gemm_splitk/regression_example_gemm_splitk.py
