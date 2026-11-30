# ISSUE 10：降低 TileLang adaptor 构图与大规模 GTSim 回放开销

日期：2026-11-30。状态：PERF-01/02/03 已实现并完成首批验收；PERF-04/05/06 留待后续。

关联：[已有性能优化及测量](../adaptor-performance.md)、
[ISSUE 9：官方负载覆盖](009-ppu15-official-tilelang-benchmark-coverage.md)。

## 1. 问题与目标

当前大型算子的仿真耗时较长，尤其是 adaptor 把 device TIR 展开成 GTSim DAG/DSL 的阶段。
每个 CTA（即 block）重复解释 TIR，计算 lane 地址、访问范围、寄存器存活期和依赖；
随后还要传输、序列化、解析大量节点。参数扫描若每次重新构图，会重复支付这些成本。

本 Issue 优化的是 **宿主机完成构图与模拟所需的 wall time 和内存**，不是调整预测的 PPU 执行周期。
不得通过减少 grid、删运算、关闭寄存器估算、放宽依赖或降低模型精度来宣称加速。

当前 PPU 为计算/搬运组件主导的 DAG 调度，warp 操作仍有独立依赖和资源竞争。
本 Issue 不增加真实硬件 warp scheduler 的细节，也不把 warp 操作统一合并成整算子 roofline 时间。

目标按两类场景分别验收：

1. **首次运行新工作负载**：降低完整构图和原生处理开销。
2. **同一工作负载扫描硬件参数**：跳过不必要的重复构图，同时保留可追溯的输入与配置。

## 2. 已有优化，不应重复作为新方案

当前 HEAD `bc352cd` 已包含以下优化；本次剖析使用该提交加当时未提交的 Bind 修复脚本快照：

- `gtsim_ranges.py` 按实际字节边界维护区间依赖，相同状态的 register lanes 共享区间表。
- 地址整数表达式编译为受限 Python AST，lane 无关索引减少重复求值。
- 寄存器存活期使用区间/lane 分组，并缓存部分不可变访问几何。
- `--jobs` 使用有界多进程窗口构图，并保持确定的 CTA 输出顺序。
- 原生 block 调度在相关资源/队列状态变化时才重新搜索，避免每周期重复全量搜索。

已有优化的性能与正确性记录见关联文档。本 Issue 继续处理剩余开销，不回退这些优化。

## 3. 实测证据

### 3.1 当前单 CTA 分阶段测量

本轮使用 Windows Python 3.14.0a5、原始完整 shape 的 CTA 0、开启寄存器估算。
以下是无 profiler 的单次测量，供定位阶段，不是跨平台性能承诺，也不代表完整 grid 时间。

| 输入 | 节点/CTA | 构图 | DSL 文本序列化 | pickle / unpickle |
| --- | ---: | ---: | ---: | ---: |
| MHA BHSD | 8,390 | 2.147 s | 0.089 s | 0.038 / 0.049 s |
| mHC post | 3,547 | 1.071 s | 0.027 s | 0.015 / 0.018 s |

这两个样本里主要是构图计算，而非文本写出。pickle 测量仅包括对象编解码，不包括全部 IPC 等待/复制。
不能因此断言数千万节点的文本解析和 IPC 不重要，也不能优先用换文件格式代替构图热点优化。

### 3.2 已有完整规模报告

此前完整 mHC post 的记录：

| 项目 | 结果 |
| --- | ---: |
| CTA 数 | 4,096 |
| 节点数 | 14,528,512 |
| 构图进程数 | 16 |
| 构图及序列化 | 767.77 s，约 12.8 min |
| 原生进程 | 329.96 s |
| 端到端 | 1,098.32 s，约 18.3 min |

该完整报告来自此前公共服务器运行，本次排查没有重跑完整 grid。
`native_process` 包括解析、初始化、模拟、输出，不能把 329.96 s 全部认定为调度循环耗时。
本机单 CTA 与远程完整 grid 的机器、Python 版本及并发条件不同，不交叉外推加速比。

### 3.3 热点与重复计算

剖析定位到的热点包括：

- `Block.vector`：反复读取 buffer 描述、求 shape/stride/offset、构建逐 lane 地址。
- `Block.local`：反复检查并生成相同局部访问范围与 Span 对象。
- `fragment_offsets`：重复计算片段布局映射。
- 寄存器依赖与存活期更新：仍有动态状态维护成本，不能直接跳过。

MHA CTA 0 的几何统计：

| 项目 | 调用次数 | 不同几何组合数 |
| --- | ---: | ---: |
| 局部访问范围 | 14,720 | 216 |
| 矩阵片段地址 | 1,088 | 160 |

现有片段地址 LRU 在该样本中为 **0 hits / 1,088 misses**。缓存键包含带 block/warp/IR
位置的诊断文本；结合容量限制，实际相同的访问几何没有有效复用。诊断上下文应与纯几何结果分离。
向量路径也有明显重复工作，不能只针对 GEMM/ldmatrix 做专门加速。

### 3.4 隔离原型验证

隔离原型仅做两项修改：

1. 单 Block 内有界缓存不可变局部访问 Span，键包含 allocation、边界、地址、长度、dtype、lane。
2. 片段地址按完整几何条件缓存，不将诊断字符串纳入键；失败时仍保留原调用上下文。

每组交替执行 3 次，构图耗时中位数：

| CTA 0 | 原实现 | 原型 | 耗时降低 |
| --- | ---: | ---: | ---: |
| MHA BHSD | 2.029 s | 1.522 s | 约 25% |
| mHC post | 0.816 s | 0.595 s | 约 27% |

两例的 DSL SHA256 分别逐次一致，寄存器峰值分别保持 544 / 212 B/thread。
这些结果只说明优化方向可行：**不是完整 grid 加速比，不是通用正确性验收，原型也尚未合入。**

## 4. 优化项与建议顺序

| 编号 | 优化项 | 优先级 | 当前状态 |
| --- | --- | --- | --- |
| PERF-01 | 复用已生成 DAG，支持硬件参数批量重放 | 第一批 | 已实现 build-only、内容身份缓存、独立/多配置重放与报告 |
| PERF-02 | 复用纯访问几何、预解析不变 buffer 信息 | 第一批 | 已实现有界几何复用、静态 buffer 预解析并完成差分 |
| PERF-03 | 拆分各阶段计时、控制并行和内存 | 第一批 | 已实现可选分阶段统计，保留有界并行 |
| PERF-04 | 通用构图计划和参数化 CTA 模板 | 第二批 | 设计与实现待完成 |
| PERF-05 | 紧凑传输/二进制表示/原生批量实例化 | 后续按测量推进 | 待 PERF-03 确定瓶颈占比 |
| PERF-06 | 按需实例化运行状态、调度热点优化 | 后续结构改造 | 尚未实施，不与简单缓存优化混为一项 |

### PERF-01：相同工作负载只构图一次

若 device TIR、输入和构图策略不变，只修改运行期算力、latency、缓存容量/带宽或 CU 数，
优先复用同一 DAG。当前 Linux/WSL 已可使用：

```bash
# 首次构图并保存；按负载补充 --inputs、--kernel、--backend-report。
python3 scripts/gtsim_tilelang.py device.json.gz --sim build/gtsim_ir \
  --jobs 4 --dag workload.dag --report first.json

# 后续使用不同运行期 profile 重放相同 DAG。
# configs 根目录下应包含 ppu15/device.cfg。
GTSIM_CONFIG_DIR=/path/to/configs build/gtsim_ir < workload.dag > replay.log
```

本轮需满足的工程能力（完成情况见第 7 节）：

- 单独构图/重放入口或统一 runner；原入口仅用 `--dag` 保存后仍执行模拟，独立构图需要新入口或选项。
- 缓存 manifest：TIR 哈希、选定 kernel、实际整数输入、adaptor 全部模块版本、DSL 版本、
  寄存器策略/override、backend allocation/spill 报告及其他影响图的选项。
- shape、dtype、tiling、编译选项和 target 随编译产物登记；影响输入语义的修改必须使缓存失效。
- 每次重放记录 DAG/profile/二进制哈希、版本、退出状态、wall time 与预测 cycles，不能因复用 DAG 丢失可追溯性。
- 缓存只在完整成功输出后生效；并发构建同一键不得读取半成品，损坏/版本不兼容须拒绝或重新构建。
- 多 kernel 缓存逐个记录，并保留真实 host 顺序和失败传播。

这里缓存的是**软件构图结果**，不是模拟中的硬件缓存热状态。各次模拟仍按所选冷热策略初始化。
硬件变化若导致重编译、tiling、指令选择或 spill 改变，需要新的 DAG，不能继续复用旧 workload。

### PERF-02：纯几何与动态状态分开

建议在已有通用方法中实现，不按算子名、特定 shape 或某个 IR 节点编号添加特殊路径：

- 对不变 buffer 的 pointer/scope/dtype、rank、静态 shape/stride/offset 做一次解析。
- shape 或地址依赖环境时只复用求值计划；必须包含全部相关值才能缓存求值结果。
- 局部访问和片段布局复用不可变几何；缓存有容量上限和明确生命周期，不把所有 CTA 永久保留。
- 几何缓存不保存当前 writer/readers、动态节点 ID、依赖集合或内存读取的整数值。
- 运行中变化的 allocation 边界、视图范围、lane mask、packed dtype 等必须参与有效性判定。
- 失败报告仍包括当前 block/warp/IR 位置，不因命中缓存而跳过边界检查或复用错误上下文。

可再考虑将整数表达式编译计划从每 Block 生命周期扩展到不可变 kernel/worker 生命周期，
但必须防止 IR 被修改后命中旧计划。profile 显示它不是唯一热点，不能预先承诺巨大收益。

### PERF-03：细分计时并有界并行

现有 `dag_build_and_serialize` 混合构图、IPC 和序列化，`native_process` 混合原生全部阶段。
建议增加可选统计：

| 层次 | 应记录的项目 |
| --- | --- |
| adaptor | IR 读取/计划建立、每 CTA 构图、worker CPU time、结果等待/传输、序列化/写入 |
| 原生 | DSL 解析、模型初始化、模拟循环、timeline/report 写出 |
| 规模/资源 | CTA、节点/边、DSL 字节、父进程与 workers 峰值内存、CPU 配额、jobs、临时文件位置 |

并发阶段会重叠，worker 时间之和不是 wall time；不能将重叠统计直接相加得到端到端时间。
先比较同机 jobs=1/2/4/8 等已授权并行度，关注内存和临时文件 I/O。
保留有界窗口与确定输出顺序，不为追求并行度无限提交全部 CTA，也不默认占满公共服务器。

### PERF-04：复用构图计划与 CTA 模板

先把不可变 TIR 结构预解析成通用执行/构图计划；进一步对能证明等价的 CTA，复用局部节点结构、
依赖模板和资源需求，再按 block 坐标实例化地址并重定位节点/边。

必须证明或检查的复用条件包括：

- 分支路径、循环次数、active lane、操作类型、dtype、执行粒度一致。
- 局部/共享/全局的相对地址关系和别名关系允许复用，而非只看 op 数量一致。
- 动态整数索引、block swizzle、边界 mask、跨迭代 buffer 复用等均被正确参数化。
- 寄存器生命周期与 TSM 需求可复用；不可复用时仍逐变体计算。

不同边界块或路径生成不同变体；不能证明等价的输入走现有构图路径。
仅抽查两个 block 相同不足以授权复用整个 grid。

**仍然实例化和模拟全部 block 的真实任务、地址与竞争，绝不将单 CTA 时间乘以 CTA 数。**
NoC、缓存复用、驻留、atomic 互斥及异步复制依赖都必须保持。
这一步可以减少重复 Python 分析；只要输出仍为全量展开文本，节点传输/解析的规模成本仍存在。

### PERF-05：减少进程传输与解析成本

依据分段测量再选择 worker 输出紧凑数据块、二进制 DSL 或 C++ 批量实例化。
若模板只在 adaptor 内复用，后端仍读取上千万节点，后端成本不会自动消失。

要求明确格式版本、完整性/边界校验、确定性顺序，保留可读导出用于诊断。
不能删除依赖、地址或 dtype 信息来换取体积降低；新旧格式应解码成语义相同的输入。
不以“全项目重写 C++”作为缺少 profile 依据的第一步。

### PERF-06：按需运行状态与原生模拟优化

在巨大 DAG 的内存/初始化成本确认为主要问题后，可考虑只为驻留和待入驻 CTA 建立运行状态，
完成后回收；模板和后续工作负载信息保留为紧凑结构。

必须维持原有全局寄存器预算计算、动态 block 放置、跨 CTA 缓存状态、atomic 互斥、事件顺序、
最终 store/回写 drain 和 trace 完整性。即使 CTA 计算结束，未完成的异步请求仍必须持有有效状态。
若模拟循环本身占比较大，再按 profile 优化就绪队列扫描和事件推进；跳过空周期不能漏掉
FU 就绪、依赖唤醒、带宽仲裁变化、block dispatch deadline 或回写进展。

## 5. 正确性与性能验收

### 5.1 正确性是前提

- 纯缓存/解析优化：同输入生成的 DSL 尽量逐字节一致，寄存器峰值一致。
- 模板/格式改变导致 ID 或表示改变时：规范化比较操作属性、实际地址、依赖边类型及事件语义，
  不能只比较节点数和总周期。
- 完整回放比较周期、FU 工作量、各级搬运字节、缓存统计、fabric 行为、block 驻留及节点时间线。
- 单独验证非法/越界/未初始化输入仍拒绝，不能因缓存命中掩盖错误。
- 缓存失效验证覆盖修改整数输入、adaptor 辅助模块、IR、寄存器报告和 DSL 版本。

覆盖至少包括：矩阵、vector、SFU、reduce、同步、普通搬运与 AIU/cp.async；不同 dtype 与 FP4 打包；
局部/共享重叠视图、partial lanes、动态索引、绑定快照/重绑定、边界块和多 kernel。
包含 CTA 0、非零 CTA、尾块以及代表性完整 grid。优化必须保留 ISSUE 9 已修复的 Bind 语义。

### 5.2 计时方法

使用仓内现有单 CTA 基准记录未优化和优化版本：

```bash
python3 scripts/benchmark_adaptor.py device.json.gz \
  --blocks 0,1 --repeats 3 --report cta-before.json
# 切换到待验证实现后，对同一输入、同一机器再次运行：
python3 scripts/benchmark_adaptor.py device.json.gz \
  --blocks 0,1 --repeats 3 --report cta-after.json
```

按负载补 `--inputs`、`--kernel`；block ID 必须在真实 grid 内。保存前后源码和全部辅助模块哈希。
随后使用相同 Release 构建设置、jobs、trace 输出选项与原始 shape 做完整回放。
记录每次原始时间、重复次数、中位数、峰值内存和运行环境；避免只保留最快一轮。
无 profile 的计时用于性能结论，有 profile 的运行用于定位热点，两者不能混为一组样本。

分别报告：首次构图、缓存命中重放、单 CTA 和完整 grid；不能用首次编译/JIT差异冒充构图加速。
隔离原型的 25%–27% 不作为所有负载必须达到的阈值；每个优化应报告实际收益及有无回退。

### 5.3 第一批完成条件

- [x] DAG 复用身份/失效与逐次重放报告齐全，失败不会产出成功的模拟记录；完整 `built` 产物与运行结果分开。
- [x] 纯几何复用按公共语义实现，保留边界检查与依赖，覆盖矩阵和非矩阵路径。
- [x] 分阶段计时与内存/规模信息足以分辨下一轮瓶颈。
- [x] 现有回归、新增差分与代表性完整 grid 均通过，报告实际加速而非推算加速。
- [x] 参数化模板与更大结构改造单独登记状态，不因第一批完成就宣称全部性能问题解决。

## 6. 原始证据位置

以下为本地实验材料，不假定随本 Issue 自动进入 Git 仓：

- `E:\ppu\adaptor-perf-review\findings.md`：本轮排查报告。
- 同目录 `snapshot/`、`profile_builder.py`：冻结脚本与单 CTA 计时/剖析工具。
- `mha-baseline.json`、`mhc-baseline.json`、`*-profile.profile.txt`：阶段计时及热点。
- `mha-census.json`：访问几何重复次数和缓存命中统计。
- `probe_geometry_cache.py`、`geometry-cache-comparison.json`：隔离原型、交替 A/B 原始数据与哈希。
- `E:\ppu\speed-validation\full-comparison.json`：此前完整 mHC post 与原生阶段对比。

稳定复现方法和必要的合法 fixtures 已纳入仓内测试/benchmark，不要求其他开发者拥有以上 E 盘路径。
上文原型与早期报告保留为历史证据；正式实现和验收见下节。

## 7. 第一批实现与验收记录

使用说明见 [DAG 复用与宿主机性能统计](../dag-cache-and-profiling.md)。

- **PERF-01**：新增 `gtsim_cache.py`、`gtsim_replay.py`；原入口增加 `--build-only`、`--cache-dir`、
  `--compile-metadata` 和运行期 `--config-dir`。按完整构图身份校验 DAG/manifest，原子发布目录，
  并发构建同键采用一致的已完成产物。构图中源码发生变化时拒绝发布。多配置重放相互冷启动；
  host runner 逐 kernel 复用，保持原顺序与失败传播。坏缓存明确拒绝，不自动覆盖。
- **PERF-02**：Block 内局部几何缓存上限 4,096；片段纯几何 LRU 上限 512，诊断文本移出键；
  buffer 描述与字面常量 shape/stride/offset 预解析。动态值、当前 allocation 边界和所有依赖状态
  继续实时处理。没有引入 CTA 模板，也没有扩展整数求值计划的生命周期。
- **PERF-03**：`--stats` 提供每 CTA/worker 的 wall/CPU 时间、等待结果、序列化/写出、规模和 RSS；
  原生 `--perf-report` 区分解析、初始化、模拟循环和输出。统计不改变事件或周期。
  RSS 的 Windows 原生支持尚未提供，记为 null；本轮在 WSL/Linux 验证。其余统计口径见使用文档。

### 7.1 正确性

46/46 CTest 通过，工作负载参数边界检查通过。最后的缓存回放路径调整及格式测试通过专项复测。
H100 的 8 个 GEMM 和 6 个 FA3 验证点完成，MAPE 保持 2.74% / 7.13%；安装后的独立构图和重放 smoke 通过。
新增 `adaptor_geometry.py`、`dag_cache.py`：

- 对比缓存开启/关闭的逐字节 DAG 与寄存器峰值，覆盖矩阵、向量、SFU/reduce、同步、AIU/cp.async、
  FP4、动态形状、partial lanes、CTA 0/非零 CTA/尾块；既有 Bind/索引/别名回归继续通过。
- 检查 allocation 边界变化及非法片段仍拒绝，错误包含当前调用上下文。
- 检查整数输入、kernel、IR、辅助模块、寄存器策略/override、backend allocation/spill、编译来源改变后失效；
  运行期 profile 改变时复用同图；损坏/不兼容产物拒绝，构图中途失败不发布，两个并发构建只发布一份完整结果。
- 检查统计开启/关闭、fresh/cache/standalone replay 的结果和 trace 一致，多 kernel 保留 host 顺序。

完整 MHA BHSD 原始 **64 CTA、536,960 节点、1,998,080 条依赖边**进行了优化前、优化后和命中缓存回放。
完整 DAG 逐字节一致，全部共同模型报告字段一致；CTA 0/1/63 的节点 timeline、全部 block residency
和完整 fabric trace 均逐字节一致，预测始终为 **31,858 cycles**。

### 7.2 同机性能样本

WSL Python 3.12，同机交替执行 3 次，单 CTA 0 构图中位数（开启寄存器估算，不使用 profiler）：

| 输入 | 优化前 | 优化后 | 耗时降低 |
|---|---:|---:|---:|
| MHA BHSD | 2.551 s | 1.556 s | 39.0% |
| mHC post | 0.735 s | 0.569 s | 22.5% |
| mHC pre fuse | 0.390 s | 0.338 s | 13.5% |

三者 DAG 哈希与寄存器峰值逐次一致，分别保持 544、212、164 B/thread。

完整 MHA，固定 `jobs=4`、同一 Release 二进制与相同 trace 选项，每种工作流一次样本：

| 工作流 | 构图及序列化 | 端到端 |
|---|---:|---:|
| 优化前，保存 DAG 并模拟 | 54.31 s | 65.42 s |
| 最终实现，首次缓存构建、保存 DAG 并模拟 | 31.53 s | 44.18 s |
| 最终实现，命中缓存后模拟 | 0 s | 15.10 s |

最终两项还开启了 `--stats`，其开销包含在上述时间内。首次运行包含缓存发布和额外 DAG 导出；
命中缓存的一项不重复导出 DAG。这是不同工作流的实测成本，不是纯函数加速比或多次统计置信区间。
同机仍有系统负载/文件缓存波动，不把单次完整样本推广为所有算子的固定收益。

最终首次运行的原生阶段中，profile/DSL 解析 **3.17 s**、初始化 **2.02 s**、模拟循环 **2.56 s**；
完整原生进程 **8.87 s**，还包含输出和退出清理。父进程峰值约 88 MiB，四个 worker 各约 62 MiB，
原生进程峰值约 926 MiB；这些峰值不是同时采样，不能相加当作总峰值。
约 201 MB 的持久 DAG 位于 Windows 挂载点，缓存命中后的解析会受其 I/O 影响；首次运行使用已构好的
Linux 临时文件回放，避免不必要地转向较慢的持久路径。`--temp-dir` 和缓存位置均可显式选择。

完整产物与前后源码在 `E:\ppu\issue10-validation`：`before/`、`after/`、`geometry-benchmark.json`、
`mha-before.json`、`mha-final.json`、`mha-final-cached.json`、`full-final-wall.json`、对应 DAG/trace 和回归日志。
PERF-04/05/06 尚未实施；全量节点展开、传输、原生解析和运行状态的规模开销仍然存在。

### 7.3 原生重试热点（后续独立优化）

按后续采样建议，先处理请求入队失败后的重复扫描和节点查找，再推进 CTA 模板及紧凑存储。
已将固定请求信息移到首次发起时准备，并按实际入口容量分组重试。
只有容量阻塞能跳过同组后续请求；地址冲突、时间门槛和发射额度分别处理，保持原有顺序与周期统计。
实现、对照模式及计数口径见 [原生访存重试优化](../memory-retry-performance.md)。
