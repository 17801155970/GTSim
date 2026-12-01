# PPU 1.5 实卡流水图采集与 GTSim 对照指南

更新：2026-11-30。读者：内网测试人员及内网 agent。

目标参考是 `DeepSeek-V4.1-PPU15-traces.html`：观察计算、搬运、等待及重叠，并与 GTSim 对照。
本文命令按本仓当前接口和公开 SDK 文档整理；**尚未在内网实卡执行验收**，先核对本机工具帮助。
所有采集、PASM、TIR、张量和报告留在内网。不要上传到 GitHub，也不要提交含内网数据的报告。

## 1. 先明确能得到哪一种图

| 图的层级 | 工具/方法 | 能得到的内容 | 不能据此声称的内容 |
| --- | --- | --- | --- |
| kernel/stream 时间线 | Asight Systems：`asys` + GUI | kernel 起止、运行时 memcpy/memset、stream 关系与重叠 | kernel 内每次 AIU/MMA/VALU 的起止 |
| kernel 内资源诊断 | Asight Compute：`acu` + GUI | PASM、指令执行次数、warp 停顿采样、FU 和访存指标 | 全部 warp 的逐操作完整时间线 |
| 指标随时间变化 | `asys` PPU metrics | 按窗口采样的资源利用率/吞吐曲线 | 每一条指令的精确占用区间 |
| kernel 内阶段时间线 | 设备端少量计时插桩，需另行实现 | 指定 warp 的关键阶段边界、等待返回时刻 | 无扰动的真实 FU 忙碌区间 |
| 完整 warp 指令事件 | 厂商硬件 trace，如实际 SDK 提供 | 取决于硬件导出的事件字段 | 不能假设公开 `acu/asys` 已有此开关 |

GTSim 的 node ID、issue、operands_read、end 是模拟器生成的事件。实机 PASM 的 PC 与模拟节点
也未必一一对应：TIR 操作可能被融合、拆分或删除。**不能把 ACU 计数除以算力再画成“实测流水”。**

建议先完成第 2–6 节，得到真实 kernel 时间线和内部统计；如果重点是 AIU 与 Cube 的阶段重叠，
再推进第 8 节。完全相同粒度的逐指令图，需要先确认第 9 节的厂商支持。

官方依据：[Systems 采集](https://help.aliyun.com/zh/document_detail/2879849.html)、
[Compute 采集与 Warp Sampling](https://help.aliyun.com/zh/document_detail/3012044.html)。

## 2. 环境和实验身份

### 2.1 使用已分配的容器和卡

- 所有操作在已有 SAIL/PPU SDK 容器内完成。宿主机使用预置 `nerdctl` 进入机房指定容器；不要安装 Docker。
- 不更换驱动、修改全局环境或自行设置锁频。沿用机房分配的卡、设备可见性与频率策略。
- 多卡机器本实验只使用分配的一张卡；确认容器内逻辑设备 0 对应哪张物理卡。
- 使用本机已匹配 SDK 的 PPU PyTorch/TileLang，不用公网同名包替换。缺少组件时记录版本和错误，请机房提供兼容环境。
- `asys` 与 `acu` 分开运行，不嵌套，也不同时争用同一卡的性能计数器。

### 2.2 建立独立结果目录

以下代码均为 **Bash**，在 `PPU-benchmark` 仓根目录、同一个终端按顺序执行。
`mktemp` 创建新目录，不覆盖既有结果。默认先测 `gemm_fp8`，确认工具链后再测 attention。

```bash
set -euo pipefail
TRACE_ROOT=$(mktemp -d "$PWD/results-real-timeline-XXXXXX")
CASE=gemm_fp8
SUITE=smoke
mkdir -p "$TRACE_ROOT/env" "$TRACE_ROOT/asys" "$TRACE_ROOT/acu"

git rev-parse HEAD > "$TRACE_ROOT/env/benchmark-commit.txt"
git diff > "$TRACE_ROOT/env/benchmark-working-tree.patch"
command -v python3 asys acu ppu-smi > "$TRACE_ROOT/env/tools.txt"
asys --version > "$TRACE_ROOT/env/asys-version.txt" 2>&1
asys profile --help > "$TRACE_ROOT/env/asys-profile-help.txt" 2>&1
acu --version > "$TRACE_ROOT/env/acu-version.txt" 2>&1
acu --help > "$TRACE_ROOT/env/acu-help.txt" 2>&1
ppu-smi > "$TRACE_ROOT/env/ppu-smi-before.txt"
python3 - <<'PY' > "$TRACE_ROOT/env/python-device.txt"
import sys, torch, tilelang
print('python:', sys.version)
print('torch:', torch.__version__, torch.__file__)
print('tilelang:', getattr(tilelang, '__version__', 'unknown'), tilelang.__file__)
print('visible_devices:', torch.cuda.device_count())
print('device0:', torch.cuda.get_device_name(0))
print('properties0:', torch.cuda.get_device_properties(0))
PY
python3 deepseek_v41.py plan "$TRACE_ROOT/plan.json" \
  --suite "$SUITE" --cases "$CASE"
printf 'Results: %s\n' "$TRACE_ROOT"
```

若某版本不支持 `--version` 等选项，保存报错，按本机 `--help` 获取版本，再继续；不要静默跳过采集失败。
记录实际 SDK、firmware、驱动、TileLang 提交和卡的物理身份。`ppu-smi` 的一次快照不是整段运行锁频证明，
实际频率仍需机房监控或报告的同期时钟指标。未核实频率时保留微秒，不强行换算 cycles。

### 2.3 shape 与实现必须相同

先查看 `plan.json`，核对源码、shape、dtype、tiling、AIU 选项和 seed。
本套件源码/shape 来源见 [DeepSeek 同源测试说明](DEEPSEEK_V41.md)。这里不是整网八卡推理。
旧 HTML 的 15 个条目与当前套件不是逐项同名覆盖，例如历史 `aiu_on/off` 并非本脚本的 case 名称。
不能凭名字相似替换；未覆盖条目单独登记其源码和启动脚本。

## 3. 先采不带 profiler 的基线

```bash
python3 deepseek_v41.py case "$TRACE_ROOT/baseline" \
  --suite "$SUITE" --cases "$CASE" \
  --aiu default --seed 7 --warmup 20 \
  2>&1 | tee "$TRACE_ROOT/baseline.log"
```

确认 `baseline/result.json` 与正确性检查成功。目录还应包含 `request.json`、`device.json`、
`device.tir`、`kernel.ppu.cc`、`inputs.json`、`tensors.pt`，以及可获得的二进制材料。
没有成功基线时先解决编译/正确性问题，不能以 profiler 能生成文件替代正确性验收。

默认计时包含预热后 Graph 重复调用，以及清扫缓冲后的候选冷态测量；
具体口径见 [计时说明](DEEPSEEK_V41.md)。清扫不保证所有缓存清空。

## 4. 使用 Asight Systems 生成真实 kernel 时间线

### 4.1 采集命令

先在本机帮助中确认 `hggcProfilerApi`、`--capture-range-end stop` 与 `-s none` 可用。

```bash
asys profile \
  -t hggc \
  -s none \
  --capture-range hggcProfilerApi \
  --capture-range-end stop \
  -o "$TRACE_ROOT/asys/$CASE" \
  python3 deepseek_v41.py case "$TRACE_ROOT/asys/kernel" \
    --suite "$SUITE" --cases "$CASE" \
    --aiu default --seed 7 --warmup 20 --profile-one \
  2>&1 | tee "$TRACE_ROOT/asys/collect.log"
```

本仓 `--profile-one` 的顺序为：完成编译/校验/预热 → 同步 → `cudaProfilerStart()` →
调用一次目标算子 → 同步等待完成 → `cudaProfilerStop()`。若算子内部启动多个 kernel，
应保留这一次调用的所有 kernel，不能只留下最快的一个。

`--capture-range-end stop` 让采集停止后应用继续保存结果；`-s none` 关闭 CPU 采样。
该路径是预热后采集，**不是冷启动流水**。范围控制见
[官方 asys 文档](https://help.aliyun.com/zh/document_detail/2879849.html)。

### 4.2 打开报告与验收

1. 找到 `$TRACE_ROOT/asys/$CASE.asysrep`，保留原文件和采集日志。
2. 在内网 Windows/Mac 的 **Asight Systems GUI** 中打开，使用与报告版本兼容的 GUI。
3. 在 Timeline View 展开设备、Context、Stream、Kernels；某层只有一个实例时，GUI 可能省略该层。
4. 查看设备侧 kernel 条带，记录名称、start、end、duration、stream、grid/block（若版本提供）。
5. 验证范围只包括目标调用；JIT、输入初始化和预热不应混入。出现多个 kernel 时逐项解释。
6. 保存带时间刻度、图例和 kernel 名称的截图；另保留可导出的原始事件表。

不要用 CPU 上 launch API 的耗时作为 kernel 时长；同一 kernel 可能在多个汇总行重复展示，不能重复计数。
这里的 runtime memcpy 不等同于 kernel 内的 AIU global→TSM 搬运。
设备事件展示能力见 [PPU Activity](https://help.aliyun.com/zh/document_detail/2871811.html)。

若需要脚本化导出，先保存 `asys stats --help`，按本机支持的报告类型选取 **kernel trace/事件明细**。
汇总表中的平均时长不能恢复单次起止。不同版本导出选项可能不同，本文不预设固定 SQLite schema 或 JSON 开关。

## 5. 使用 Asight Compute 采内部统计与 PASM

### 5.1 单独运行 ACU

确认 `asys` 已结束，再执行：

```bash
acu \
  --clock-control none \
  --cache-control none \
  --profile-from-start off \
  --warp-sampling-interval 0 \
  --set=full \
  --target-processes all \
  -o "$TRACE_ROOT/acu/$CASE" \
  python3 deepseek_v41.py case "$TRACE_ROOT/acu/kernel" \
    --suite "$SUITE" --cases "$CASE" \
    --aiu default --seed 7 --warmup 20 --profile-one \
  2>&1 | tee "$TRACE_ROOT/acu/collect.log"

acu -i "$TRACE_ROOT/acu/$CASE.acurep" --page raw --csv \
  --csv-file "$TRACE_ROOT/acu/$CASE.csv" \
  2>&1 | tee "$TRACE_ROOT/acu/export.log"
```

按当前官方定义，sampling 参数 0 对应 128 cycles；不是逐周期，也不是同时记录所有 warp。
缓冲区溢出或版本不支持时，根据本机帮助改成 `auto` 或更大间隔，在记录中说明。
ACU 的指令统计和 Warp Sampling 为不同数据来源；某指标不支持时留空，不填零。
详见 [Warp Sampling 与指令统计](https://help.aliyun.com/zh/document_detail/3012044.html)。

`--clock-control none` 避免 profiler 主动改变频率；不证明运行频率固定为 1.3 GHz。
`--cache-control none` 也不证明所有缓存保持某种状态。ACU full 可能多次 replay；
不能把不同 pass 的统计拼成一次运行的逐周期事件序列。将正常计时和 profiler 耗时分别保存。

### 5.2 GUI 中需要查看和留档的内容

用 **Asight Compute GUI** 打开 `.acurep`：

| 页面/内容 | 记录内容 | 对 GTSim 的用途 |
| --- | --- | --- |
| Details / Launch 相关 section | kernel 名、grid/block、寄存器/线程、TSM/block、duration | 核对任务与驻留资源 |
| Source / PASM | 真实指令、warp/thread 执行次数、源码映射（若有） | 核对 TIR lowering 和运算/搬运数量 |
| Source Counters / Warp Stall Sampling | PC/指令附近的等待原因及样本数 | 找依赖、访存、barrier 等等待的候选位置 |
| Compute / Memory workload | Cube、VALU、SFU、TSM、KVD、L2、LLC、HBM 指标 | 核对吞吐、字节、命中与资源瓶颈 |

section 名称以本机版本为准。若没有 Source 行号，先保存 PASM；不要为获得行号直接开启会改变优化的 debug 编译。
如需源码映射，确认 SDK 的 line-info 选项，并重新登记编译产物和基线。
GUI 与导出能力见 [Asight Compute GUI](https://help.aliyun.com/zh/document_detail/3030030.html)。

## 6. 验证两次采集和基线是同一个工作负载

三个进程分别编译，需要实际比对，不能只根据 case 名认定相同：

```bash
python3 - "$TRACE_ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
r = Path(sys.argv[1])
dirs = [r/'baseline', r/'asys/kernel', r/'acu/kernel']
files = ['device.json', 'kernel.ppu.cc', 'inputs.json']
checks = {}
for name in files:
    hashes = [hashlib.sha256((d/name).read_bytes()).hexdigest() for d in dirs]
    checks[name] = {'hashes': hashes, 'equal': len(set(hashes)) == 1}
(r/'artifact-comparison.json').write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))
if not all(v['equal'] for v in checks.values()):
    raise SystemExit('Artifact mismatch: investigate before combining results')
PY
```

此外比较 `request.json/result.json` 中的 shape、dtype、AIU、seed、编译选项、校验与实际卡。
哈希不一致时保留报告，分析是序列化命名/路径差异还是代码差异，不直接删除字段强行“对齐”。
即使 TIR/生成源码相同，也不能保证机器码完全相同；精细配对还要核对实际二进制/PASM、寄存器与 spill。

在内网有 GTSim 时，使用上述同次编译的 device IR 重放；下面路径需要替换为内网实际路径：

```bash
GTSIM_REPO=/path/to/GTSim-ppu
mkdir -p "$TRACE_ROOT/sim"
python3 "$GTSIM_REPO/scripts/gtsim_tilelang.py" \
  "$TRACE_ROOT/baseline/device.json" \
  --inputs "$TRACE_ROOT/baseline/inputs.json" \
  --sim "$GTSIM_REPO/build/gtsim_ir" --jobs 4 \
  --dag "$TRACE_ROOT/sim/workload.dag" \
  --timeline "$TRACE_ROOT/sim/timeline.tsv" --timeline-blocks 0 \
  --residency "$TRACE_ROOT/sim/residency.tsv" \
  --report "$TRACE_ROOT/sim/report.json" \
  2>&1 | tee "$TRACE_ROOT/sim/replay.log"
```

`--timeline-blocks 0` 仅限制输出的 trace，不把真实 grid 缩成一个 block。
多 PrimFunc 必须选择真实 launch 顺序分别运行并按约定汇总，不能任意挑一个 kernel 比总时间。
不支持的 TIR 操作应报告失败，不通过删节点或替换实现来获得成功图。
本例默认硬件采集为预热后状态，GTSim 若冷启动，要明确列出差异，不能据此直接认证缓存参数。

## 7. 可选：资源利用率随时间变化的曲线

`asys` 支持 PPU metrics 采样；默认 1 kHz，即每 1 ms 一个窗口，公开示例 10 kHz 即每 100 µs。
这是 **metrics 曲线** 的粒度，不是 kernel 起止事件的精度。
短至数微秒的 kernel 内部阶段无法靠这种曲线分辨。
依据：[PPU Metrics 跟踪](https://help.aliyun.com/zh/document_detail/2871811.html)。

先查询本机支持情况：

```bash
asys profile --ppu-metrics-device help > "$TRACE_ROOT/env/metrics-devices.txt" 2>&1
asys profile --ppu-metrics-set help > "$TRACE_ROOT/env/metrics-sets.txt" 2>&1
asys profile --ppu-metrics-list help > "$TRACE_ROOT/env/metrics-list.txt" 2>&1
```

若已确认目标物理设备编号，可以在第 4 节命令中添加 `--ppu-metrics-device <编号>`、
本机支持的 `--ppu-metrics-set` 和 `--ppu-metrics-frequency`，使用新的输出目录。
不要直接复制 `all` 去采其他用户的卡。指标过多时按同一配置分组采集，报告各组不是同一次运行。

计数器被其他任务或监控占用时，请机房协调；不要自行停止公共监控/DCGM。
延长重复运行可以看稳态利用率，但不能将重复 kernel 的均值曲线冒充单次 kernel 的内部流水。

## 8. 想看 kernel 内 AIU/Cube/VALU 阶段：有限计时插桩

**本节是待实现方案，不是本仓已提供的可运行开关。** 必须先验证 SDK 支持的设备计时指令、
时钟域、编译器约束和 CU/warp 标识；不假定 NVIDIA 的 `clock64` 或特殊寄存器在 PPU 上完全等价。
如果内网 agent 无法确认这些条件，保留为待 SDK 支持，不凭猜测生成时间戳。

### 8.1 最小实施范围

1. 保留无插桩基线，另建 instrumented 变体；数学计算、tiling、grid/block 和原有同步保持一致。
2. 从一个 block、少数 producer/consumer warp、少量 K 迭代开始采集；每个目标 warp 只让一个 lane 记录。
3. host 预分配 trace buffer，以 `(block, warp, iteration, event)` 固定索引写入，避免全局原子计数争用。
4. trace buffer 单独输出，kernel 后由 host 读取，不把 host 读取计入 kernel 阶段时间。
5. 检查 PASM 中时间戳是否保留在目标位置、位宽和读指令顺序；记录插桩带来的寄存器/TSM/spill 变化。

### 8.2 应该记录什么事件

| 事件标签建议 | 放置位置 | 正确含义 |
| --- | --- | --- |
| `copy_issue_before/after` | 原有异步复制发射代码前后 | 发射代码包围区间，不是搬运完成时间 |
| `copy_wait_before/after` | 原有等待原语前后 | 等待阶段；返回表示该等待覆盖的复制已完成 |
| `compute_issue_before/after` | 原有计算发射序列前后 | 发射阶段；异步计算不能据此认定全部完成 |
| `compute_ready_observed` | 原有消费依赖或完成等待之后 | 已观察到计算结果可用的边界 |
| `barrier_before/after` | 原有 block/warp 同步前后 | 同步包围区间，包含到达不齐的影响 |
| `store_issue_before/after` | 原有输出 store 前后 | 发射阶段，不保证数据已经到达 HBM |

不要为了“方便计时”在每个 MMA 或 copy 后增加同步，那会破坏本来要观察的重叠。
时间戳本身也不自动构成前后运算的完成屏障。应利用原有等待/依赖，不能改成完全串行实现。

示意流程，仅描述插桩位置：

```text
producer warp: timestamp → 原有 copy 发射 → timestamp → 后续原有逻辑
consumer warp: timestamp → 原有 wait → timestamp → 原有计算/消费
```

例如 copy 在 t0 发射、consumer 在 t1 返回 wait，只能说明相关数据最晚在 t1 已满足等待条件；
不能把 `[t0,t1]` 整段涂成“AIU 持续忙碌”，其中可能包含排队、早已完成但消费者晚到等时间。

### 8.3 时钟和扰动验证

- 先测相邻时间戳读取的开销和分辨率，确认计数器宽度、回绕及是否随核心频率变化。
- 未确认跨 CU 同步时，每个 CU/block 只画自己的相对时间；不得把各 block 起点都置零后宣称真实全局重叠。
- 同一 CU 内不同 warp 的时钟可比性也需 SDK 语义支持。无法映射到 asys 时钟域时，两张图分开展示。
- 对比有/无插桩的正确性、kernel 时间分布、寄存器和 spill。两者差值及比例必须在图旁标注。
- 不通过简单减去“每条 timestamp 固定耗时”恢复所谓原始流水，插桩可能改变调度和驻留。
- 先少量点，再逐步增加点数；若行为或驻留明显变化，降低采样密度，不能把该变体视为原始 kernel 的直接证据。

## 9. 向 PPU SDK 团队确认完整硬件 trace 能力

可以直接提交以下问题：

> 我们需要对 PPU 1.5 的单个 kernel 采集 warp 级指令/异步搬运时间线，用于性能模型校准。
> 当前工具为 asys/acu。是否另有 instruction trace、thread trace 或执行流水跟踪工具？
> 请提供支持的芯片/SDK/firmware 版本、采集命令、权限和事件格式。
> 是否包含 kernel launch ID、CU、CTA、warp、PC、事件类型及时间戳？时间戳对应发射、完成还是抽样？
> 能否识别 AIU 发射与完成、MMA 结果可用、barrier/wait？是否有跨 CU 同步时钟？
> 有无丢事件标记、采集窗口限制、buffer 溢出处理、采集开销和并发限制？是否支持导出明细？

即使提供 instruction trace，也要核实是否只有发射事件。没有完成事件时，不能依据静态 latency
补出“实测完成时间”；那是模型推断，须单独标注。

## 10. 如何画成离线 HTML

### 10.1 保留事件语义

若内网 agent 进行后处理，可统一使用下面的数据格式。它是建议格式，不是已实现的导出器：

```text
run_id,source,clock_domain,device,launch_id,cu,block,warp,
event_name,event_kind,start,end,time_unit,pc,notes
```

- `source` 使用 `asys_event`、`device_instrumentation`、`hardware_trace` 或 `gtsim_model`。
- 指标曲线另存 `window_start/window_end/metric/value/unit`，ACU 汇总统计另表保存，不伪造起止时间。
- 缺失的 CU/warp/PC 留空，不用 kernel 名猜测其分配。
- `event_kind` 区分 kernel interval、issue marker、wait interval、completion observation。
- 设备指令的两个边界未确认时只画标记点或明确的观察窗口，不填成完整 FU 占用条带。

### 10.2 推荐图布局

1. 总览：真实 kernel 时间、GTSim 时间、相同输入证明、频率与冷热状态、插桩扰动。
2. 实测 kernel/stream 时间线：来自 asys 的事件，统一时间轴。
3. 实测内部阶段图：仅当第 8 或第 9 节确实拿到数据时展示，并标注时钟域和事件含义。
4. ACU 指标与 PASM：计算/访存量、执行次数、stall 统计，不画成逐操作时序。
5. GTSim 流水：明确标记“模拟”，保留 node ID、CU/warp、issue/read/end；与实测分面显示。

图内嵌数据和脚本，不依赖外部 CDN，不加载外网资源；所有数据与 HTML 都留在内网。
没有内部事件时页面直接注明“本轮仅采到 kernel 级时间线”，不要用 GTSim 条带填充实测面板。
原始 `.asysrep/.acurep` 与事件表必须一同归档，仅保存截图不能支撑后续重新分析。

## 11. 最终交付与判定

建议内网结果目录包含：

```text
results-real-timeline-XXXXXX/
  env/                         # 版本、帮助、卡身份和环境
  plan.json
  baseline/                    # 正常计时、同次编译产物和实际输入
  asys/                        # .asysrep、事件明细、截图、采集日志
  acu/                         # .acurep、CSV、PASM、采集日志
  artifact-comparison.json
  sim/                         # 可选：同源 GTSim DAG/trace/report
  instrumentation/             # 可选：插桩补丁、PASM、阶段事件和扰动结果
  comparison.md                # 结论、缺失项、下一步
  timeline.html                # 可选后处理；严格区分实测/采样/模拟
```

`comparison.md` 必须回答：

1. 本次实际得到 kernel 级、阶段级还是指令级数据？不要只写“流水图成功”。
2. 同源/同 shape/同编译设置是否核对？机器码和寄存器是否核对？
3. kernel 数、grid/block、时间与 GTSim 有什么差异？热态差异是否已注明？
4. Cube/VALU/SFU/搬运的指令和字节计数是否支持模型？缺失指标是什么？
5. 如有阶段图，哪些重叠有直接事件证据，哪些只有推断，哪些暂时无法判断？
6. 是否有 profiler replay、采样丢失、时钟域不明、插桩改变寄存器或 spill？

第一轮先完成一个 `gemm_fp8`。成功后用新目录依次执行 `sparse_window`、`mhc_sinkhorn`，
再扩展到原图的其余匹配 case。不能通过把模型形状换成更小的可运行形状来声称完成同源配对。

## 12. 常见失败及处理

| 现象 | 处理 |
| --- | --- |
| 没有 asys/acu 或选项不支持 | 留存工具版本/帮助，使用机房兼容 SDK；不自行全局安装或换驱动 |
| 没有捕获到 kernel | 检查 Start/Stop 是否执行、目标进程、hggcProfilerApi 支持、运行是否提前失败 |
| profile 后没写 result.json | 检查是否用了会终止程序的 capture-range-end；采用支持的 stop 行为 |
| counter busy / permission denied | 请机房协调权限/占用，不关闭其他用户任务和公共监控 |
| ACU 有 PASM，但没有逐指令时间条 | 正常能力边界，转向阶段插桩或厂商硬件 trace |
| 极短 kernel 的 warp samples 很少 | 报告样本不足；增加独立采集次数可改善统计，不等于完整 trace |
| asys metrics 看不到短阶段 | 采样窗口过粗；不能靠插值生成不存在的高精度数据 |
| 同源哈希不同或编译失败 | 先排查版本/输入/编译，不能换实现后继续标成同源结果 |
| 原生 store 结束后仍有 HBM 活动 | kernel 完成/缓存接收/最终 HBM 回写可能是不同事件，按工具语义登记，不擅自合并 |

完整操作只依赖已有容器、已授权设备与内网 GUI；原始数据不需要传出内网。
