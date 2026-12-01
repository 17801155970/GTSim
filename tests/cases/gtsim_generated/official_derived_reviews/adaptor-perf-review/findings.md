# Adaptor 构图性能排查与建议（2026-11-30）

检查对象：`E:\ppu\GTSim-ppu`，HEAD `bc352cd` 加当时未提交的 Bind 修复。
分析使用 `snapshot/` 下的脚本副本，不改动正在修复的仓库代码。

## 结论与测量口径

主要瓶颈是逐 CTA 重复解释和计算访问几何、生成依赖图；DSL 文本输出不是当前首要瓶颈。
当前仓库已经有区间依赖、lane 分组、整数表达式编译与有界多进程构图，不能把这些当作尚未实现的新方案。

本轮 Windows Python 3.14.0a5，使用官方完整形状中的 CTA 0，开启寄存器估算。
以下单次无 profiler 测量不能外推为整核运行时间：

| 输入 | 节点/CTA | 构图 | DSL 序列化 | pickle / unpickle |
| --- | ---: | ---: | ---: | ---: |
| MHA BHSD | 8,390 | 2.147 s | 0.089 s | 0.038 / 0.049 s |
| mHC post | 3,547 | 1.071 s | 0.027 s | 0.015 / 0.018 s |

对应 `mha-baseline.json` / `mhc-baseline.json`。进程间传输还包含 IPC 排队和复制，这里仅测对象编解码。
性能剖析见 `mha-profile.profile.txt` / `mhc-profile.profile.txt`；profiler 自身会增加耗时，
其累计时间存在父子调用重叠，不能把各行占比直接相加。

MHA 的热点为 `Block.vector`、`Block.local`、`fragment_offsets`、寄存器依赖更新。
mHC post 同样主要消耗在 `vector` 与 `local`；不能只优化矩阵 intrinsic。
`vector` 反复读取 buffer 的 shape/stride/dtype 并创建逐 lane 地址；`local` 反复创建相同 Span。

已存在的完整 mHC post 报告（本轮未重新运行）为 4,096 CTA、14,528,512 节点，`--jobs 16`：
构图及序列化 767.77 s，原生进程 329.96 s，总计 1,098.32 s。
证据：`E:\ppu\speed-validation\full-comparison.json`。原生时间包括文本解析、初始化、模拟和输出，
不能将 329.96 s 全部归于周期调度。

## 已验证可行的第一步：复用不变的访问几何

MHA CTA 0 的 `mha-census.json` 显示：

- `local` 调用 14,720 次，包含 allocation/边界、dtype、lane、地址及长度的几何组合只有 216 种。
- 片段地址调用 1,088 次，去除诊断说明后的几何组合只有 160 种。
- 现有 `fragment_offsets` LRU：0 hits / 1,088 misses；缓存键包含 block、warp、IR 位置的诊断文本，
  加上容量限制，使这个样本里同一几何的重复计算没有被复用。

隔离原型 `probe_geometry_cache.py` 只做两件事：
1. 在单个 Block 内有界缓存不可变的局部访问 Span，键包括实际 allocation 边界、地址、dtype、长度和 lane。
2. 分离片段地址几何的缓存键和报错上下文；失败时仍用原上下文进行校验和报告。

各 3 次交替 A/B 测量，构图时间中位数如下：

| 输入 CTA 0 | 原实现 | 隔离原型 | 构图耗时降低 |
| --- | ---: | ---: | ---: |
| MHA BHSD | 2.029 s | 1.522 s | 约 25% |
| mHC post | 0.816 s | 0.595 s | 约 27% |

两例的 DSL SHA256 分别逐次一致，寄存器峰值也分别保持 544 / 212 B/thread。
这只是可行性实验，没有完成泛用性验收，也没有声称整核加速同样比例；代码未合入仓库。
生产实现应把纯几何与状态更新明确分开，不缓存当前 writer/readers、节点 ID、动态数据值或依赖集合。
进一步应预解析 buffer 描述；仅在能证明不依赖可变环境时缓存实际 shape/stride，否则只复用求值计划。

## 建议执行顺序

### 1. 架构参数扫描时复用完整 DAG

对相同编译产物，修改 FU 吞吐、结果延迟、缓存容量/带宽、CU 数等运行期硬件参数，
无需重新解释同一份 device TIR。当前 CLI 已支持 `--dag` 保存及原生读取，不必等待新功能。
在 Linux/WSL 中：

```sh
# 首次：构图、保存并运行；按负载需要补 --inputs / --kernel / --backend-report。
python3 scripts/gtsim_tilelang.py device.json.gz --sim build/gtsim_ir \
  --jobs 4 --dag workload.dag --report first.json

# 同一工作负载后续修改运行期 profile：跳过 Python 构图。
GTSIM_CONFIG_DIR=/path/to/configs build/gtsim_ir < workload.dag > run.log
```

`configs` 下需有 `ppu15/device.cfg`。当前原生重放不自动生成 adaptor 的 JSON manifest，
正式批量扫描应封装 runner，记录 DAG SHA256、profile SHA256、二进制 SHA256、运行结果和耗时。
缓存身份必须包含 TIR、所选 kernel、编译参数/tiling、整数输入、adaptor 全部模块版本、
DSL 版本、寄存器策略/override 与 backend spill 报告等。
如果硬件变化导致重编译、tiling/指令选择/spill 改变，必须重新构图，不能复用旧输入。

### 2. 优先合入纯几何复用及静态解析优化

从以上已测热点入手，保留边界检查和动态分支语义。共享编译表达式计划可以后续考虑，
但必须绑定不可变 IR 的生命周期；不能因重用 Python 对象地址而复用已变更 IR 的计划。
这一步保持完整节点展开，容易用 DSL 哈希、寄存器峰值和完整输出做严格差分验证。

### 3. 大规模结构优化：参数化 CTA 模板

现在每个 CTA 都重新解释 TIR、分析局部依赖，最后输出结构近似的节点集合。
建议在冻结 IR 后先生成通用构图计划，进一步对可证明结构相同的 CTA 复用节点/依赖模板，
按 block 坐标代入真实地址、重定位节点 ID 和边，而不是重新做完整依赖分析。

必须保留全部 CTA 的独立调度、实际访存地址、缓存命中、寄存器/TSM 占用、NoC 竞争和原子操作。
这不是用单 block 模拟时间乘以 block 数。
复用条件需证明分支、循环次数、lane mask、相对地址别名关系和资源需求一致；
边界块、非整除 shape、不同地址别名模式、输入索引决定的路径等应生成不同变体或走原构图路径。
不能仅比较节点数/op 数，也不能只抽样两个 block 相同就据此复用整个 grid。

### 4. 构图后再减少 IPC、文本解析与全量对象成本

先增加原生的 load/initialize/simulate/output 分段计时，区别解析慢还是模拟慢。
候选包括由 worker 产出紧凑有序数据块、二进制 DSL、C++ 批量实例化模板；
数千万节点场景再考虑只为驻留/待入驻 CTA 实例化运行状态。
按需实例化还需保持原有全局寄存器预算、跨 CTA 缓存状态/atomic 互斥及输出完整性，属于较大的后续改动。
已有多进程窗口不能无限扩张；用同一机器固定输入比较 jobs=1/2/4/8 等，记录峰值内存与 CPU 配额，
不要在共享服务器上默认占满所有核。

## 验收边界

先补纯几何缓存差分测试：不同 dtype、FP4 打包、局部/共享别名、不同 allocation 边界、
分歧 lane、绑定快照与动态索引；对合法输入比较 DAG 和峰值，对非法输入比较是否仍正确拒绝。
覆盖矩阵、向量、reduce、搬运和同步，检查 block 0、非零 block、尾块；最后跑完整回归及代表性完整 grid。
模板/二进制输出若改变表示，改为对规范化节点属性/依赖与完整模拟结果做等价验证。
所有吞吐改善均报告宿主机 wall time，不能混淆为预测的 PPU 执行周期改变。

本轮没有改动 GTSim 仓库，也没有运行新的完整 grid 性能实验。采样脚本、剖析和原型都保存在本目录。
