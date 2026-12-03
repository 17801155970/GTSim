# PPU 1.7：49 个 TileLang 用例扩展寻优

继续使用既有 49 个 TileLang 用例及 PPU 1.7 参数。优化方法来自 `tuning_tile_1203`，每项候选按 `skills/gtsim-ppu15-tune` 和 `skills/gtsim-tile-audit` 冻结、检查、完整网格回放及独立复核。本目录与暂停的上一轮分开保存。

## 固定项与来源

- 用例：22 GEMM、9 Attention、16 量化/QDQ、2 Sinkhorn，共 49 项。工厂、shape、静态参数及整数输入在 `inputs/<case>/`。原始源码在 `source/`。
- 方法版本：`17801155970/GTSim@82bd357827866b59e47a24268823fbdc1ae88b8e`，副本在 `upstream_methods/`。本轮将其中的优化改成适配这 49 项的脚本，不直接套用实验中的固定 shape。
- GTSim 引擎：`engine/`。已比较最新方法分支，相关引擎文件与 `e6a53c6` 相同；文件哈希在 `freeze.json`。该文件也保留原始冻结时的仓库提交，本轮方法及仓库版本另见 `provenance.json`。
- 配置：`profile/device.cfg`，SHA256 `03feb8bb40b88386e1119ef8b6565d1f9ec929677eb9f95210a148ce3383c78a`。全程固定容量、峰值、带宽、延迟、频率及拓扑。
- PPU 1.7 没有提供的新参数沿用 1.5；本轮不改这些假设。BF16 Cube 仍沿用现有配置的 1.5 数值。
- 所有计时为完整 grid、冷缓存起点、不包含主机 launch 开销。CTA 局部图仅作解释，不拿局部时间代替完整算子耗时。
- 原调度基线复用上一轮**完整实际回放**的回执：核对 profile、引擎、原 DSL、原生缓存库和工作量哈希；不是用历史页面数字冒充本轮仿真。复制到 `runs/<case>/candidates/baseline/`，`reused_from` 保留来源。最终选中的方案另做独立冷启动回放。

## 候选范围

| 入口 | 候选 | 检查 |
|---|---|---|
| `run_expanded.py` | 保留旧轮较好的 CTA 顺序；async 路径；独立向量行打包 4/16/64；direct-copy；两种组合 | 完整输出域和唯一写者、工作量及地址不变、RAW/WAR/WAW、拷贝中间值生命周期、容量保留 |
| `combine_panels.py` | 对此前 CTA 顺序优化收益至少 1% 的 5 个 GEMM，将该顺序与本轮最佳源码分块组合 | 输出唯一写者、顺序双射、算术/地址保持、完整执行键包含 CTA 顺序、赢家独立复跑 |
| `run_sources.py` | GEMM 的 BN=64/256、流水阶段数=4；Attention 每 CTA 32/16 heads | 从原工厂修改分块后重新导出双层 IR，再由前端生成 DSL；完整输出覆盖、GEMM 2MNK、数值重建、实际 gather 线程覆盖 |

通用候选只在证明适用时转换；不适用或与已测方案相同的项单独记录。direct-copy 只消去符合条件的中间 TSM 拷贝，未擅自减少声明容量。async 是 DSL 中 global→TSM 的 L2 服务路径候选，保留原始完成依赖；尚未生成匹配的实卡 AIU 源码。它不是更改硬件带宽或忽略上游访存。

源码候选保留原始算术、K 分组次序、dtype 和舍入位置。导出使用当前可用的 `ppu_15` 编译目标；计时使用固定的 1.7 profile。不是声称已经拿到 1.7 编译器或实卡。

## 检查证据及边界

- `audit.json`：完整 grid 的输出覆盖、唯一写者、容量和结构检查，GEMM 独立核对 2MNK。
- `transformation-proof.json.gz`：DSL 变换的独立性、依赖和拷贝检查。此类候选不改变算术，结构证据不宣称为整核数值执行。
- `numeric.json`：源码分块的 CPU 数值重建。GEMM 取首/中/末 M 行，覆盖全部 N 和 K 分组；Attention 每 batch 取首/中/末 query，加重复索引、无效索引和全无效行，保留在线 softmax 和 BF16 概率舍入。检查 BF16 输出精确一致。它是有明确覆盖范围的数值证据，不是实卡整核验证。
- `gather-lowering-check.json`：对实际 device TIR 枚举参与线程的 gather 写地址，使用不同地址标签，核对完整 64×512 tile 的唯一写者和物理布局，以及首次 MMA 前的无条件共享内存屏障。用于查证编译器线程条件/同步警告，不能只因导出成功便接受。
- `result.json`、`report.json`、`trace.json.gz`：每个候选的状态、完整网格耗时及服务区间。失败、变慢、无变化都保留。
- 每项最终赢家必须在独立回放中时间一致。重新分块后的 CTA 数可能变化，服务图区分两图各自的典型 CTA 和末编号 CTA。
- shape 相同的 gate/up 等用例可能生成相同执行 DSL。只有完整执行字段、地址、依赖、配置和缓存库哈希均匹配时才复用候选回执；仅排除运行时不读取的顶层 `analysis` 元数据。`reuse-proof.json` 保留原回执位置和哈希，目标用例仍独立做结构/数值检查及赢家复跑。`host-reuse-check.json` 已用三对分别实际运行的候选验证该等价判断和时间一致性。

## 运行

使用现有 `/home/wch/work/ppu/experiment-env.sh` 配置的 TileLang 环境。不安装或修改公共服务器的全局环境，所有结果写在 `/home/wch/work/ppu/ppu17-expanded-20261203`。

```bash
. /home/wch/work/ppu/experiment-env.sh
cd /home/wch/work/ppu/ppu17-expanded-20261203
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" run_expanded.py --workers 6 --resume
"$PY" run_sources.py --workers 3 --resume
"$PY" combine_panels.py
"$PY" finalize.py
```

两个队列可同时运行。主队列六个通用候选任务，源码队列三个任务（每个 GEMM 最多两个候选子进程）；`assist_queue.py` 另以四个进程处理非 Attention 用例，`assist_sources.py` 正向/反向各以两个进程推进 GEMM 源码候选，均共享每用例文件锁。Attention 的 host 构图可复用原始输入分域边界，八个进程重新编译候选叶节点（较早启动的任务仍使用两个进程）；未复用旧 DSL 或旧计时。`host-check/result.json` 记录该策略与原始编译结果逐叶一致的独立验证。这只改变服务器上的作业并行，不改变模拟中的 CTA 并行。`--resume` 跳过已有回执，不覆盖已拒绝候选。需要改变候选时应使用新名称/目录，保留旧失败证据。

单用例入口：

```bash
"$PY" run_expanded.py --case quant_hidden_t32 --resume
"$PY" run_sources.py --case expert_up_t32 --resume
```

报告必须区分“已完成搜索”和“仍在运行”。原始报告与之前的 1.5/1.7 性能对照不被这轮结果覆盖。

最后的组合轮仅覆盖 `index_q_t256`、`expert_down_t256`、`shared_down_t256`、`q_b_t256`、`o_b_t256`，每项只尝试一个已验证的 CTA panel，不继续扩大搜索。`assist_combinations.py o_b_t256 shared_down_t256` 可用独立进程推进已就绪的组合项，与主队列共享用例锁；已完成项不会重复计算。`parallel_combination.py q_b_t256` 将最后组合的计时和独立复跑放在两个进程并行执行；两份完整冷启动回执逐项比较后，`combine_panels.py` 才可把该复跑接入赢家证据。这只调整主机任务顺序。所有队列与组合轮结束后运行 `finalize.py`，核对冻结文件和 49 个赢家，生成 SHA-256 归档清单。

## 本轮修复记录

源码候选并发时曾竞争同一个临时状态文件；现已改为唯一临时文件原子替换和候选独立状态路径。这只修复主机侧写回，未修改仿真引擎。中断任务从已有有效回执继续。

DSL 校验发现早期 direct-copy 生成器合并前驱时未去重，8 个 `both` 候选被 `duplicate dependency event` 拒绝。已增加通用的依赖事件规范化，不删除不同条件的依赖。`transforms_v1.py` 保留旧生成器，原失败目录不改；`repair_candidates.py` 将修复后候选保存为 `both-r2`。初次补跑 7 项全部通过，未替代其既有 `both+pack16` 赢家。

从最终报告复现单个赢家（不重新寻优）：

```bash
"$PY" replay_best.py quant_hidden_t32 --validate-only
"$PY" replay_best.py quant_hidden_t32 --output replays/quant_hidden_t32-check
```

本机原生库为 Linux aarch64。迁移环境时可重新编译 `g++ -O3 -std=c++17 -fPIC -shared engine/region_cache.cpp -o engine/scripts/gtsim_region_cache.so`；库文件哈希会不同，需保留新的回执并重新核对时间，不能冒用原二进制的哈希。
