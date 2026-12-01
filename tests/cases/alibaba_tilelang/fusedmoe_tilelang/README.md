# example_fusedmoe_tilelang

**Shape：tokens=1024, hidden=1024, expert=256, experts=8, topk=4**  
状态：缺少完整结果

源码来自阿里 TileLang 公开用例；本目录保留实际导出参数（compile.json）及其 TIR。

## 文件

- TileLang 源码：[example_fusedmoe_tilelang.py](source/example_fusedmoe_tilelang.py)。
- `ir/`：导出的编译产物；`.json.gz` 是序列化 TIR，不是手写 DAG。
- `inputs/`：本用例的标量/整数张量输入。
- `configs/`：各 kernel 使用的历史硬件参数。
- `results/`：各 kernel 的报告、可用流水与日志。
- `case.json`：将以上文件关联起来的机器可读清单，所有路径相对本目录。

## 查看结果

没有完整端到端仿真耗时。 公开实测耗时：175.633163 µs。

| Kernel | 状态 | 编译产物 | 输入 | 结果 | 流水 |
|---|---|---|---|---|---|
| moe_part0 | failed | [TIR](ir/moe_part0.json.gz) | [输入](inputs/moe_part0.json) | [报告](results/moe_part0/report.json) | 未生成 |
| moe_part1 | failed | [TIR](ir/moe_part1.json.gz) | [输入](inputs/moe_part1.json) | [报告](results/moe_part1/report.json) | 未生成 |

缺少实测路由数组 group_sizes、group_offset、group_padded_offsets、group_idx_for_bx，无法复现相同访存和任务划分。未用人工路由替代。

流水为 gzip 压缩 TSV，解压后查看。公开 CI 图通常只记录 CTA 0，报告里的耗时是完整 grid；历史 DeepSeek 流水范围以报告为准。缺失/失败子核没有被补造结果。

## 复跑

在本目录执行：

```text
python run.py
python run.py --sim /absolute/path/to/build/gtsim_ir --execute
python run.py --build-only --execute
```

第一条只显示计划。默认从本目录 `ir/` 的已导出 TIR 开始，经当前 adaptor 构图并运行；**不会重新编译 source/ 下的 TileLang 源码**。完整源码编译需要匹配的 PPU TileLang 环境，本次目录整理没有重新执行 SDK 编译或完整仿真。输出写到仓库 `build/case-runs/`，不会覆盖归档；可用 `--output` 指定新目录。

以下未完成子核没有归档硬件配置：moe_part0, moe_part1。实际复跑时请通过 `--config-dir` 指定配置。

源码导入所需的 [PyTorch 参考实现](source/example_fusedmoe_torch.py) 已从同一上游提交补齐；下载地址和哈希记在 case.json 的 supplemental_sources 中。这没有解决 MoE 仿真缺少实际路由数组的问题。
