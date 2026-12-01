# example_mha_fwd_bhsd

**Shape：B=1, H=32, Q=256, KV=256, D=64, causal=false**  
状态：完整仿真

源码来自阿里 TileLang 公开用例；本目录保留实际导出参数（compile.json）及其 TIR。

## 文件

- TileLang 源码：[example_mha_fwd_bhsd.py](source/example_mha_fwd_bhsd.py)。
- `ir/`：导出的编译产物；`.json.gz` 是序列化 TIR，不是手写 DAG。
- `inputs/`：本用例的标量/整数张量输入。
- `configs/`：各 kernel 使用的历史硬件参数。
- `results/`：各 kernel 的报告、可用流水与日志。
- `case.json`：将以上文件关联起来的机器可读清单，所有路径相对本目录。

## 查看结果

历史仿真耗时：22.803077 µs。 公开实测耗时：10.892615 µs。

| Kernel | 状态 | 编译产物 | 输入 | 结果 | 流水 |
|---|---|---|---|---|---|
| mha_bhsd | passed | [TIR](ir/mha_bhsd.json.gz) | [输入](inputs/mha_bhsd.json) | [报告](results/mha_bhsd/report.json) | [流水](results/mha_bhsd/timeline.tsv.gz) |

完整 grid 参与仿真。 本次仅将 LLC 并发上限由 1024 放宽至 1,000,000（也放宽原子操作槽位），其余模型参数不变；采用通过一致性验证的隔离加速副本。100 万是敏感性实验值，不是实测硬件容量。

流水为 gzip 压缩 TSV，解压后查看。公开 CI 图通常只记录 CTA 0，报告里的耗时是完整 grid；历史 DeepSeek 流水范围以报告为准。缺失/失败子核没有被补造结果。

## 复跑

在本目录执行：

```text
python run.py
python run.py --sim /absolute/path/to/build/gtsim_ir --execute
python run.py --build-only --execute
```

第一条只显示计划。默认从本目录 `ir/` 的已导出 TIR 开始，经当前 adaptor 构图并运行；**不会重新编译 source/ 下的 TileLang 源码**。完整源码编译需要匹配的 PPU TileLang 环境，本次目录整理没有重新执行 SDK 编译或完整仿真。输出写到仓库 `build/case-runs/`，不会覆盖归档；可用 `--output` 指定新目录。
