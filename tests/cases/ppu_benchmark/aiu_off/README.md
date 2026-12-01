# aiu_off

**Shape：(M,N,K) = (128,64,96)**  
状态：passed

保留历史 AIU fixture 及其结果。source/paired.py 是关联的内网 paired 测试源码，但尚未证明它能重新导出逐字节相同的历史 TIR（函数名也不同）；不能声称当前目录已完成源码到该 TIR 的同产物验证。

## 文件

- TileLang 源码：[paired.py](source/paired.py)。
- `ir/`：导出的编译产物；`.json.gz` 是序列化 TIR，不是手写 DAG。
- `inputs/`：本用例的标量/整数张量输入。
- `configs/`：各 kernel 使用的历史硬件参数。
- `results/`：各 kernel 的报告、可用流水与日志。
- `case.json`：将以上文件关联起来的机器可读清单，所有路径相对本目录。

## 查看结果

历史仿真耗时：6.647692 µs。 没有可配对的实测耗时。

| Kernel | 状态 | 编译产物 | 输入 | 结果 | 流水 |
|---|---|---|---|---|---|
| aiu_off | passed | [TIR](ir/aiu_off.json.gz) | [输入](inputs/aiu_off.json) | [报告](results/aiu_off/report.json) | [流水](results/aiu_off/timeline.tsv.gz) |

保留历史 AIU fixture 及其结果。source/paired.py 是关联的内网 paired 测试源码，但尚未证明它能重新导出逐字节相同的历史 TIR（函数名也不同）；不能声称当前目录已完成源码到该 TIR 的同产物验证。

流水为 gzip 压缩 TSV，解压后查看。公开 CI 图通常只记录 CTA 0，报告里的耗时是完整 grid；历史 DeepSeek 流水范围以报告为准。缺失/失败子核没有被补造结果。

## 复跑

在本目录执行：

```text
python run.py
python run.py --sim /absolute/path/to/build/gtsim_ir --execute
python run.py --build-only --execute
```

第一条只显示计划。默认从本目录 `ir/` 的已导出 TIR 开始，经当前 adaptor 构图并运行；**不会重新编译 source/ 下的 TileLang 源码**。完整源码编译需要匹配的 PPU TileLang 环境，本次目录整理没有重新执行 SDK 编译或完整仿真。输出写到仓库 `build/case-runs/`，不会覆盖归档；可用 `--output` 指定新目录。
