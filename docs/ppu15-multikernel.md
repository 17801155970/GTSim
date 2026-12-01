# PPU 1.5 多算子误差验证

基线提交 ffe1ad9。测试范围为两种 attention 布局与一个双子核 mHC pre，均取相同 shape 的公开硬件实测。对照采用归档 LLC inflight=1,000,000 的实验环境，核心频率为 1300 MHz。历史硬件结果没有重复采样方差。

| 指标 | 原始 | 保留第一轮 fast-math 除法 | 加入第二轮 full 除法场景 |
|---|---:|---:|---:|
| 三例等权 MAPE | 46.2394% | 33.0466% | 32.9930% |
| 按硬件耗时加权 WAPE | 7.9614% | 6.4672% | 6.3212% |
| BHSD 时延（周期） | 29644 | 25985 | 25985 |
| BSHD 时延（周期） | 67575 | 60142 | 60142 |
| mHC pre 时延（周期） | 704247 | 704247 | 703163 |

mHC pre 的 GEMM 子核在各实验均采用归档的 511091 周期；对融合子核完整重放 2048 个 CTA、2453504 个节点，基线得到 193156 周期，候选为 192072 周期。依照原报告的逐核冷启动串行求和，整例实测 518.53896 µs，预测从 541.72846 降至 540.89462 µs。两种 attention 上仍使用上一轮显式选择的近似除法场景。

第二轮只对融合子核实验配置增加 FP32 div 精确类型匹配。16 来自仓库 SIMT 微基准 div.full.f32 的 15.9629 元素/CU/周期，取整数；仅改变吞吐。源码中既有常量除法也有数据相关除法，同一配置覆盖全部 FP32 div 仍是近似。目标子核尚缺 PASM。不能据此认定真实后端选择了 full 模式；确认前请显式选择场景。相对比较只保证此处列出的用例组合。该结果用于筛选模型，独立硬件留出集仍待采集。

## 未采用的候选

- TSM 端口延迟 30→24 使 32 lane、步长 17 的指针追踪模拟间隔从 37 变为 31 周期，接近归档微基准。但三例 WAPE 升到 6.6139%，mHC pre 单项退化。折中取 27 周期时 WAPE 为 6.6697%。
- command 级拷贝合并对三例均无影响。
- 对两份 fast-math attention TIR 的直接 FP32 乘加表达式试做 FMA 收缩，BHSD 少 6 周期，BSHD 多 83 周期，三例 WAPE 为 6.4776%。

## 复现

从源码根目录运行下列命令；输出目录须为新目录。总表包含 DAG 哈希、实际退休校验、每例耗时与误差。脚本要求 MAPE、WAPE 同时下降，且单项绝对相对误差没有增加。被拒绝的 TSM 配置可通过 --candidate tsm24 或 tsm27 复查，预期退出码是 1。

    python scripts/compare_ppu15_tsm.py --sim ./build/gtsim_ir --output ./build/full-div-comparison --candidate div-full --jobs 8

[微基准原始 CSV](../tests/cases/_archive/bm_public/reference_snapshot/SIMT_BM-main/results/benchmarks_20260924_153743/result_20260924_153743.csv) · [mHC pre 用例与硬件来源](../tests/cases/alibaba_tilelang/mhc_pre/case.json) · [第一轮实验](ppu15-fp32-div.md)
