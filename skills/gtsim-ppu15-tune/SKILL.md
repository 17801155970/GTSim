---
name: gtsim-ppu15-tune
description: 在固定 PPU1.5 basic 模型和算子契约下，根据 tile 资源竞争选择并回放 GTSim DSL 调度候选。
---

先按同目录的 ../gtsim-tile-audit/SKILL.md 提取基线。保存输入、profile 哈希、Git 提交和完整子核列表。在新目录生成候选，使用同一冷缓存起点、完整 grid、输入与频率，比较报告的 microseconds 和 cycles。

依据 docs/tile-basic-model.md、configs/ppu15/device.cfg 和报告 effective_parameters 定位限制。区分全片 HBM/LLC、每 CE 的 L2 和方向带宽、每 CU 的 KVD/TSM、Cube、SIMD、SFU 和 SHFL。按资源工作量、缓存流量及局部 trace 选择下一项实验。峰值、延迟和校准参数固定。

* 同一输入被多个 CTA 读取时，试相邻 CTA 的坐标次序，核对全片与 CE 的流量、并发争用和最后一批 CTA。可在仓库根目录运行 python tuning/ppu15-1203/semantic_mha.py 已存在的输出目录，对 BHSD 和 BSHD 枚举 panel。
* 计算或搬运分段时，追溯 producer/consumer 与覆盖边。引入预取需保留真实异步完成点并计入槽位、TSM、寄存器及驻留开销。不同资源的服务量可重叠，避免直接相加解释关键路径。
* 对 tile 形状或融合候选，检查边缘、Cube padding、向量 grain、精度转换和跨块归约。把每项变化与一个可检验的瓶颈联系起来，再组合有效变化。

逐轮记录全部候选、完整仿真耗时、最佳参数及结构审计。并列时保留原调度。原始实机时间仅作背景，算子实机加速需要对优化实现重新测量。

## tile_1203 frontend review
For semantic bundles, record the factory, arguments, bindings, exported IR and profile. Inspect thread-conditional producers and consumers for an explicit dependency. Check Bind expressions mixing logical axes and thread axes across all participating lanes. Compare branch coverage, address sets and reduction order before accepting any schedule. Record full launch timing separately from isolated CTA traces and stage estimates.

