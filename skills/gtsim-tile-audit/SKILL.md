---
name: gtsim-tile-audit
description: 核对 TileLang 算子的归档实现、device TIR 和 GTSim tile region DSL，并验证调度变换的语义。
---

沿用 TileSim 的 tilelang_accuracy_validation 中“case → 拓扑 → 工作量 → 数据量 → 依赖 → 时间”的核对顺序。GTSim 的 region 记录地址与服务量，无法仅凭 validated 或时间接近实机证明数值一致。

1. 从 case.json、compile.json、inputs、source 和 ir/*.input.tir 确认实际入口、实参、轴顺序、dtype、累加精度、边界、子核及输出。源码里的默认 tile 可能不同于归档调用。核对 lowered TIR 的线程绑定、写回和同步。
2. 用 scripts/gtsim_region.py 对归档 ir/*.json.gz 传入同一 --inputs 和必要的 --kernel，指定 --model basic --validate-only --emit-region 和 --report。检查完整 grid、CTA 数、分域与输入哈希；出现 unsupported 时记录具体子核及原因。多子核需要逐一验证。
3. 从 TileLang 循环独立推导有效输出域、矩阵乘 FLOP、每个输入/输出的逻辑字节。检查 DSL 的 iterations、chunks、lanes、repeat、cube fragments 及实际地址并集。区分逻辑流量、重复读和缓存下层流量。核对 phase、RAW/WAR/WAW、async wait 与缓冲区生命周期。
4. 针对候选给出逐项等价依据。CTA 重排需证明坐标双射、输出唯一写者、输入只读、无跨 CTA 依赖；split-K 原子累加等场景另查浮点次序。算术/布局变更需用能执行数值的实现对照参考，覆盖尾块、mask 和 dtype 舍入，记录容差。分别标明结构证明、数值实测和未验证项目。

## tile_1203 frontend review
For semantic bundles, record the factory, arguments, bindings, exported IR and profile. Inspect thread-conditional producers and consumers for an explicit dependency. Check Bind expressions mixing logical axes and thread axes across all participating lanes. Compare branch coverage, address sets and reduction order before accepting any schedule. Record full launch timing separately from isolated CTA traces and stage estimates.
