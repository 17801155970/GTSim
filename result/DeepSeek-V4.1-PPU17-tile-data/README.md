# DeepSeek V4.1 / PPU 1.7 tile结果

运行日期：2026-12-03。49个TileLang用例，6种kernel实现，全部完成；实卡值为null。

使用与PPU 1.5批次逐字节相同的四阶段编译IR、静态索引和GTSim模型（tile分支9bc0508冻结快照），重新按PPU 1.7参数构图并做完整grid仿真。没有复用1.5运行时间或跨profile复用已构图区域。兼容编译target仍为ppu_15；未声称验证1.7 SDK的重新优化。官方模型宽度，benchmark选择batch/token/context，TP=1。索引为实卡runner同源的因果有效合成输入，不是真实Indexer输出。

新增参数为216 GiB HBM、6 TB/s HBM带宽、Cube FP16/FP8/FP4=850/2550/5100 TFLOPS以及Vector派生值；其余按要求继承1.5。每份report记录参数哈希，与device.cfg一致。详细继承和舍入见provenance/profile-README.md。

HTML完全离线，可单独复制，用新版Chrome/Edge打开。预测耗时覆盖完整grid和末尾回写drain；流水只显示CTA 0参与全grid竞争下的资源服务片段，不能将多个资源泳道时长相加。Prefill CTA 0是掩码最多的首个query，不代表所有query。实卡时间留空。1.5对照也是仿真值，加速比为1.5预测时间除以1.7预测时间，不是实机提速或完整模型推理加速。

每例的baseline_report.json保存旧1.5报告；已核对IR、索引、模型实现哈希一致。报告、编译输入bundle.json.gz、tile_inputs.json、压缩服务流水和命令用于重现。部分attention编译日志有ThreadSync提升警告，真实硬件正确性仍需内网验证。host_times.json是CPU构图/仿真运行成本，不是设备执行时间。

provenance/保存本次执行脚本、参数来源、输入复用清单和完整对比表。没有修改GTSim核心模型；并行域准备仅在CPU上提取独立区域，随后仍执行一次完整grid模拟。默认开放请求/队列/指令限制，保留容量、带宽、增量传输延迟和计算吞吐。
