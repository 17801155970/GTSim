# DeepSeek V4.1 / PPU 1.5 tile 结果

本目录配套上一级的 `DeepSeek-V4.1-PPU15-tile-traces.html` 与 `DeepSeek-V4.1-PPU15-tile-time-comparison.html`。两份HTML内嵌数据，可单独复制到其他设备，用新版Chrome/Edge离线打开。

本批记录日期：2026-12-02。

## 覆盖与口径

- 49个TileLang用例：22个GEMM、16个量化/QDQ、2个Sinkhorn、9个sparse attention；来自6种官方kernel实现。不包含另外36个PyTorch表达式用例。
- 官方实现来自DeepSeek的 `DeepSeek-V4.1-Flash-1017`，固定revision `1bae0e1088993b9b82de08f59de5be5a34e42170`。PPU编译器是平头哥 `tilelang-for-sail`，revision `cd65f13dbffffef1d72fed6620c74886cb1ab877`。
- 模型宽度来自官方config；M=32/256以及attention的batch、token、context是benchmark选择的测试场景，不冒充官方发布的性能测量shape。
- 使用GTSim tile分支 `9bc0508` 的双层IR前端和 `tile-microarchitecture-basic-v1`，原版模型和同一硬件参数表。报告保留精确实现/参数哈希。没有warp回退或缩小shape。
- 预测时间覆盖完整grid，包含末尾回写drain；流水只记录CTA 0在完整grid竞争下的服务片段。多资源并行占用不能跨泳道简单相加。
- Prefill的CTA 0对应首个query，掩码较多；其访存范围不能代表后续query。页面已明确标注，整体时间仍来自全部query的仿真。
- 模拟从冷缓存开始。所有实卡时间保持null，误差留空，等待同源同shape的内网测试。

## 文件

`summary.json`保存用例、shape、来源和预测时间；每项子目录保留run/report、命令、编译日志、`bundle.json.gz`、`tile_inputs.json`和压缩服务流水。bundle是官方TileLang源码编译得到的四阶段IR，不是手写DAG；解压后的SHA256可与report的输入哈希核对。

服务流水的事件为 `[开始微秒, 结束微秒, detail索引, 服务速度比例]`；detail为 `[资源组, 子泳道, 具体资源, stage, region, iteration, phase, stream lane]`。时间未按像素重采样或平均。

`host_times.json`记录主机导出、构图、模拟用时，不是PPU设备时间。若用了并行域准备，`report.host.prepare_seconds`应计入端到端主机成本，不能只统计后面的模拟阶段。

Attention使用同一实卡runner的因果有效合成索引，未运行真实模型的Indexer。部分attention导出日志含ThreadSync同步提升警告；仿真跑通不证明实卡数值或同步正确，内网测试仍须保留多次正确性检查和对应编译产物。

## 重现

脚本和固定源码在 `tests/cases/deepseek_v41/hardware/`，使用其中README第7节。`run_gtsim.py`负责编译/全grid仿真，`build_gtsim_pages.py`生成两份页面。需要带PPU支持及阶段导出的SAIL编译器环境，不需要实卡。

较慢的attention可用 `--domain-workers 4`。这只并行调用原版 `ProgramFamily.compile_leaf`，沿用其区域二分规则，最后仍进行一次全grid仿真；并非逐CTA独立模拟后求和。`host_preparation_manifest.json.gz`保留输入、profile、实现哈希、精确分区树和域产物哈希。已用1 CTA和8 CTA attention核对原版入口，预测周期、工作量、服务周期和逐字节流水均一致。
