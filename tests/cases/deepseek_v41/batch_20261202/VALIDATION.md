# 提交前校验记录

## 目录拆分校验（2026-12-03）

- 原 `hardware/` 迁入 `batch_20261202/`；原混合 `cases/` 分为 `tilelang/`（49项）和 `pytorch/`（36项）。上级13个历史归档保持原位置。
- 85份 `case.json` 与移动前提交逐份比较，内容完全一致；没有修改shape、dtype、源码或用例ID。
- 85个独立 `run.py plan` 全部返回成功，manifest中的源码和共享runner路径全部存在。
- `sync_cases.py --check`、7项无卡契约/结果完整性测试、428个本地文档链接检查通过；GTSim runner 的选例plan通过。
- 本次仅整理目录与导航，没有重新执行PPU实卡测试或GTSim性能仿真。

日期：2026-12-02。

- 85个important场景：49个TileLang、36个PyTorch；逐例manifest与参数源一致。
- 固定config/kernel/model/LICENSE的SHA256校验通过；官方model.py与固定revision下载字节一致。
- 所有新增Python可解析、JSON可解析，428个本地文档链接检查通过。
- Windows标准库环境：14项unittest中7项通过、7项因无PyTorch跳过。
- 另在已有隔离CPU环境（PyTorch 2.13.0+cpu）运行同一套测试：**14项全部通过，无跳过**。包含所有18种PyTorch场景在T=32下的执行/确定性检查，以及FP4打包、scale、attention无效索引、mHC/SwiGLU独立公式、失败状态与profile产物身份检查。
- `plan`、逐例 `run.py plan`、`sync_cases.py --check`可在无Torch、无TileLang、无卡环境执行。

这些结果不代表PPU SDK最终机器码编译、Graph捕获、设备执行或ACU采集已验证。PPU实卡环节需按README先运行预检查和冒烟，再批量执行；此目录不带伪造的实测时间或仿真时间。

## Tile GTSim批量校验（2026-12-02）

- 49/49个TileLang用例完成官方源码阶段IR导出及全grid tile仿真，覆盖6种kernel实现；未使用warp回退或缩小shape。36个PyTorch场景不在本次范围。
- 使用tile分支 `9bc0508` 快照及同一硬件配置；逐项核对IR、静态输入与报告哈希、全部region完成状态、预测时间和页面数据。49份报告的核心实现与配置哈希一致。
- 页面嵌入3518979段服务事件，与逐例压缩流水一致；时间和事件边界检查通过。完整grid耗时与仅CTA 0的示例流水明确区分；prefill首query的掩码局限在页面说明。
- 并行域准备与原版入口在1 CTA和8 CTA attention上核对：预测时间、工作量、服务周期和完整流水字节一致。并行仅用于主机构图，随后仍为一次全grid仿真。
- 新增Python脚本语法与页面JavaScript语法检查通过。隔离Edge离线检查确认hash选例、展开/收起、滚轮缩放、适配范围、切换用例及实测占位均正常。
- 两份HTML及逐例报告位于 `result/DeepSeek-V4.1-PPU15-tile-*`；所有实卡时间为null，误差留空。完整证据及执行脚本保存在配套data目录；这不是实卡正确性或性能验证。

## PPU 1.7 参数重放（2026-12-03）

- 49/49个同源TileLang用例完成basic tile仿真，6种kernel实现；沿用1.5批次逐字节相同的IR与静态索引，仅替换PPU 1.7参数表。GTSim核心实现哈希与1.5批次一致，未跨profile复用已构图区域。
- 批量runner及并行构图helper显式传递`--profile`，包含worker与最终模拟入口。49份报告参数SHA256一致：`03feb8bb40b88386e1119ef8b6565d1f9ec929677eb9f95210a148ce3383c78a`。
- 逐报告检查216 GiB HBM、6 TB/s HBM带宽、850/2550/5100 TFLOPS Cube峰值，以及FP16/BF16、FP32、FP64向量派生速率确实生效。所有region完成；IR、输入、页面时间和1.5对照哈希通过核对。
- 两份PPU17离线HTML共包含3534722段服务事件，内嵌压缩数据与逐例流水文件一致，事件边界与完整grid耗时检查通过。实卡值全部为null。
- Python及最终JavaScript语法检查通过；隔离Edge实际加载最大batch=8 decode页面，49项状态、版本标识、1.5对照、加速比、展开/收起、滚轮缩放与范围复位均通过。
- 并行批量构图和仿真墙钟用时2955.41秒（约49.26分钟），不含最终报告生成。此项是主机运行成本，未混入设备预测时间。
- 结果位于`result/DeepSeek-V4.1-PPU17-tile-*`；PPU15原结果保留。1.7未提供的硬件参数仍继承1.5，编译target沿用兼容的`ppu_15`，不代表1.7实卡验证或新SDK重新优化结果。
