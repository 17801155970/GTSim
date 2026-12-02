# 提交前校验记录

日期：2026-12-02。

- 85个important场景：49个TileLang、36个PyTorch；逐例manifest与参数源一致。
- 固定config/kernel/model/LICENSE的SHA256校验通过；官方model.py与固定revision下载字节一致。
- 所有新增Python可解析、JSON可解析，428个本地文档链接检查通过。
- Windows标准库环境：14项unittest中7项通过、7项因无PyTorch跳过。
- 另在已有隔离CPU环境（PyTorch 2.13.0+cpu）运行同一套测试：**14项全部通过，无跳过**。包含所有18种PyTorch场景在T=32下的执行/确定性检查，以及FP4打包、scale、attention无效索引、mHC/SwiGLU独立公式、失败状态与profile产物身份检查。
- `plan`、逐例 `run.py plan`、`sync_cases.py --check`可在无Torch、无TileLang、无卡环境执行。

这些结果不代表PPU编译、Graph捕获、设备执行或ACU采集已验证。PPU实卡环节需按README先运行预检查和冒烟，再批量执行；此目录不带伪造的实测时间或仿真时间。
