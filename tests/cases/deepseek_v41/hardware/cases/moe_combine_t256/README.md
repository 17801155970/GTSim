# moe_combine_t256

- 来源操作：`MoE.forward (expert accumulation and shared addition)`；执行后端：`pytorch_model`。
- 精确参数：`{"T": 256, "D": 5120}`。
- 选项：`{"op": "moe_combine"}`。
- 逻辑张量／矩阵维度：`{"route_ids": [256, 6], "expert_outputs": [256, 6, 5120], "shared_output": [256, 5120]}`。
- 官方固定维度保持发布版；token数/batch/上下文是本套件选定，TP=1。输入是确定性合成数据，不需要模型权重。
- [case.json](case.json) 关联源码、输入生成及状态；[固定来源](../../source/provenance.json)。
- [官方 kernel](../../source/kernel.py) / [官方 model.py](../../source/model.py) 在公共source目录原样保存，避免每个shape复制整份源码。

在已配置SAIL SDK的内网容器中，从此目录执行：

```bash
python3 run.py plan
python3 run.py /home/USER/results/moe_combine_t256-001
python3 run.py /home/USER/results/moe_combine_t256-acu-001 --acu
```

将USER替换为分配的用户目录，输出必须是新目录。计时默认graph；若平台不支持，可在新目录显式加 `--timing event`。运行过程先校验再计时，失败返回非零。详细步骤和输出字段见 [实卡说明](../../README.md)。

当前状态：已提供运行入口，尚未在PPU验证；不填造实测时间。TileLang项运行后导出同次编译的TIR；PyTorch项记录官方表达式、输入与多kernel耗时，不产生TileLang TIR。
