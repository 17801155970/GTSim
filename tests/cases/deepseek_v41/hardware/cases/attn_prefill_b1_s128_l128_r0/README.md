# attn_prefill_b1_s128_l128_r0

- 来源操作：`sparse_attn_kernel`；执行后端：`tilelang`。
- 精确参数：`{"b": 1, "m": 128, "n": 128, "h": 64, "d": 512, "topk": 128}`。
- 选项：`{"pattern": "model_positions", "stage": "prefill", "context_length": 128, "ratio": 0, "window": 128, "window_storage": 128, "window_slots": 128, "index_topk": 512}`。
- 逻辑张量／矩阵维度：`{"b": 1, "m": 128, "n": 128, "h": 64, "d": 512, "topk": 128}`。
- 官方固定维度保持发布版；token数/batch/上下文是本套件选定，TP=1。输入是确定性合成数据，不需要模型权重。
- [case.json](case.json) 关联源码、输入生成及状态；[固定来源](../../source/provenance.json)。
- [官方 kernel](../../source/kernel.py) / [官方 model.py](../../source/model.py) 在公共source目录原样保存，避免每个shape复制整份源码。

在已配置SAIL SDK的内网容器中，从此目录执行：

```bash
python3 run.py plan
python3 run.py /home/USER/results/attn_prefill_b1_s128_l128_r0-001
python3 run.py /home/USER/results/attn_prefill_b1_s128_l128_r0-acu-001 --acu
```

将USER替换为分配的用户目录，输出必须是新目录。计时默认graph；若平台不支持，可在新目录显式加 `--timing event`。运行过程先校验再计时，失败返回非零。详细步骤和输出字段见 [实卡说明](../../README.md)。

当前状态：已提供运行入口，尚未在PPU验证；不填造实测时间。TileLang项运行后导出同次编译的TIR；PyTorch项记录官方表达式、输入与多kernel耗时，不产生TileLang TIR。
