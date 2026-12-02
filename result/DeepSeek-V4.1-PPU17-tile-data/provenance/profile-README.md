# PPU 1.7 参数探索配置

2026-12-02 用户提供部分1.7规格；未提供项按要求沿用当前PPU 1.5 tile配置。配置用于 **basic tile** 微架构探索，不表示已校准1.7硬件或实现1.7编译器/ISA支持。1.5原配置未修改。

| 参数 | 用户提供的整卡值 | 配置落点 |
| --- | ---: | --- |
| HBM容量 | 216 GiB | `dram_size_bytes=231928233984` |
| HBM带宽 | 6.0 TB/s | `dram_bandwidth_gbps=6000`，继承读写共享预算 |
| Cube FP16 | 850 TFLOP/s | `tile_peak.cube.float16.float32=16765.2859960552` FLOP/CU/cycle |
| Cube FP8 | 2550 TFLOP/s | `tile_peak.cube.float8_e4m3.float32=50295.8579881657` |
| Cube FP4 | 5100 TFLOP/s | `tile_peak.cube.float4_e2m1fn.float32=100591.715976331` |
| Vector FP16 | 53 TFLOP/s，按FMA计2 FLOPs | FP16 add/sub/mul/fma吞吐均设523 element-ops/CU/cycle |

## 换算与继承

- 暂继承39 CU、1300 MHz，Cube每CU每周期峰值 = 整卡FLOP/s ÷ (39 × 1.3e9)。以后更新CU数或频率时须重新换算，不能保留此处派生速率。
- Cube最小分型继续用1.5的(M,N,K)：FP16=(16,16,16)、FP8=(16,16,32)、FP4=(16,16,64)。basic模式自动计算等效II=`2*m*n*k/peak`，分别约0.488629和0.325753、0.325753 cycle；可以小于1，表示CU汇总吞吐，不表示一条指令在不到一周期内完成。tile工作量仍按各维向上取整，分型本身不是已确认的1.7 ISA参数。
- Vector 53 TFLOP/s按先前FMA规格口径换算为522.682445759369 element-ops/CU/cycle。当前解析器要求整数，取523，对应53.0322 TFLOP/s（高0.06075%）。add/sub/mul采用相同元素吞吐，因此各自FLOP峰值是FMA的一半。256元素逻辑padding粒度不变，不因吞吐提高就扩大padding宽度。
- 按用户后续要求，Vector其他浮点精度由FP16换算：BF16暂按FP16同吞吐，FP32/TF32按一半，FP64按八分之一（沿用1.5中FP16:FP32:FP64=256:128:32）。仅调整add/sub/mul/fma，SFU、cast、整数及FP8/FP4向量fallback仍保留原值；低位存储类型不等于存在对应的原生向量FMA。Cube BF16/FP32等未在本次向量调整中改变。
- LLC/L2/KVD/TSM容量、带宽、增量搬运延迟、缓存策略、CU/CE拓扑、寄存器容量均原样继承。LLC仍为2048 B/cycle整卡（2.6624 TB/s），可能先于6 TB/s HBM成为瓶颈；不能据此承诺算子速度翻倍。
- `arch=ppu15`是现有模型和输入IR的兼容选择，`name`标识PPU 1.7情景。legacy/warp模式会使用旧Cube II字段，**不要用此配置宣称warp级1.7预测已适配**。

`provenance.json`保存基础配置SHA256、用户原始规格和完整修改键清单；清单外的键均与基础配置一致。

## Vector dtype派生值（FMA口径）

以下均为临时建模假设，不是实测。add/sub/mul的元素吞吐与同dtype FMA相同，FLOP/s为FMA的一半。保留原逻辑padding粒度及延迟字段。

| dtype | 相对FP16 | 目标TFLOP/s | 整数元素/CU/cycle | 配置实际TFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| FP16 / BF16 | 1 | 53 | 523 | 53.0322 |
| FP32 / TF32 | 1/2 | 26.5 | 261 | 26.4654 |
| FP64 | 1/8 | 6.625 | 65 | 6.5910 |

实际值与目标的差异来自当前速率字段的整数约束，最大约0.514%。`provenance.json`逐项记录目标值和配置实际值。

## 运行

需要含`gtsim_region.py`的tile分支；目前主线独立的warp入口不能代替它。在tile仓根目录执行：

```powershell
python scripts/gtsim_region.py workloads/regions/elementwise.json --model basic --profile configs/ppu17/device.cfg --report build/ppu17-elementwise.json
```

TileLang双层IR用例同样显式传入`--profile`：

```powershell
python scripts/gtsim_region.py PATH_TO_CASE/bundle.json --inputs PATH_TO_CASE/tile_inputs.json --model basic --profile configs/ppu17/device.cfg --report build/ppu17-case.json --trace build/ppu17-case.jsonl --trace-cta 0
```

输出目录应预先创建。已有49个1.5结果没有重跑或替换；使用独立输出路径保留对照。批量`run_gtsim.py`也支持`--profile`，并将其传递给并行构图worker和最终模拟；省略该参数仍默认1.5。具体批量命令见`tests/cases/deepseek_v41/hardware/README.md`第7节，不要仅改页面名称。
