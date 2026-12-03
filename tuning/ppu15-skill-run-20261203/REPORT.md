# PPU 1.5 首轮 tile 调度寻优（2026-12-03）

固定硬件参数，只修改 DSL 的分块、双缓冲或 CTA 顺序。以下为模型预测；没有声称实卡加速，也没有替换原有硬件对照结果。

## 版本与运行边界

- Skill 与运行引擎：`17801155970/GTSim@e6a53c68e4355699142ff54a9f8f242a942fef71`。
- 当前主线起点：`09f8d37`；主线缺少 tile 入口，故使用 `upstream/` 隔离快照，没有修改主线硬件配置或引擎。
- 配置：快照中的 `configs/ppu15/device.cfg`，basic 模型；每次从冷缓存开始，完整 grid，包含最终回写，不包含实机 kernel launch 开销。
- 原始回执、DSL、输入/配置哈希、墙钟耗时及 CTA 0 服务区间均保存在 `results/<candidate>/`。配置展开见 `results/environment.json`。
- MHA 的两份 bundle 是小型覆盖用例，不能与旧页面中其他 shape 的实测时间直接比较。

## 优胜结果

| 工作负载 | 基线 μs | 最佳 μs | 耗时减少 | 加速比 | 方案 |
|---|---:|---:|---:|---:|---|
| bf16_gemm | 432.558 | 309.971 | 28.34% | 1.395× | `gemm-bn256-bk128-double` |
| mha_fwd_bhsd | 13.423 | 13.423 | 0.00% | 1.000× | `mha_fwd_bhsd-panel0` |
| mha_fwd_bshd | 19.541 | 19.517 | 0.12% | 1.001× | `mha_fwd_bshd-panel4` |

## 所有候选（包括变慢方案）

| 候选 | CTA 数 | 预测 μs | 仿真墙钟秒 | 每 CU 驻留上限 | HBM 读 MB |
|---|---:|---:|---:|---:|---:|
| `gemm-bn128-bk128` | 384 | 432.558 | 93.50 | 7 | 704.960 |
| `gemm-bn256-bk128` | 192 | 400.390 | 77.70 | 3 | 704.792 |
| `gemm-bn64-bk1024` | 768 | 477.762 | 13.29 | 1 | 704.846 |
| `gemm-bn128-bk512` | 384 | 468.247 | 21.28 | 1 | 704.816 |
| `gemm-bn256-bk128-double` | 192 | 309.971 | 79.70 | 1 | 704.696 |
| `mha_fwd_bhsd-panel0` | 64 | 13.423 | 12.84 | 2 | 5.243 |
| `mha_fwd_bhsd-panel4` | 64 | 13.423 | 12.89 | 2 | 5.243 |
| `mha_fwd_bhsd-panel16` | 64 | 13.423 | 12.90 | 2 | 5.243 |
| `mha_fwd_bhsd-panel32` | 64 | 13.423 | 12.94 | 2 | 5.243 |
| `mha_fwd_bshd-panel0` | 64 | 19.541 | 13.91 | 2 | 8.815 |
| `mha_fwd_bshd-panel4` | 64 | 19.517 | 13.65 | 2 | 10.387 |
| `mha_fwd_bshd-panel16` | 64 | 19.585 | 13.74 | 2 | 9.896 |
| `mha_fwd_bshd-panel32` | 64 | 19.601 | 13.68 | 2 | 8.815 |
| `gemm-bn256-bk128-double-recheck` | 192 | 309.971 | 80.17 | 1 | 704.696 |
| `mha_fwd_bhsd-panel0-recheck` | 64 | 13.423 | 13.51 | 2 | 5.243 |
| `mha_fwd_bshd-panel4-recheck` | 64 | 19.517 | 14.06 | 2 | 10.387 |

## 本轮解释

- GEMM：BN=128/BK=128 单缓冲 → BN=256/BK=128 单缓冲 → 同分块双缓冲，是可分离的两步实验。前一步减少 A 的跨 CTA 重复读及相应 TSM 服务量；后一步的运算工作量、逻辑字节均保持不变，收益来自加载与计算重叠。双缓冲 TSM 从 69632 B/CTA 增到 139264 B/CTA，容量导致的驻留变化仍计入模型。
- BN=64/BK=1024 和 BN=128/BK=512 均比起点慢，不能把更大 K 分块或更少请求数量当作必然优化；这两组 TSM 容量均将驻留压到每 CU 1 个 CTA。
- MHA 只扫描 panel=0/4/16/32。BHSD 的结果并列，保留 panel=0；BSHD 的差异很小，不能推广为其他 shape 或真实芯片上的显著收益。
- 范围是首轮 3 个工作负载、13 个候选，不是完整 DeepSeek 网络的全局最优搜索。

## 审计范围与结论的边界

- MHA：使用官方编译器 `cd65f13` 对应源码和双层 IR。实际 grid 为 `[2,32,1]`，逐一核对 64 个 CTA 的 Q/K/V 地址与输出并集。BHSD/BSHD 的 Cube 工作量分别是 536870912 / 1073741824 FLOP；读请求分别是 5242880 / 10485760 B，写回分别是 1048576 / 2097152 B。
- MHA 候选仅改变 CTA 坐标排列；所有坐标保持双射，操作、地址函数和依赖边不变。输入只读、输出唯一写者，不引入跨 CTA 通信。检查了最终输出对全体 global read 与 Cube 的可达依赖；没有声称已经独立证明前端的每一条内部依赖或数值语义。详见 `contract-audit.json`。
- GEMM 是 skill 提供的 DeepGEMM-like 手写 DSL，不是从优化后 C++/PASM 自动导出的 kernel。有效 M=1，计算按 BM=16 对齐；有效 FLOP=704643072，执行 Cube FLOP=11274289152。
- GEMM 检查了完整 K 覆盖、输出覆盖、各分块边界、逻辑读写量；双缓冲保留槽位复用和累加先后边，TSM 容量加倍。5 个候选各检查 8 个输出列（全 K），按实际 byte ranges 重建数值，固定 BF16 可精确表示输入，BF16 舍入后最大误差为 0。见 `gemm-numeric-audit.json`。这不是所有浮点输入的证明，也不是实卡测试。
- 所有优胜方案均以相同 profile 冷启动复跑，预测值一致。原有实机时间不参与选优，候选要转成实际 kernel 并重新测量后才能谈实机收益。

## 复现

在有 Python 3.10+、NumPy 的环境中，把 `run_round.py` 和 `upstream/` 放入新的空目录，然后执行：

```sh
python run_round.py
```

会运行 5 个 GEMM 候选、8 个 MHA 候选和 3 次优胜复跑。不要在已有结果目录中重复运行以覆盖证据。
前端独立校验：

```sh
python upstream/scripts/gtsim_region.py upstream/tests/data/tile_bundles/coverage/mha_fwd_bhsd.json.gz --model basic --validate-only --emit-region frontend-check/bhsd.region.json --report frontend-check/bhsd.json
# bshd 同理，需先创建 frontend-check 目录
python audit_contracts.py
python check_gemm_numeric.py
python build_report.py
```

本轮计算在 `liteserver-wch:/home/wch/work/ppu/ppu15-skill-run-20261203` 执行，使用已有 Python 环境；没有安装软件或修改全局环境。
交互式服务图见 `report.html`。图中仅有物理 CTA 0 的服务区间，顶部耗时来自完整 launch，不能将 CTA 0 的末尾当作全算子耗时。
