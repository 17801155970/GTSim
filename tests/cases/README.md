# GTSim 用例

**从 [INDEX.md](INDEX.md) 选择用例，每个目录内直接查看源码、输入、参数和结果。**

```text
tests/cases/
  alibaba_tilelang/              阿里公开 CI 的 8 个算子用例
    gemm_splitk_4096/            4096×4096×4096 GEMM
    gemm_splitk_vector_atomic_4096/
    mhc_pre/  mhc_post/  ...
  deepseek_v41/                 DeepSeek 官方 kernel 的 13 个历史测试场景
    gemm_fp8/  gemm_fp4/  gemm_fp4_expert/
    sparse_window/  sparse_compressed/  sparse_dynamic/  ...
  ppu_benchmark/                内网补测关联的 AIU 开/关历史 fixture
    aiu_on/  aiu_off/
  _archive/                    BM 资料、旧版本、排查记录和原始来源证据
```

每个用例的结构统一为：

```text
gemm_splitk_4096/
  README.md          shape、来源、结果和运行方法
  source/            TileLang Python 源码
  compile.json       历史导出参数（阿里 CI 用例）
  ir/                已导出的 device TIR
  inputs/            标量和整数张量输入
  configs/           各 kernel 的硬件配置
  results/           报告、流水、日志（按 kernel 分目录）
  provenance/        编译版本或历史运行证据
  case.json          文件关联清单，所有路径相对本用例目录
  run.py             本用例的复跑入口
```

TileLang 源码经编译导出 TIR，再由 adaptor 构建 GTSim DAG 并仿真。`case.json` 是索引清单；`ir/*.json.gz` 才是编译器序列化的 TIR。当前 `run.py` **从归档 TIR 开始复跑，不会重新编译源码**。源码和编译记录放在同一用例目录供检查；完整重新编译需要匹配的 PPU TileLang 环境。

## 常用入口

- [4096³ split-K GEMM](alibaba_tilelang/gemm_splitk_4096/README.md)：`split_k=4`。源码默认 `main()` 的 1024³ 演示不是本次性能测试；本次采用 `run_regression_perf()` 的 4096³ 配置。
- [DeepSeek V4.1](deepseek_v41/README.md)：源码由 DeepSeek 发布，编译器使用阿里 PPU 分支。[重要算子与官方 shape](deepseek_v41/OFFICIAL_SHAPES.md) 区分发布版固定维度、场景变量和待补项；现有13个历史测试不代表完整模型覆盖，测试 shape 不冒充官方 CI 实测 shape。
- [DeepSeek V4.1 内网实卡测试](deepseek_v41/batch_20261202/README.md)：85个具体shape测试点，逐例源码关联、case.json和run.py；含校验、计时、可选ACU。与历史GTSim replay入口分开，等待内网PPU验证。
- [BM 公开测试与探针](bm_public/README.md)：参考资料与仿真探针保留在归档中，不能默认视为实现完全一致的 paired 比较。
- [完整索引](INDEX.md)：23 个具名用例。其余 124 条历史探针见 `index.json` 的 `dag` / `evidence` 字段。

在任意用例目录中：

```text
python run.py
python run.py --sim /absolute/path/to/build/gtsim_ir --execute
python run.py --build-only --execute
```

第一条仅打印计划；运行结果默认写到仓库 `build/case-runs/`。可用 `--output` 选择新输出目录，用 `--config-dir` 覆盖历史配置。默认只记录 CTA 0 流水，模拟耗时仍针对完整 grid。多个 kernel 分别冷启动并顺序执行；端到端耗时需汇总全部成功子核。

仓库根目录也可使用：

```text
python tests/cases/replay.py --list
python tests/cases/replay.py --case example_tilelang_gemm_splitk
python tests/cases/verify_archive.py
```

## 历史结果的含义

8 个公开 CI 用例包括未完成项：MHA inference 只有主核完成，combine 有未初始化读取；MoE 缺少运行时路由数组。两个 split-K GEMM 的 DAG 已核对相同，共用一次完整仿真及 CTA 0 流水，实测时间分别保留。LLC 100 万并发上限是敏感性实验参数，不能作为实测硬件容量。

DeepSeek 用例没有对应内网实测数据。AIU fixture 对应的原始导出源码尚未完成同产物确认，目录里的 paired 源码标为关联参考；不把它冒充已验证的精确导出源。每个用例的 README 都注明这些限制。

`_archive/` 保留历史脚本和原始文件，旧路径保留作证据，不再作为运行入口。`files.json` 校验原始记录，`bundled_files.json` 校验用例目录中的副本。大 GEMM 的 18.7 GB 完整 DAG 仍在远端，路径及哈希见 `external_artifacts.json`；可从用例内 TIR 重建。已有 CTest 及 `tests/data` 未移动；本次整理没有重跑完整仿真。
