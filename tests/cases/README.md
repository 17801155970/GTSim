# 已运行用例与来源归档

这里集中保存本次开发中留在 `E:\ppu` 的用例输入、运行记录、对照数据和来源证据。原目录保留；没有移动已有 CTest 测试，也没有把历史结果改成当前版本的预期值。

| 子目录 | 数据来源及用途 |
|---|---|
| `alibaba_tilelang/public_ci` | 阿里公开 TileLang 实现和 CI 测量：8 个端到端用例，含源码快照、导出 TIR、输入参数、实测来源、原始及 LLC 100 万实验结果 |
| `alibaba_tilelang/deepseek_v41` | DeepSeek V4.1 官方 kernel 的 13 个历史 shape 场景：量化、矩阵、稀疏 attention、mHC；这些小 shape 是仿真探索配置，不冒充官方 CI 的实测配置 |
| `bm_public` | BM 公开仓的资料/数据快照，以及借助其数据构造的 GTSim 探针。参考快照包含未逐项跑过的上游测试；不能把所有文件当成我们已验证的用例 |
| `ppu_benchmark` | 内网补测套件的本地源码、测试说明，以及 AIU 开/关配对样例。**内网原始实测数据未外传，此处没有伪造 CSV 或完整实测报告** |
| `gtsim_generated` | GTSim 自建缓存、计算、依赖、访存重试及性能回归探针；官方算子衍生的回归检查也在此归档并保留原始批次名 |

`index.json` 是用例入口；每个正式用例的 `case.json` 包含 shape、输入、状态、报告位置和来源。8 个公开 CI 用例包括阻断项，不表示 8 个全部仿真成功：MHA inference 只有主核完成，combine 存在未初始化读取；MoE 缺少实际路由数组。两个 split-K GEMM 的 DAG 相同，共用一次完整仿真结果，不算两次独立运行。

公开测量来源：[阿里 CI](https://github.com/t-head/tilelang-for-sail/actions/runs/44973887360)。BM 来源：[BM 仓](https://gitcode.com/xxy20183691/BM/tree/main)。内网补测套件：[PPU-benchmark](https://github.com/wang-chonghao/PPU-benchmark)。详细提交、补丁、频率、配置和输入哈希保留在对应报告中。旧版本、1024 上限和 100 万上限的结果分别归档，不能混作同一配置。

## 查找与复跑

从仓库根目录执行（Windows 和 Linux 都可以；`--sim` 要提供当前平台可执行的模拟器）：

```text
python tests/cases/replay.py --list
python tests/cases/replay.py --case example_tilelang_gemm_splitk
python tests/cases/replay.py --case example_mha_fwd_bhsd --sim build/gtsim_ir --execute
python tests/cases/replay.py --case gemm_fp8 --build-only --execute
```

不加 `--execute` 只打印计划，不启动构图或仿真。默认输出到 `build/case-runs/<case>`，不会覆盖归档；再次运行请指定新的 `--output`。默认使用各用例记录的历史硬件参数，可用 `--config-dir` 覆盖。多 kernel 按顺序分别运行、各自冷启动；端到端比较需汇总全部成功子核。脚本使用当前仓的 adaptor 和指定的模拟器，**不保证重现历史版本的逐周期结果**。

大 GEMM 的完整 DAG 仅在远端保留（约 18.7 GB），没有复制进测试仓；这里保存了重新构图所需的 TIR、静态参数和哈希。原路径见 `external_artifacts.json`。MoE 等运行时数据缺失的用例仍会明确报错。自建 DAG 探针可解压后通过 `gtsim_ir < probe.dag` 运行；没有 sidecar 的旧 DAG 不适用 `gtsim_replay.py` 的 artifact 校验。

## 归档约定

- `files.json` 记录原路径、字节数、SHA-256、归档位置和是否额外 gzip 压缩。对 `gzip_wrapped=true` 的文件解压一层可恢复原字节；原始 `.json.gz` TIR 不需额外解压即可交给 adaptor。
- DAG、流水、日志和较大 JSON 已压缩；离线 HTML 在 `presentation` 下，解压后打开。已有 `tests/data` 固件继续留在原位置，在外部文件清单里登记。
- `history` / `official_derived_reviews` 下的脚本保留历史原貌，可能包含旧路径；它们是复查证据，推荐用上述统一入口复跑。输入文件有同名日志不等于测试通过，索引使用 `has_run_evidence`；只有输入的标记为 `input_only_execution_unconfirmed`。
- 未纳入二进制、构建目录、浏览器用户数据、截图和中间打包文件；参考源码不等于执行证据。归档没有重新执行全部仿真，也没有新增默认 CTest 的长时间任务。

校验归档（只读，无网络、不启动模拟器）：

```text
python tests/cases/verify_archive.py
```
