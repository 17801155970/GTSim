# TileLang 890P 官方回归用例与当前 GTSim 的配对重放

日期：2026-11-30。结论：本轮选取 **8/23 个公开基准**，涉及 9 个完整 device module、11 个 device kernel。全部完成 PPU device TIR lowering，但当前 adaptor 未能为其中任何一个基准生成完整可执行 DAG，因此 **0/8 获得完整仿真耗时**。这不是“仿真耗时为零”，也不能据此计算性能误差。

## 数据来源与比较口径

- 官方仓：<https://github.com/t-head/tilelang-for-sail>。
- 实测报告：<https://github.com/t-head/tilelang-for-sail/actions/runs/44973887360>，2026-11-22，ZW-M890P。
- 本轮使用 `old_payload.json` 的 **Old** 基线，编译器基线 `cd65f13dbffffef1d72fed6620c74886cb1ab877`。不能混用 New 耗时。
- GTSim：`a6783f8b5c6cc7a907a98bff8b5ac5945d730c66`，从当前源码重新构建 `gtsim_ir`，使用仓库 `configs/ppu15/device.cfg`，核心频率 1300 MHz。
- 使用官方原始算子，保持完整 shape、tiling、线程数、流水级数、编译 pass 配置；没有替换成手写 GEMM，没有缩小 shape 后线性外推。
- mHC 的 `num_tokens` 通过现有 `--inputs` 绑定；split-K 的 `T.const("M, N, K")` 固定为官方测试的 4096、4096、4096。这些只绑定测试已确定的形状。
- 同名用例可能同时存在于 `examples/ppu/` 和通用目录，因此按 **source 路径 + benchmark 名称** 配对，不能只按名称连接数据。
- 当前使用既有离线编译环境，没有安装或改变公共服务器的全局环境。它有为无 SDK 导出准备的编译补丁和既有 TVM 修改，分别归档在 `compiler-local.patch`、`tvm-local.patch`。源码提交相同不等于与 CI 二进制逐字节相同；后续正式定参还应核对官方 SDK 生成的 TIR/源码/PASM。

## 运行结果

| 官方基准 | 官方 shape / 配置 | Old 实测 µs | 当前 GTSim 结果 |
|---|---|---:|---|
| mHC post | n=4096，hidden=2560，hc=4；128 threads；h_blk=512 | 87.987 | `unsupported intrinsic tl.ptx_cp_async` |
| mHC pre | n=2048，hidden=4096，hc=4；Sinkhorn=10；n_splits=1 | 518.539 | GEMM 子核不支持 `custom[tfloat32]`；fuse 子核不支持 `tirx.rsqrt` |
| MHA BHSD | B=1，H=32，Q=KV=256，D=64；128×128 tile；256 threads；2 stages | 10.893 | `expected bfloat16 intrinsic pointer`，实际为 FP16 |
| MHA BSHD | B=1，H=32，S=256，D=128；128×128 tile；128 threads；1 stage | 41.617 | 同上 |
| PPU MHA inference | B=1，H=32，Q=128，KV=2048，D=128；block_M=128，block_N=64 | 208.929 | 原模块有两个 device kernel；拆分诊断后，第一核 FP16 片段导入失败，第二核报告未初始化局部值 |
| routed MoE | tokens=1024，hidden=1024，expert_dim=256，experts=8，top-k=4；tile=128×128×128；256 threads | 175.633 | 原模块有两个 device kernel；拆分后仍报告 `expected a directly bound scalar operand`，缺少原实测专家分配输入 |
| split-K GEMM | M=N=K=4096，split_k=4，tile=128×128×32，128 threads | 1314.488 | FP16 片段导入失败 |
| split-K GEMM vector atomic | 同上 | 1310.401 | FP16 片段导入失败 |

所有仿真耗时、误差百分比均留空。`comparison.json` / `comparison.csv` 保存未四舍五入的实测值和失败状态；`replay/*.json`、`replay/*.log` 保存实际命令结果。

## 已确认的支持缺口

1. **类型支持没有贯穿矩阵路径。** 配置表支持 FP16 不等于 adaptor 支持 FP16。`tl.tix_ldmatrix_swzl` 分支调用默认 BF16 的指针校验，官方 FP16 用例会失败；`tl.ptx_ldmatrix` 的 dtype 集合也只含 BF16/FP8。当前 MMA encoding 表只有 BF16 和 FP8。只放开一处指针检查不足以完成 FP16 矩阵支持。
2. **TF32 没有输入类型/矩阵语义的完整映射。** mHC pre 的权重及计算声明为 `T.tfloat32`，设备 TIR 为 `custom[tfloat32]`。不能改成 BF16 后仍声称在比较原实现，也不能仅按存储为 32 bit 就直接套 FP32 的计算分型与速率。
3. **通用 API 生成的异步复制尚未接入。** mHC post 的 PPU target TIR 保留 `tl.ptx_cp_async`，现有 adaptor 不识别。该名字出现在 PPU TIR 中不代表我们误用了 NVIDIA 设备；后端有兼容指令的代码生成路径。需要对齐它的搬运、commit/wait 与依赖语义，不能简单忽略。
4. **常见数值运算仍缺少导入映射。** `tirx.rsqrt` 未列入支持表。其具体服务组件、吞吐和结果延迟也应有明确配置与来源，不能以删除运算或直接替换已有操作来获得“可运行”结果。
5. **一个 TileLang 调用可能对应多个 kernel。** routed MoE 与 PPU MHA inference 都各自生成两个 PrimFunc，当前入口要求一个。可以由通用 host launch runner 逐核调用现有单核模拟器；要保留执行顺序、缓冲区身份和选定的缓存初态。不能只仿真其中一个就与整体耗时相比。

以上是本轮实际首个失败点及相关静态检查结果，不表示修复首个失败后不存在后续缺口。例如 split-K 的跨 block atomic add 语义仍需进一步验收，目前执行没有到达该处。

## 需要单独处理的实测口径和源码问题

- **mHC pre 是两个 kernel 的总时间。** `run_regression_perf` 连续调用 GEMM+平方和、big fuse；不能只拿 Sinkhorn 或一个 GEMM 与 518.539 µs 比较。
- **MoE 报告不是完整 MoE 延迟。** `run_shared_kernel_only` 和 `run_routed_kernel_only` 实际都调用 `moe.routed_kernel`，返回两次计时均值。因此 175.633 µs 对应 routed 部分的两核流程，不包括 gating、排序、token 重排及 shared-expert 部分。源码中的函数命名不能作为测量范围证据。
- **MoE 的 shape 不足以确定工作负载。** 专家分配决定 `group_sizes`、offset、padding 和地址访问；公开 payload 未提供这些数组。本轮未伪造均匀分配并将其称作原实测输入。可以从原始生成器尝试重建，但仍须与原实测输出数组核对，不能仅凭相同随机种子保证一致。
- **PPU MHA inference 第二核有局部值初始化疑点。** 编译器已有 `lse_max_local` read-before-write 警告，导出 TIR 中出现先读取旧值再做 max，adaptor 报未初始化局部操作数。此项需要回查源码/归约 lowering 与官方编译产物，不能直接归类为性能参数错误，也不能未经校验将该值补零。
- 报告没有给出同次运行频率、分 kernel 后端寄存器/溢出报告或缓存命中计数。未来即使完整导入成功，也应先确认这些条件，不能直接把所有耗时差异归因于带宽或算力参数。

## 复现与产物

- `export_paired.py`、`export_more.py`：在既有 `/home/wch/work/ppu/experiment-env.sh` 环境中导出原始算子，使用公开源码；写入本次用户目录。
- `inspect_modules.py`：归档源码，拆分多 kernel 模块仅供诊断。拆分结果没有伪装成完整基准结果。
- `sources/`：本轮选用的原始 kernel 源码。
- `tir/`：原始 TIR、压缩 device module、形状输入与 lowering 状态。
- `module-inventory.json`：各调用包含的 device kernel 名称。
- `replay_paired.py`：在 WSL Ubuntu 中用当前 GTSim 重放所有导出模块，保留标准错误、失败报告与命令。
- `experiment-manifest.json`：版本、来源及输入/源码/二进制 SHA256。

本地构建与重放：

```bash
cmake -S /mnt/e/ppu/GTSim-ppu -B /mnt/e/ppu/public-perf-review-20261130/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /mnt/e/ppu/public-perf-review-20261130/build --target gtsim_ir -j 4
python3 /mnt/e/ppu/public-perf-review-20261130/replay_paired.py
python3 /mnt/e/ppu/public-perf-review-20261130/summarize_paired.py
```

本轮没有修改 GTSim 源码或硬件参数，也没有提交或推送仓库。应先完成上述通用输入支持，再继续这批同源实测的数值比较；当前证据不足以宣称 GTSim 已通过这些公开算子的性能验证。
