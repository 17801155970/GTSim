# DeepSeek V4.1 用例

**重要算子和发布版 shape 先看 [OFFICIAL_SHAPES.md](OFFICIAL_SHAPES.md)。** 清单覆盖 GEMM、attention 核心及压缩/Indexer、MoE、mHC、量化、RMSNorm 和 Engram，并列出官方固定维度、场景变量、现有覆盖和待补项。视觉与推测解码暂不展开。

这里区分两类信息：

- **官方模型维度**：例如 expert gate/up 的 N=2304、K=5120，attention 的64个head、head_dim=512。完整 shape 还需要指定 batch、序列长度、路由与并行切分。
- **历史可运行用例**：下面13个目录中的源码、输入、配置、TIR和结果。部分是缩小shape的功能验证，不是完整模型覆盖，也不是官方性能测试shape表。

新清单不改变历史TIR及结果。2026-12-02 新增 [独立测试批次](batch_20261202/README.md) 提供85个明确shape的测试点和逐例运行入口；源码来自DeepSeek，编译器使用阿里PPU分支。

清单共46项逻辑算子/组合操作；实卡套件对其中重要部分选择多个shape，共85个测试点，不等于85种不同算子，也未覆盖完整模型。

## 2026-12-02 新增批次（49 TileLang + 36 PyTorch）

新增实卡入口在 `batch_20261202/tilelang/<名称>/run.py` 或 `batch_20261202/pytorch/<名称>/run.py`，逐例带case.json和README，也可按组批量运行。覆盖GEMM、attention、量化、mHC、RMSNorm、MoE片段、压缩和Indexer，具体步骤见 [实卡测试说明](batch_20261202/README.md)。49项直接编译官方TileLang kernel，36项为官方PyTorch算子/表达式片段；后者不产生TileLang TIR。

状态是“已提供运行入口，待内网PPU验证”，不是已经实卡通过。上级原有13个历史目录中的 `run.py` 仍从归档TIR调用GTSim，**不要把它当作新增实卡runner**。

## Attention 在哪里

[sparse_window](sparse_window/README.md)、[sparse_compressed](sparse_compressed/README.md)、[sparse_dynamic](sparse_dynamic/README.md) 都使用官方 `sparse_attn_kernel`，包含索引gather、QK、在线softmax、加权KV。它们只测核心kernel，不包含前置投影、压缩KV生成、Indexer与输出投影。完整shape与路径见 [attention 清单](OFFICIAL_SHAPES.md#2-attention-核心首要覆盖)。

## 历史可运行用例

每个目录内包含源码、输入、配置、结果和独立运行入口。

- [act_fp8](act_fp8/README.md)：X [32,128]  /  group 32
- [act_fp8_qdq](act_fp8_qdq/README.md)：X [32,128]  /  group 32
- [act_fp8_hidden](act_fp8_hidden/README.md)：X [32,5120]  /  group 32
- [act_fp4_qdq](act_fp4_qdq/README.md)：X [32,128]  /  group 32
- [act_fp4_latent_qdq](act_fp4_latent_qdq/README.md)：X [32,128]  /  group 16
- [gemm_fp8](gemm_fp8/README.md)：(M,N,K) = (32,128,128)
- [gemm_fp4](gemm_fp4/README.md)：(M,N,K) = (32,128,128)
- [gemm_fp4_expert](gemm_fp4_expert/README.md)：(M,N,K) = (32,2304,5120)
- [sparse_window](sparse_window/README.md)：Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 128
- [sparse_compressed](sparse_compressed/README.md)：Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 640
- [sparse_dynamic](sparse_dynamic/README.md)：Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 70
- [mhc_sinkhorn](mhc_sinkhorn/README.md)：mixes [1,24]  /  hc 4  /  20 iterations
- [mhc_dynamic](mhc_dynamic/README.md)：mixes [1,24]  /  hc 4  /  20 iterations

共13个历史测试场景，覆盖量化、GEMM、稀疏attention和Sinkhorn子核；不是13种完整模型模块，也没有覆盖完整mHC。没有配对实卡时间。每个用例的具体覆盖及需要补测的官方shape见 [覆盖表](OFFICIAL_SHAPES.md#7-已有用例覆盖与待补项)。
