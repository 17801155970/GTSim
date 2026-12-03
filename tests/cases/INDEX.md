# 用例入口

点击用例名进入完整目录说明；源码、输入、参数和结果在同一目录。

DeepSeek 的 [重要算子与官方 shape 清单](deepseek_v41/OFFICIAL_SHAPES.md) 单独列出模型维度、现有覆盖和待补项。下表仍是已有产物索引；清单中的待补项不标为已运行。

新增 [DeepSeek 内网实卡测试入口](deepseek_v41/batch_20261202/README.md) 包含85个具体shape的独立用例，清单见 [batch_20261202/index.json](deepseek_v41/batch_20261202/index.json)。尚未在PPU执行，不混入下面的历史仿真结果。

| 用例 | Shape | 状态 |
|---|---|---|
| [example_mhc_post](alibaba_tilelang/mhc_post/README.md) | n=4096, h=2560, hc=4 | 完整仿真 |
| [example_mhc_pre](alibaba_tilelang/mhc_pre/README.md) | n=2048, hidden=4096, hc=4, Sinkhorn=10, splits=1 | 完整仿真 |
| [example_mha_fwd_bhsd](alibaba_tilelang/mha_fwd_bhsd/README.md) | B=1, H=32, Q=256, KV=256, D=64, causal=false | 完整仿真 |
| [example_mha_fwd_bshd](alibaba_tilelang/mha_fwd_bshd/README.md) | B=1, H=32, S=256, D=128, causal=false | 完整仿真 |
| [example_mha_inference](alibaba_tilelang/mha_inference/README.md) | B=1, H=32, Q=128, KV=2048, D=128, causal=false | 部分完成 |
| [example_fusedmoe_tilelang](alibaba_tilelang/fusedmoe_tilelang/README.md) | tokens=1024, hidden=1024, expert=256, experts=8, topk=4 | 缺少完整结果 |
| [example_tilelang_gemm_splitk](alibaba_tilelang/gemm_splitk_4096/README.md) | M=N=K=4096, split_k=4, block=128x128x32 | 完整仿真 |
| [example_tilelang_gemm_splitk_vectorize_atomicadd](alibaba_tilelang/gemm_splitk_vector_atomic_4096/README.md) | M=N=K=4096, split_k=4, block=128x128x32 | 完整仿真 |
| [act_fp8](deepseek_v41/act_fp8/README.md) | X [32,128]  /  group 32 | passed |
| [act_fp8_qdq](deepseek_v41/act_fp8_qdq/README.md) | X [32,128]  /  group 32 | passed |
| [act_fp8_hidden](deepseek_v41/act_fp8_hidden/README.md) | X [32,5120]  /  group 32 | passed |
| [act_fp4_qdq](deepseek_v41/act_fp4_qdq/README.md) | X [32,128]  /  group 32 | passed |
| [act_fp4_latent_qdq](deepseek_v41/act_fp4_latent_qdq/README.md) | X [32,128]  /  group 16 | passed |
| [gemm_fp8](deepseek_v41/gemm_fp8/README.md) | (M,N,K) = (32,128,128) | passed |
| [gemm_fp4](deepseek_v41/gemm_fp4/README.md) | (M,N,K) = (32,128,128) | passed |
| [gemm_fp4_expert](deepseek_v41/gemm_fp4_expert/README.md) | (M,N,K) = (32,2304,5120) | passed |
| [sparse_window](deepseek_v41/sparse_window/README.md) | Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 128 | passed |
| [sparse_compressed](deepseek_v41/sparse_compressed/README.md) | Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 640 | passed |
| [sparse_dynamic](deepseek_v41/sparse_dynamic/README.md) | Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 70 | passed |
| [mhc_sinkhorn](deepseek_v41/mhc_sinkhorn/README.md) | mixes [1,24]  /  hc 4  /  20 iterations | passed |
| [mhc_dynamic](deepseek_v41/mhc_dynamic/README.md) | mixes [1,24]  /  hc 4  /  20 iterations | passed |
| [aiu_on](ppu_benchmark/aiu_on/README.md) | (M,N,K) = (128,64,96) | passed |
| [aiu_off](ppu_benchmark/aiu_off/README.md) | (M,N,K) = (128,64,96) | passed |

其余 124 条历史探针的输入和证据见 index.json，文件位于 `_archive/`。
