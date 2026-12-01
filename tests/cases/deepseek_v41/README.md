# DeepSeek V4.1 用例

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

共 13 个历史测试场景，覆盖量化、GEMM、稀疏 attention 和 mHC。源码来自 DeepSeek，编译器来自阿里 PPU 分支；没有配对实卡时间。
