# 阿里 TileLang 公开 CI 用例

每个目录内包含源码、输入、配置、结果和独立运行入口。

- [mhc_post](mhc_post/README.md)：n=4096, h=2560, hc=4
- [mhc_pre](mhc_pre/README.md)：n=2048, hidden=4096, hc=4, Sinkhorn=10, splits=1
- [mha_fwd_bhsd](mha_fwd_bhsd/README.md)：B=1, H=32, Q=256, KV=256, D=64, causal=false
- [mha_fwd_bshd](mha_fwd_bshd/README.md)：B=1, H=32, S=256, D=128, causal=false
- [mha_inference](mha_inference/README.md)：B=1, H=32, Q=128, KV=2048, D=128, causal=false
- [fusedmoe_tilelang](fusedmoe_tilelang/README.md)：tokens=1024, hidden=1024, expert=256, experts=8, topk=4
- [gemm_splitk_4096](gemm_splitk_4096/README.md)：M=N=K=4096, split_k=4, block=128x128x32
- [gemm_splitk_vector_atomic_4096](gemm_splitk_vector_atomic_4096/README.md)：M=N=K=4096, split_k=4, block=128x128x32
