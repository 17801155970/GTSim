# PPU 1.7 扩展寻优结果

完成 49/49 项，其中 49 项改善。

| 用例 | 原调度 μs | 最佳 μs | 耗时减少 | 最佳候选 |
|---|---:|---:|---:|---|
| q_a_t32 | 61.190763 | 57.999382 | 5.215% | source / bn64 |
| q_b_t32 | 38.216963 | 35.255643 | 7.749% | source / bn64 |
| window_kv_t32 | 61.174771 | 57.977040 | 5.227% | source / bn64 |
| o_b_t32 | 97.252239 | 92.436758 | 4.952% | source / bn64 |
| index_q_t32 | 16.371821 | 15.515348 | 5.231% | source / bn64 |
| expert_gate_t32 | 61.304599 | 58.081639 | 5.257% | source / bn64 |
| expert_up_t32 | 61.304599 | 58.081639 | 5.257% | source / bn64 |
| expert_down_t32 | 28.377843 | 26.963565 | 4.984% | source / bn64 |
| shared_gate_t32 | 61.215088 | 58.038136 | 5.190% | source / bn64 |
| shared_up_t32 | 61.215088 | 58.038136 | 5.190% | source / bn64 |
| shared_down_t32 | 28.407549 | 26.970613 | 5.058% | source / bn64 |
| quant_hidden_t32 | 2.207218 | 2.109883 | 4.410% | DSL / both+pack16 |
| quant_q_latent_t32 | 1.401553 | 1.292994 | 7.746% | DSL / both+pack16 |
| quant_expert_inter_t32 | 1.440031 | 1.331471 | 7.539% | DSL / both+pack16 |
| quant_o_latent_t32 | 2.756358 | 2.652818 | 3.756% | DSL / both+pack16 |
| qdq_kv_fp8_t32 | 1.193445 | 1.008830 | 15.469% | DSL / both+pack16 |
| qdq_o_fp8_t32 | 8.962573 | 8.630199 | 3.708% | DSL / both+pack16 |
| qdq_index_fp4_t32 | 1.182882 | 0.998266 | 15.607% | DSL / both+pack16 |
| qdq_latent_fp4_t32 | 1.017025 | 0.857025 | 15.732% | DSL / both+pack16 |
| sinkhorn_t32 | 1.500776 | 1.347891 | 10.187% | DSL / async+pack16 |
| q_a_t256 | 61.726868 | 58.668047 | 4.955% | source / bn64 |
| q_b_t256 | 177.078971 | 167.356357 | 5.491% | DSL / async+pack16 |
| window_kv_t256 | 61.269831 | 58.191297 | 5.025% | source / bn64 |
| o_b_t256 | 270.329081 | 218.438158 | 19.195% | DSL / async+pack16 |
| index_q_t256 | 38.911594 | 31.373243 | 19.373% | DSL / async+pack16 |
| expert_gate_t256 | 102.083495 | 100.645798 | 1.408% | source / bn256 |
| expert_up_t256 | 102.083495 | 100.645798 | 1.408% | source / bn256 |
| expert_down_t256 | 101.195764 | 83.211483 | 17.772% | source / bn64-panel4 |
| shared_gate_t256 | 63.669351 | 60.825237 | 4.467% | source / bn64 |
| shared_up_t256 | 63.669351 | 60.825237 | 4.467% | source / bn64 |
| shared_down_t256 | 73.690134 | 65.392138 | 11.261% | source / stages4-panel16 |
| quant_hidden_t256 | 9.746824 | 9.597594 | 1.531% | DSL / both+pack16 |
| quant_q_latent_t256 | 3.280017 | 3.173172 | 3.257% | DSL / both+pack16 |
| quant_expert_inter_t256 | 4.910978 | 4.791498 | 2.433% | DSL / both+pack16 |
| quant_o_latent_t256 | 15.104104 | 14.888409 | 1.428% | DSL / both+pack16 |
| qdq_kv_fp8_t256 | 2.081081 | 1.889380 | 9.212% | DSL / both+pack16 |
| qdq_o_fp8_t256 | 59.509824 | 59.246241 | 0.443% | DSL / both-r2 |
| qdq_index_fp4_t256 | 1.207530 | 1.022915 | 15.289% | DSL / both+pack16 |
| qdq_latent_fp4_t256 | 2.032813 | 1.769619 | 12.947% | DSL / both+pack16 |
| sinkhorn_t256 | 2.821821 | 2.025330 | 28.226% | DSL / async+pack16 |
| attn_prefill_b1_s128_l128_r0 | 97.651516 | 93.392818 | 4.361% | source / heads32 |
| attn_prefill_b1_s128_l128_r1 | 157.065642 | 155.168063 | 1.208% | source / heads32 |
| attn_prefill_b1_s128_l128_r2 | 127.944239 | 122.745522 | 4.063% | source / heads32 |
| attn_decode_b1_s1_l8192_r0 | 23.961765 | 18.221094 | 23.958% | source / heads32 |
| attn_decode_b1_s1_l8192_r1 | 83.144678 | 71.515143 | 13.987% | source / heads32 |
| attn_decode_b1_s1_l8192_r2 | 83.144678 | 71.515143 | 13.987% | source / heads32 |
| attn_decode_b8_s1_l8192_r0 | 24.757820 | 18.906495 | 23.634% | source / heads32 |
| attn_decode_b8_s1_l8192_r1 | 84.028114 | 72.462689 | 13.764% | source / heads32 |
| attn_decode_b8_s1_l8192_r2 | 84.028114 | 72.462689 | 13.764% | source / heads32 |

基线来自逐项哈希匹配的完整回放；最终赢家均有独立冷缓存复跑。未改变硬件参数。
源码候选有覆盖范围明确的 CPU 数值重建；DSL 候选使用算术不变及地址/依赖检查。详见 README.md 和逐项证据。
失败、无变化和变慢候选保留在 JSON 与 HTML 中。Attention 的 16 头布局冲突不计入最优。
