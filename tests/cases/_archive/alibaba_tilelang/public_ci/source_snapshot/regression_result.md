## Performance Regression Report

| Metric | Value |
|--------|-------|
| Old cases (success/total) | 23/23 |
| New cases (success/total) | 23/23 |
| Common success | 23 |
| Regressions (< 0.95x) | 1 |
| Correctness OK | Yes |

### Comparison

| Benchmark | Old (ms) | New (ms) | Speedup | Delta | Status |
|-----------|----------|----------|---------|-------|--------|
| example_mha_fwd_bshd | 0.0416 | 0.0534 | 0.7797x | -22.03% | regressed |
| example_gqa_decode | 1.2703 | 1.3021 | 0.9755x | -2.45% | regressed |
| example_tilelang_gemm_splitk | 1.3145 | 1.3218 | 0.9944x | -0.56% | regressed |
| example_tilelang_gemm_splitk_vectorize_atomicadd | 1.3104 | 1.3143 | 0.9970x | -0.30% | regressed |
| block_sparse_attn_tilelang | 0.0126 | 0.0126 | 0.9979x | -0.21% | regressed |
| example_mha_fwd_bhsd | 0.0109 | 0.0108 | 1.0077x | +0.77% | improved |
| example_mhc_post | 0.0880 | 0.0870 | 1.0114x | +1.14% | improved |
| example_mha_sink_bwd_bhsd_sliding_window | 0.0718 | 0.0710 | 1.0123x | +1.23% | improved |
| example_blocksparse_gemm | 0.0259 | 0.0250 | 1.0354x | +3.54% | improved |
| example_gqa_sink_bwd_bhsd_sliding_window | 0.0238 | 0.0229 | 1.0392x | +3.92% | improved |
| example_mha_bwd_bshd | 0.0340 | 0.0323 | 1.0502x | +5.02% | improved |
| example_mha_sink_fwd_bhsd_sliding_window | 0.0243 | 0.0230 | 1.0570x | +5.70% | improved |
| example_gqa_sink_bwd_bhsd | 0.0387 | 0.0365 | 1.0593x | +5.93% | improved |
| example_mha_sink_fwd_bhsd | 0.0229 | 0.0216 | 1.0639x | +6.39% | improved |
| example_mha_bwd_bhsd | 0.0335 | 0.0313 | 1.0709x | +7.09% | improved |
| example_mha_sink_bwd_bhsd | 0.1045 | 0.0928 | 1.1254x | +12.54% | improved |
| example_fusedmoe_tilelang | 0.1756 | 0.1545 | 1.1367x | +13.67% | improved |
| example_gqa_bwd_tma_reduce_varlen | 0.1992 | 0.1595 | 1.2487x | +24.87% | improved |
| example_gqa_bwd | 0.0935 | 0.0749 | 1.2487x | +24.87% | improved |
| example_mha_inference | 0.2089 | 0.1257 | 1.6621x | +66.21% | improved |
| example_mha_fwd_varlen | 0.1327 | 0.0796 | 1.6676x | +66.76% | improved |
| example_gqa_fwd_bshd | 0.1699 | 0.0992 | 1.7126x | +71.26% | improved |
| example_mhc_pre | 0.5185 | 0.2422 | 2.1410x | +114.10% | improved |

**Verdict: WARN (performance regression, Phase 0 report-only)**
