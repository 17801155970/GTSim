# 用例索引

| 用例 | 来源 | 状态 | 清单 |
|---|---|---|---|
| example_mhc_post | alibaba_official_ci | 完整仿真 | [case.json](alibaba_tilelang/public_ci/cases/example_mhc_post/case.json) |
| example_mhc_pre | alibaba_official_ci | 完整仿真 | [case.json](alibaba_tilelang/public_ci/cases/example_mhc_pre/case.json) |
| example_mha_fwd_bhsd | alibaba_official_ci | 完整仿真 | [case.json](alibaba_tilelang/public_ci/cases/example_mha_fwd_bhsd/case.json) |
| example_mha_fwd_bshd | alibaba_official_ci | 完整仿真 | [case.json](alibaba_tilelang/public_ci/cases/example_mha_fwd_bshd/case.json) |
| example_mha_inference | alibaba_official_ci | 部分完成 | [case.json](alibaba_tilelang/public_ci/cases/example_mha_inference/case.json) |
| example_fusedmoe_tilelang | alibaba_official_ci | 缺少完整结果 | [case.json](alibaba_tilelang/public_ci/cases/example_fusedmoe_tilelang/case.json) |
| example_tilelang_gemm_splitk | alibaba_official_ci | 完整仿真 | [case.json](alibaba_tilelang/public_ci/cases/example_tilelang_gemm_splitk/case.json) |
| example_tilelang_gemm_splitk_vectorize_atomicadd | alibaba_official_ci | 完整仿真 | [case.json](alibaba_tilelang/public_ci/cases/example_tilelang_gemm_splitk_vectorize_atomicadd/case.json) |
| act_fp8 | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/act_fp8/case.json) |
| act_fp8_qdq | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/act_fp8_qdq/case.json) |
| act_fp8_hidden | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/act_fp8_hidden/case.json) |
| act_fp4_qdq | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/act_fp4_qdq/case.json) |
| act_fp4_latent_qdq | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/act_fp4_latent_qdq/case.json) |
| gemm_fp8 | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/gemm_fp8/case.json) |
| gemm_fp4 | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/gemm_fp4/case.json) |
| gemm_fp4_expert | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/gemm_fp4_expert/case.json) |
| sparse_window | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/sparse_window/case.json) |
| sparse_compressed | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/sparse_compressed/case.json) |
| sparse_dynamic | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/sparse_dynamic/case.json) |
| mhc_sinkhorn | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/mhc_sinkhorn/case.json) |
| mhc_dynamic | official_kernel_custom_shape | passed | [case.json](alibaba_tilelang/deepseek_v41/cases/mhc_dynamic/case.json) |
| aiu_on | generated_paired_tilelang | passed | [case.json](ppu_benchmark/paired/cases/aiu_on/case.json) |
| aiu_off | generated_paired_tilelang | passed | [case.json](ppu_benchmark/paired/cases/aiu_off/case.json) |

其余 124 条历史 DAG/探针记录在 index.json，按 evidence 字段定位运行证据；不默认视为通过。
