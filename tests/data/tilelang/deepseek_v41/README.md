# DeepSeek-V4.1 device TIR fixtures

These are gzip-compressed `tvm.ir.save_json(device_mod)` outputs of the six
TileLang kernels from the DeepSeek-V4.1-Flash-1017 reference implementation,
revision `1bae0e10`. They were lowered with `tilelang-for-sail` at `cd65f13d`
for `ppu_15`. The reference implementation is MIT-licensed.

The quantization fixtures use 32 rows, 128 columns and block-32 scales. The
GEMMs use M=32, N=128, K=128 and block-32 scales. The sparse fixture uses one
query, 64 heads, head dimension 512, 1,024 KV rows and `topk=128`. The test
supplies integer indices with repeats and `-1` padding. The Sinkhorn fixtures
use four streams and 20 iterations. `mhc_dynamic` keeps the token count `n`
as a scalar device parameter. [Reference source](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main/inference)
