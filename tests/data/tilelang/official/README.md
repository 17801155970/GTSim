# Official PPU IR coverage fixtures

These are unchanged serialized device modules exported from
[`t-head/tilelang-for-sail`](https://github.com/t-head/tilelang-for-sail),
commit `cd65f13dbffffef1d72fed6620c74886cb1ab877`, for the Old side of
PPU890P CI run `44973887360` (2026-11-22).

The upstream kernel sources are distributed under the MIT license. The exact
upstream license at that revision, including its copyright notices, is retained
in [LICENSE.tilelang](LICENSE.tilelang). Upstream compiler dependency notices
are available in [THIRDPARTYNOTICES.txt](https://github.com/t-head/tilelang-for-sail/blob/cd65f13dbffffef1d72fed6620c74886cb1ab877/THIRDPARTYNOTICES.txt).
These files contain serialized IR from the sources, rather than SDK binaries.

| Fixture | Generator / original configuration |
|---|---|
| mhc_post | examples/deepseek_mhc/example_mhc_post.py; n=4096, h=2560, hc=4 |
| mhc_pre_fuse | examples/deepseek_mhc/example_mhc_pre.py; n=2048, hidden=4096, hc=4, Sinkhorn=10 |
| mha_inference_ppu | examples/ppu/flash_decoding/example_mha_inference.py; B=1, H=32, Q=128, KV=2048, D=128 |
| moe_routed | examples/fusedmoe/example_fusedmoe_tilelang.py; tokens=1024, hidden=1024, expert_dim=256, experts=8, topk=4 |

The offline export used the compiler/TVM patches recorded in ISSUE 9's external
evidence directory. These are not claimed to be bit-identical to the CI SDK's
device artifacts. All original shapes and function names remain in the files.

`tests/issue9_coverage.py` builds one **complete CTA** for focused semantic
checks; it does not claim this is a complete benchmark replay or extrapolate its
time. Its false-predicate mutation and synthetic index tensor are unit tests,
not paired hardware measurements. The MoE fixture deliberately lacks the real
routing tensors; the MHA combine fixture deliberately retains its
read-before-write. Both must continue to report errors.

Full-grid results, compiler patches, input manifests and Old measurement
payloads live in the separately archived ISSUE 9 validation directory. See
`docs/issue/009-ppu15-official-tilelang-benchmark-coverage.md`.
