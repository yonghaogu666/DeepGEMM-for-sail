# MiMo V3 decode on M890P

Initialize the pinned submodules before building.

```bash
git submodule update --init --recursive
git submodule status
```

Use Actlize `d00fa98b` and fmt `a79df450`. Rebuild the DeepGEMM extension
and deploy the matching JIT headers together. Use a fresh JIT cache when
changing header versions. On M890P the FP8 tile with M64, N128, K128 and
five stages expects 124288 bytes of shared storage. If its size assertion
fails, check which Actlize headers the JIT actually resolves, including
symlinks into any preinstalled wheel. Keep the size assertion enabled.

Warm up the selected shapes before graph capture. No custom compiler wrapper
or extra FP4 compiler flags are needed.

## Group-128 W4A8 MegaMoE

DeepGEMM selects both tiles before allocating shared memory. The original MiMo
schedule applies to EP8 and EP16 with 384 experts, top-8 SiTU routing,
hidden size 2048, intermediate size 5120, capacity 128 and 32 or 128 input
tokens per rank. Predecoded weights retain the generic policy.

* GEMM1 uses N32 and paired FP4 decoding for full-K M16 warps.
  Larger warp M uses rolling K32 fragments.
* Only EP8 at 32 tokens overrides GEMM2 with a 16×256×128 block,
  16×32 warp and two stages. Call the standard `fp8_fp4_mega_moe` API
  without a tile override.

The [EP8 M256 profile](../performance/mimo_v3_bs64.md) additionally
matches capacity 256 on 39-CU devices. It does not change the EP16 profile.

## IHC and language head

* `tf32_mimo_ihc_gemm` accepts contiguous BF16 activations [M, 16384] and
  FP32 weights [8, 16384] for M up to 128. It writes FP32 projections [M, 8]
  and squared sums [M]. The MiMo path uses TF32 ties-away rounding and
  serial split reduction.
* `tf32_mimo_ihc_partials` writes [M, 16, 8] and [M, 16]. Accumulate the
  16 splits in increasing order when fusing the reduction into another kernel.
* `ihc_post_oe`, `ihc_gate_mix`, `ihc_gate_mix_norm` and `mega_ihc` expose
  row-local stages and fused execution. Pack static weights once with
  `pack_ihc_tf32_weights` for the packed projection path. Repack on weight
  changes. See the executable examples in the mega IHC tests.
* `bf16_gemm_nt(..., round_to_bf16=True)` rounds the language-head result
  to BF16 before writing FP32. It requires M in {32, 128, 256}, N=200704, K=4096,
  aligned FP32 output, no addend and no custom tile. Ordinary GEMM calls
  retain their original output behavior.

## Regression checks

Run from the repository root with the rebuilt package on M890P.

```bash
python -m pytest -q tests/test_mega_ihc*.py tests/test_mimo_ihc_projection.py \
    tests/test_w4a8_group_scales.py::test_group128_masked_padded_columns_graph
```

For an integrated check, compare all target logits against a frozen reference
with identical routing, inputs and KV contents on every rank. Check graph
replay at both batch sizes. Enabling these APIs in a model requires the
corresponding caller configuration in SGLang.
