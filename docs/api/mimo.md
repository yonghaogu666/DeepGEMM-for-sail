# MiMo V3 decode on M890P

For EP32 with 384 experts, top-8 SiTU and a 256-token workspace per rank,
the W4A8 group-128 path tunes dispatch and scatter at M128, M160 and M256.
At M256, blockwise W8A8 can use a 64-row mainloop for short expert tails
within the 192-row scatter grid. When the local workload exceeds three
waves, it defers short tiles and reverses CTA order for the fourth wave.
The physical pool row offsets and the output scatter layout are unchanged.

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

## Dense FP8 attention projections

On M890P the caller supplies the following FP8 tiles for MiMo Q-B
(N32768, K1536) and O (N4096, K32768). All tiles use K128. Unrolling
consecutive K iterations preserves the scale boundaries and accumulation order.

| Projection | Input rows | Tile M × N | Warp M × N | Stages |
| --- | --- | --- | --- | --- |
| Q-B | 144 | 144 × 128 | 48 × 32 | 3 |
| Q-B | 148–192, selected Verify4 graphs | 192 × 128 | 48 × 64 | 3 |
| O | 144 | 144 × 128 | 48 × 32 | 4 |
| O | 148–160, selected Verify4 graphs | 160 × 128 | 32 × 32 | 4 |
| O | 176, 192 | 192 × 128 | 48 × 32 | 4 |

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

For EP8 on 39-CU devices with capacity 256, let M be the input rows
per rank before routing. From M128 to M176, GEMM1 uses a 32×256×128 tile
with three stages, 18 pull CTAs and fused activation quantization.
From M177 to M256, GEMM1 uses the
[EP8 M256 profile](../performance/mimo_v3_bs64.md).
GEMM2 uses a 64×256×128 tile from M128 to M256.
With eight routes per token and 48 local experts, the average is M/6 rows
per expert. Skew can push some experts past 32 rows well before M192,
so a 32-row scatter tile can require another read of the same weights.
At 59 such tiles, 8 N tiles per M tile exceed three passes of 156 CTAs.
Both kernels unpack FP4 weights in K32 slices from M128 to M256.
The rolling fragment path also skips unused 16-row MMA groups in GEMM2.
The K128 scale groups, accumulation order and BF16 rounding are unchanged.
For EP8 interleaved G1 with 48 local experts, a single warp publishes a
stable G2 order by descending number of active 16-row groups. The 64×256
scatter grid reverses CTA order on alternate waves. If any expert has zero
or more than 64 tokens the original traversal is used. The physical rows
and top-k destinations do not change.

The selector uses the input row count and workspace geometry, so a prefill
chunk with matching dimensions also qualifies. EP16 keeps its own profile.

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
  to BF16 before writing FP32. It requires M=32 or a multiple of 16 from
  128 through 256, N=200704 and K=4096. Call
  `supports_bf16_rounding_shape(m, n, k)` to check those dimensions.
  The caller must also supply aligned FP32 output, no addend and no custom
  tile. Ordinary GEMM calls retain their original output behavior.

## Regression checks

Run from the repository root with the rebuilt package on M890P.

```bash
python -m pytest -q tests/test_mega_ihc*.py tests/test_mimo_ihc_projection.py tests/test_mimo_lm_head.py \
    tests/test_w4a8_group_scales.py::test_group128_masked_padded_columns_graph
```

For an integrated check, compare all target logits against a frozen reference
with identical routing, inputs and KV contents on every rank. Check graph
replay at each batch size. Enabling these APIs in a model requires the
corresponding caller configuration in SGLang.
