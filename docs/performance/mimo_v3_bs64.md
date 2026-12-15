# MiMo V3 W4A8 MegaMoE at 256 rows per rank

The tuning table selects this profile for group128 W4A8 on a 39-CU
M890P with EP8, 384 experts, top-8 routing, hidden size 2048,
intermediate size 5120, SiTU activation and 256 input rows per rank.
The workspace capacity must also be 256 tokens per rank. Verify4 reaches
this shape at 64 requests per card. A prefill call with the same geometry
can match it too.

## GEMM1 and dispatch

The profile in `csrc/jit_kernels/heuristics/mega_moe_tuning.hpp` sets
the tile, FP4 fragment policy and pull group together.

| Parameter | Previous selector | M256 profile |
| --- | ---: | ---: |
| CTA M / N / K | 64 / 256 / 128 | 64 / 128 / 128 |
| Warp M / N / K | 64 / 32 / 128 | 64 / 32 / 128 |
| Pipeline stages | 3 | 3 |
| FP4 fragment policy | FullK | RollingK32 |
| Pull CTAs | 6 | 12 |
| Pull CTAs per group | 2 | 12 |

The narrower tile gives each CTA less data to stage and creates more
independent tiles. RollingK32 decodes the next 32-column K fragment
as GEMM1 progresses. Pull CTAs join computation after staging, so the
best group size depends on the tile. Routing and transfer volume stay
the same.

GEMM1 supports 128-column tiles for the gated activation. GEMM2 scatter
and fused group128 quantization still require multiples of 256 columns.
GEMM2 keeps its previous geometry.

## Activation quantization

A warp normally quantizes four adjacent groups of 128 BF16 elements.
For a row of width 5120, ten such segments share one expert and one
physical row in the activation pool.

When `Gemm1Tuning::reuse_quant_row_mapping` is enabled, the independent
quantization kernel looks up that row once and processes all ten segments
with the existing four-group helper. It keeps segment scheduling for
pools with fewer than 1536 valid rows to preserve parallelism. Widths
that do not contain an integral number of four-group segments also use
the original path. BF16 values, amax reduction, scales and FP8 conversion
are unchanged.

## Deployment and validation

Rebuild the DeepGEMM host extension with its matching JIT headers.
Restart the workers and recapture CUDA Graph. The eight-rank test below
uses the public API, changes routes between replays and checks an empty
rank.

```bash
torchrun --standalone --nproc-per-node=8 -m pytest -q \
  'tests/test_mega_moe_precisions.py::test_w4a8_group128_prefill[mimo_v3-256]'
```
