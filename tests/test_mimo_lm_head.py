"""Validate the BF16 rounding boundary of the replicated MiMo language head."""

import pytest
import torch

import deep_gemm


def test_bf16_rounding_shape():
    for m in range(300):
        supported = m == 32 or m in range(128, 257, 16)
        assert deep_gemm.supports_bf16_rounding_shape(m, 200704, 4096) == supported
    assert not deep_gemm.supports_bf16_rounding_shape(160, 200032, 4096)
    assert not deep_gemm.supports_bf16_rounding_shape(160, 200704, 2048)


@pytest.mark.parametrize("rows", [32, *range(128, 257, 16)])
@pytest.mark.parametrize("magnitude", [0.0, 1.0, 1e-20, 128.0])
@torch.inference_mode()
def test_bf16_rounded_fp32(rows, magnitude):
    if torch.cuda.get_device_name() != "ZW-M890P":
        pytest.skip("MiMo rounded LM-head requires M890P")
    torch.manual_seed(20261203 + rows)
    x = (torch.randn(rows, 4096, device="cuda") * magnitude).bfloat16()
    weight = (torch.randn(200704, 4096, device="cuda") * 0.02).bfloat16()
    out = torch.empty(rows, 200704, device="cuda", dtype=torch.float32)

    def check():
        # Compare with a separate BF16 store followed by the original cast.
        bf16 = torch.empty_like(out, dtype=torch.bfloat16)
        deep_gemm.bf16_gemm_nt(x, weight, bf16)
        expected = bf16.float()
        assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(out.view(torch.int32), out.bfloat16().float().view(torch.int32))

    deep_gemm.bf16_gemm_nt(x, weight, out, round_to_bf16=True)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        deep_gemm.bf16_gemm_nt(x, weight, out, round_to_bf16=True)
    for _ in range(3):
        x.neg_()
        weight.mul_(0.5)
        graph.replay()
        check()


@pytest.mark.parametrize("rows,columns", [(16, 256), (32, 256), (128, 256), (256, 256)])
@torch.inference_mode()
def test_reject_unsupported_rounding_shapes(rows, columns):
    x = torch.empty(rows, 4096, device="cuda", dtype=torch.bfloat16)
    weight = torch.empty(columns, 4096, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(rows, columns, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="round_to_bf16 requires"):
        deep_gemm.bf16_gemm_nt(x, weight, out, round_to_bf16=True)
