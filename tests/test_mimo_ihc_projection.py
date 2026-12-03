"""Check the split projection against the ordered MiMo reduction on M890P."""

import pytest
import torch

import deep_gemm
from mega_ihc_reference import requires_m890


@requires_m890
@pytest.mark.parametrize("m", [1, 32, 128])
def test_mimo_projection_graph(m):
    torch.manual_seed(20261203)
    x = torch.randn(m, 16384, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(8, 16384, device="cuda", dtype=torch.float32)
    partials = weight.new_empty((m, 16, 8))
    squares = weight.new_empty((m, 16))
    projection = weight.new_empty((m, 8))
    norm = weight.new_empty((m,))

    def split():
        deep_gemm.tf32_mimo_ihc_partials(x, weight, partials, squares)

    split()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        split()
    x.normal_()
    graph.replay()
    deep_gemm.tf32_mimo_ihc_gemm(x, weight, projection, norm, tuning=(16, 128))
    # A tree reduction can round differently from the serial split order.
    for pieces, expected in ((partials, projection), (squares, norm)):
        result = torch.zeros_like(expected)
        for piece in pieces.unbind(1):
            result.add_(piece)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
