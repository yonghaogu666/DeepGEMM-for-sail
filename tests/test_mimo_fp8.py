"""Exercise MiMo O and Q-B projection tiles with changing graph inputs."""

import pytest
import torch

import deep_gemm


@pytest.mark.parametrize(
    "rows,n,k,block_m,block_n,stages",
    [
        # O projection. Cover partial and full tiles for BM144, BM160 and BM192.
        (128, 4096, 32768, 128, 128, 5),
        (132, 4096, 32768, 144, 128, 4),
        (144, 4096, 32768, 144, 128, 4),
        (156, 4096, 32768, 160, 128, 4),
        (160, 4096, 32768, 160, 128, 4),
        (164, 4096, 32768, 192, 128, 4),
        (176, 4096, 32768, 192, 128, 4),
        (192, 4096, 32768, 192, 128, 4),
        (256, 4096, 32768, 128, 256, 4),
        # Q-B switches directly from BM144 to BM192.
        (132, 32768, 1536, 144, 128, 3),
        (144, 32768, 1536, 144, 128, 3),
        (160, 32768, 1536, 192, 128, 3),
        (164, 32768, 1536, 192, 128, 3),
        (176, 32768, 1536, 192, 128, 3),
        (192, 32768, 1536, 192, 128, 3),
    ],
)
@torch.inference_mode()
def test_projection(rows, n, k, block_m, block_n, stages):
    if torch.cuda.get_device_name() != "ZW-M890P":
        pytest.skip("MiMo projection tiles are tuned for M890P")
    rng = torch.Generator(device="cuda").manual_seed(rows)

    def operand(shape):
        # Small integers and binary scales keep the reference dot products exact.
        return torch.randint(-2, 3, shape, generator=rng, device="cuda",
                             dtype=torch.int8).to(torch.float8_e4m3fn)

    a = operand((rows, k))
    b = operand((n, k))
    a_scale = torch.ones((rows, k // 128), device="cuda")
    b_scale = torch.ones((n // 128, k // 128), device="cuda")
    out = torch.empty((rows, n), device="cuda", dtype=torch.bfloat16)
    warp_m = 48 if block_m in (144, 192) else 32
    warp_n = 64 if block_m == 192 and stages == 3 else block_n // 4
    tile = (39, block_m, block_n, 128, warp_m, warp_n, stages, (0, 0, 0))

    def run():
        deep_gemm.fp8_gemm_nt((a, a_scale), (b, b_scale), out,
                              disable_ue8m0_cast=True, configs=tile)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for scale in (1.0, 0.5, 0.0):
        a_scale[:, ::2] = scale
        b_scale[:, 1::2] = scale * 0.5
        graph.replay()
        x = a.float().view(rows, -1, 128) * a_scale.unsqueeze(-1)
        w = b.float().view(n // 128, 128, -1, 128) * b_scale[:, None, :, None]
        expected = x.view(rows, k) @ w.view(n, k).T
        assert torch.equal(out.view(torch.int16), expected.bfloat16().view(torch.int16))
