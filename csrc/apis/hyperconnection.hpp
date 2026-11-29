#pragma once

#include "../utils/compatibility.hpp"
#include "../utils/layout.hpp"
#include <torch/extension.h>

#if DG_TENSORMAP_COMPATIBLE
#include "../jit_kernels/impls/tf32_hc_prenorm_gemm.hpp"
#endif

namespace deep_gemm::hyperconnection {

#if DG_TENSORMAP_COMPATIBLE
void tf32_hc_prenorm_gemm_nt(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                             const torch::Tensor& sqr_sum, std::optional<int> num_splits = std::nullopt,
                             std::optional<ConfigTuple> configs = std::nullopt) {
    const auto& [m, k] = get_shape<2>(a);
    const auto& [n, k_] = get_shape<2>(b);

    DG_HOST_ASSERT(k == k_);
    DG_HOST_ASSERT(n > 0 and k > 0);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(b.scalar_type() == torch::kFloat32);
    TORCH_CHECK(a.is_contiguous(), "lhs must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "rhs must be contiguous");

    // NOTES: the split-K partials are reduced in place, so `d` and `sqr_sum` always hold a single copy
    DG_HOST_ASSERT(d.scalar_type() == torch::kFloat32);
    DG_HOST_ASSERT((d.sizes() == std::vector<int64_t>{1, m, n} or
                    d.sizes() == std::vector<int64_t>{m, n}));
    TORCH_CHECK(d.is_contiguous(), "out must be contiguous");

    DG_HOST_ASSERT(sqr_sum.scalar_type() == torch::kFloat32);
    DG_HOST_ASSERT((sqr_sum.sizes() == std::vector<int64_t>{1, m} or
                    sqr_sum.sizes() == std::vector<int64_t>{m}));
    TORCH_CHECK(sqr_sum.is_contiguous(), "sqr_sum must be contiguous");

    if (m == 0) {
        return;
    }

    // A and B must be K-major, D must be N-major
    DG_HOST_ASSERT(get_major_type_ab(a) == MajorType::K);
    DG_HOST_ASSERT(get_major_type_ab(b) == MajorType::K);
    check_major_type_cd(d);

    const auto arch_major = device_runtime->get_arch_major();
    if (arch_major == 8) {
        tf32_hc_prenorm_gemm(a, b, d, sqr_sum, m, n, k);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }
}

// Match the original PPU MiMo identity-IHC arithmetic, independently of the
// generic HC primitive's tuning and round-to-even TF32 contract.
void tf32_mimo_ihc_gemm_nt(const torch::Tensor& a, const torch::Tensor& b,
                          const torch::Tensor& d, const torch::Tensor& sqr_sum,
                          std::optional<std::tuple<int, int>> tuning = std::nullopt) {
    const auto& [m, k] = get_shape<2>(a);
    const auto& [n, bk] = get_shape<2>(b);
    TORCH_CHECK(is_ppu1v5_device(), "MiMo IHC path requires M890P");
    TORCH_CHECK(m >= 0 && m <= 128 && n == 8 && k == 16384 && bk == k,
                "MiMo IHC path requires M<=128, N8, K16384");
    TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kFloat32 &&
                d.scalar_type() == torch::kFloat32 && sqr_sum.scalar_type() == torch::kFloat32,
                "MiMo IHC dtypes must be BF16/FP32/FP32/FP32");
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.device() == d.device() && a.device() == sqr_sum.device(),
                "MiMo IHC tensors must share a device");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && d.is_contiguous() && sqr_sum.is_contiguous(),
                "MiMo IHC tensors must be contiguous");
    TORCH_CHECK((d.sizes() == std::vector<int64_t>{m, n} && sqr_sum.sizes() == std::vector<int64_t>{m}),
                "MiMo IHC output shapes must be [M,8] and [M]");
    std::optional<deep_gemm_tf32_common::PrenormConfig> config;
    if (tuning.has_value()) {
        const auto [bm, bk] = *tuning;
        TORCH_CHECK((bm == 16 || bm == 32 || bm == 64) && (bk == 64 || bk == 128),
                    "MiMo IHC tuning requires BM16/32/64 and BK64/128");
        constexpr uint32_t variant = (1u << 24) | 3u;
        config = deep_gemm_tf32_common::PrenormConfig{bm, 8, bk, 16, bm * 2, 2,
            deep_gemm_tf32_common::get_smem_config(bm, 8, bk, 2, variant), variant};
    }
    if (m == 0) return;
    tf32_hc_prenorm_gemm(a, b, d, sqr_sum, m, n, k, true, config);
}

void tf32_mimo_ihc_partials_nt(const torch::Tensor& a, const torch::Tensor& b,
                              const torch::Tensor& partials, const torch::Tensor& squares,
                              const bool narrow_mma = false, const int block_k = 128,
                              const bool bulk_b = false) {
    const auto& [m, k] = get_shape<2>(a);
    const auto& [n, bk] = get_shape<2>(b);
    TORCH_CHECK(is_ppu1v5_device(), "MiMo IHC partials require M890P");
    TORCH_CHECK(m >= 0 && m <= 128 && n == 8 && k == 16384 && bk == k,
                "MiMo IHC partials require M<=128, N8, K16384");
    TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kFloat32 &&
                partials.scalar_type() == torch::kFloat32 && squares.scalar_type() == torch::kFloat32,
                "MiMo IHC partial dtypes must be BF16/FP32/FP32/FP32");
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.device() == partials.device() && a.device() == squares.device(),
                "MiMo IHC partial tensors must share a device");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && partials.is_contiguous() && squares.is_contiguous(),
                "MiMo IHC partial tensors must be contiguous");
    TORCH_CHECK((partials.sizes() == std::vector<int64_t>{m, 16, 8} && squares.sizes() == std::vector<int64_t>{m, 16}),
                "MiMo IHC partial outputs must be [M,16,8] and [M,16]");
    TORCH_CHECK(block_k == 128 || block_k == 256 || block_k == 512,
                "MiMo IHC partial stage must use K128/256/512");
    if (m == 0) return;
    tf32_mimo_ihc_partials(a, b, partials, squares, m, narrow_mma, block_k, bulk_b);
}
void tf32_mimo_ihc_post_partials_nt(const torch::Tensor& a, const torch::Tensor& branch,
                                   const torch::Tensor& post, const torch::Tensor& b,
                                   const torch::Tensor& residual,
                                   const torch::Tensor& partials, const torch::Tensor& squares,
                                   const bool materialize_residual = true, const bool bulk_branch = false) {
    const auto& [m, k] = get_shape<2>(a);
    const auto& [n, bk] = get_shape<2>(b);
    TORCH_CHECK(is_ppu1v5_device(), "MiMo IHC partials require M890P");
    TORCH_CHECK(m >= 0 && m <= 128 && n == 8 && k == 16384 && bk == k,
                "MiMo IHC partials require M<=128, N8, K16384");
    TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kFloat32 &&
                partials.scalar_type() == torch::kFloat32 && squares.scalar_type() == torch::kFloat32,
                "MiMo IHC partial dtypes must be BF16/FP32/FP32/FP32");
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.device() == partials.device() && a.device() == squares.device(),
                "MiMo IHC partial tensors must share a device");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && partials.is_contiguous() && squares.is_contiguous(),
                "MiMo IHC partial tensors must be contiguous");
    TORCH_CHECK((partials.sizes() == std::vector<int64_t>{m, 16, 8} && squares.sizes() == std::vector<int64_t>{m, 16}),
                "MiMo IHC partial outputs must be [M,16,8] and [M,16]");
    TORCH_CHECK(branch.device() == a.device() && post.device() == a.device() && residual.device() == a.device(),
                "MiMo Post tensors must share the projection device");
    TORCH_CHECK(branch.scalar_type() == torch::kBFloat16 && residual.scalar_type() == torch::kBFloat16 && post.scalar_type() == torch::kFloat32,
                "MiMo Post tensors require BF16 branch/residual and FP32 mixes");
    TORCH_CHECK((branch.sizes() == std::vector<int64_t>{m,4096} && post.sizes() == std::vector<int64_t>{m,4} && residual.sizes() == a.sizes()),
                "MiMo Post shapes require branch[M,4096], post[M,4], residual[M,16384]");
    TORCH_CHECK(branch.is_contiguous() && post.is_contiguous() && residual.is_contiguous() && (m == 0 || residual.data_ptr() != a.data_ptr()),
                "MiMo Post tensors must be contiguous and residual must have separate storage");
    if (m == 0) return;
    tf32_mimo_ihc_post_partials(a, branch, post, b, residual, partials, squares, m, materialize_residual, bulk_branch);
}
#endif

static void register_apis(pybind11::module_& m) {
#if DG_TENSORMAP_COMPATIBLE
    // TF32 GEMMs
    m.def("tf32_hc_prenorm_gemm", &tf32_hc_prenorm_gemm_nt, py::arg("a"), py::arg("b"), py::arg("d"),
          py::arg("sqr_sum"), py::arg("num_splits") = std::nullopt, py::arg("configs") = std::nullopt);
    m.def("tf32_mimo_ihc_gemm", &tf32_mimo_ihc_gemm_nt,
          py::arg("a"), py::arg("b"), py::arg("d"), py::arg("sqr_sum"),
          py::arg("tuning") = std::nullopt);
    m.def("tf32_mimo_ihc_post_partials", &tf32_mimo_ihc_post_partials_nt,
          py::arg("a"), py::arg("branch"), py::arg("post"), py::arg("b"),
          py::arg("residual"), py::arg("partials"), py::arg("squares"),
          py::arg("materialize_residual") = true, py::arg("bulk_branch") = false);
    m.def("tf32_mimo_ihc_partials", &tf32_mimo_ihc_partials_nt,
          py::arg("a"), py::arg("b"), py::arg("partials"), py::arg("squares"),
          py::arg("narrow_mma") = false, py::arg("block_k") = 128, py::arg("bulk_b") = false);
#endif
}

} // namespace deep_gemm::hyperconnection
