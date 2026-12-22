#pragma once

#include <array>
#include <initializer_list>
#include <optional>
#include <string>
#include <deep_gemm/common/types.cuh>

namespace deep_gemm::mega {

enum class Precision { W4A16, W4A8, FP8Channelwise, FP8Blockwise, W4A8Group128 };
using Tile = std::array<int, 6>; // BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, stages

struct TuningWorkload {
    Precision precision;
    int ranks, experts, topk, hidden, intermediate, tokens;
    std::string activation;
    int capacity = 0, num_sms = 0;
};

struct BlockwiseGemm1Tuning {
    PullSchedule pull = PullSchedule::Direct;
    Gemm1WorkSchedule work = Gemm1WorkSchedule::Dynamic;
    int block_n = 256, quant_lanes = 8, stages = 4, work_batch = 2;
};

struct BlockwiseScatterTuning {
    std::optional<int> scratch_rows{};
    int num_sms = 0;
    bool warp_schedule = false, force_reuse_smem = false;
    bool balance_short_tails = false;
};

struct CombineTuning {
    bool push = false, preload_routes = false;
};

enum class W4A8InputSchedule { Wait, OverlapWeights, OverlapWeightsUnrollK };

struct Gemm1Tuning {
    std::optional<Tile> tile{};
    std::optional<int> block_m{};
    std::optional<int> pull_ctas{};
    BlockwiseGemm1Tuning blockwise{};
    bool fused_group_quantization = false;
    W4A8InputSchedule input_schedule = W4A8InputSchedule::Wait;
    std::optional<int> pull_group_size{};
    bool rolling_k32 = false;
    bool reuse_quant_row_mapping = false;
};

struct Gemm2Tuning {
    std::optional<Tile> tile{};
    // Optional applicability limits for measured scatter tiles. G1 is unaffected.
    std::optional<int> capacity{};
    bool requires_no_replicas = false;
    BlockwiseScatterTuning blockwise{};
    bool rolling_k32 = false;
};

struct BufferTuning {
    std::optional<int> block_m{};
};

struct TuningConfig {
    TuningWorkload workload;
    std::string profile;
    Gemm1Tuning gemm1;
    Gemm2Tuning gemm2;
    BufferTuning buffer;
    CombineTuning combine{};
    bool cache_group_scales = false;
    bool predecode_weights = false;
};

// These are measured overrides, not complete kernel configurations. Empty
// fields use the family-specific selector. Tokens match exactly unless an
// entry explicitly retains measured buckets with inclusive upper bounds.
struct TuningCase {
    int tokens;
    Gemm1Tuning gemm1{};
    Gemm2Tuning gemm2{};
    BufferTuning buffer{};
    bool preload_routes = false;
    bool cache_group_scales = false;
    bool predecode_weights = false;
};

struct TuningEntry {
    const char* model;
    Precision precision;
    int ranks, experts, topk, hidden, intermediate;
    const char* activation;
    std::initializer_list<TuningCase> cases;
    // A bucket ends at each measured token count. Keep decode and small
    // chunks on their existing selector when prefill sets a lower bound.
    bool token_buckets = false;
    int capacity = 0, num_sms = 0;  // Zero matches any workspace or CU count.
    bool push_combine = false;
    int min_tokens = 0;
};

inline TuningConfig select_tuning(const TuningWorkload& w) {
    TuningConfig result{w, {}, {}, {}, {}};
    using P = Precision;
    static const Tile small16{16, 256, 128, 16, 64, 2};
    static const Tile small32{32, 256, 128, 32, 64, 2};
    static const Tile reuse128{128, 256, 128, 128, 32, 2};
    static const Tile scatter128{128, 256, 128, 64, 64, 2};
    static const Tile channelwise_g1_decode{128, 256, 128, 32, 64, 5};
    // Transport padding remains independent of the GEMM1 compute tile.
    static const std::initializer_list<TuningCase> k3_ep32 = {
        {4, {small16, {}, 36}, {small16}, {16}},    {8, {small16, {}, 36}, {small16}, {16}},
        {16, {small16, {}, 36}, {small16}, {16}},   {32, {small32, {}, 36}, {small32}, {32}},
        {64, {reuse128, {}, 18}, {small32}, {16}},  {128, {reuse128, {}, 18}, {scatter128}, {16}},
        {1024, {reuse128}, {}, {64}}, {2048, {reuse128}, {}, {64}},
        {4096, {reuse128}, {}, {64}},
    };
    static const Tile w4a8_g1_decode{16, 256, 128, 16, 64, 2};
    static const Tile w4a8_g2_decode{16, 256, 128, 16, 64, 2};
    static const Tile w4a8_m16n256s3{16, 256, 128, 16, 64, 3};
    static const Tile w4a8_g1_small{16, 1024, 128, 16, 64, 3};
    static const Tile w4a8_g1_medium{32, 1024, 128, 32, 64, 3};
    static const Tile w4a8_g1_large{64, 1024, 128, 64, 64, 3};
    static const Tile w4a8_g2_small{16, 512, 128, 16, 64, 3};
    static const Tile w4a8_m32n512s3{32, 512, 128, 32, 64, 3};
    static const Tile w4a8_g2_large{64, 512, 128, 64, 64, 3};
    static const Tile w4a8_native160{160, 256, 128, 160, 32, 3};
    // MiMo V3 measurements use 39 CUs and separate decode/prefill workspaces.
    const auto decode_g1 = [](int rows, int pulls, BlockwiseGemm1Tuning policy,
                              PullSchedule schedule = PullSchedule::Compact) {
        policy.pull = schedule;
        policy.stages = 3;
        policy.work_batch = 1;
        return Gemm1Tuning{{}, rows, pulls, policy};
    };
    constexpr int prefill_min_tokens = 256;
    // Leave eight rows of headroom before routing skew forces a second BM128 tile.
    // MiMo V3 has 384 experts and eight routes per token.
    constexpr auto prefill_bm128_limit = [](int ranks) { return 120 * (384 / ranks) / 8; };
    // One queue ticket shares the input readiness check across adjacent N panels.
    const auto prefill_g1 = [](int panels, Gemm1Tuning tuning = {}) {
        tuning.blockwise.work = Gemm1WorkSchedule::DynamicPanelBatch;
        tuning.blockwise.work_batch = panels;
        return tuning;
    };
    const auto scatter = [](Tile tile, BlockwiseScatterTuning policy) {
        return Gemm2Tuning{tile, {}, false, policy};
    };
    static constexpr Tile bm32n256s3{32, 256, 128, 16, 64, 3};
    static constexpr Tile bm32n256s4{32, 256, 128, 16, 64, 4};
    static constexpr Tile bm64n128s3{64, 128, 128, 32, 32, 3};
    static constexpr Tile bm128n256s4{128, 256, 128, 32, 64, 4};
    static constexpr Tile bm128n256s5{128, 256, 128, 32, 64, 5};
    static constexpr Tile bm192n256s3{192, 256, 128, 48, 64, 3};
    static constexpr Tile bm192n256s4{192, 256, 128, 48, 64, 4};
    static constexpr BlockwiseScatterTuning warp_schedule{.warp_schedule = true};
    static constexpr BlockwiseScatterTuning warp_schedule16{
        .scratch_rows = 16, .warp_schedule = true};
    static constexpr BlockwiseGemm1Tuning paired_compact_experts{
        .work = Gemm1WorkSchedule::DynamicSingleTile, .block_n = 128, .quant_lanes = 32};
    static const Tile w4a8_m32n256s3{32, 256, 128, 32, 64, 3};
    static const Gemm1Tuning group128_wide_g1{.tile = w4a8_m32n512s3, .pull_ctas = 18};
    static const Gemm1Tuning group128_fused_g1{.tile = w4a8_m32n256s3, .pull_ctas = 18,
                                               .fused_group_quantization = true};
    static const Gemm1Tuning mimo_ep8_fused{
        .tile = w4a8_m32n256s3, .pull_ctas = 18, .fused_group_quantization = true,
        .rolling_k32 = true};
    // EP32 Verify4 uses the same scatter tile for all three measured batch sizes.
    static const Gemm1Tuning mimo_ep32_verify{
        .tile = Tile{64, 256, 128, 64, 32, 3}, .pull_ctas = 12,
        .fused_group_quantization = true, .rolling_k32 = true};
    static const Gemm2Tuning mimo_ep32_scatter{
        .tile = Tile{64, 256, 128, 64, 32, 4}, .rolling_k32 = true};
    static const Gemm2Tuning mimo_ep8_scatter{
        .tile = Tile{64, 256, 128, 64, 32, 3}, .rolling_k32 = true};
    static const Gemm1Tuning group128_fused_pull18{.pull_ctas = 18, .fused_group_quantization = true};
    static const TuningCase group128_long_k_decode16{
        .tokens = 16, .gemm1 = {.tile = w4a8_m16n256s3, .pull_ctas = 24},
        .gemm2 = {w4a8_m32n256s3}, .preload_routes = true};
    const auto group128_prefill = [](int tokens, bool predecode_weights) {
        const Tile tile = predecode_weights ? Tile{128, 256, 128, 32, 64, 3} : Tile{64, 256, 128, 64, 32, 4};
        return TuningCase{.tokens = tokens, .gemm1 = {.tile = tile, .fused_group_quantization = !predecode_weights},
                          .gemm2 = {tile}, .cache_group_scales = true,
                          .predecode_weights = predecode_weights};
    };
    static const std::initializer_list<TuningCase> mimo_group128_prefill = {
        group128_prefill(1024, false), group128_prefill(2048, true),
        group128_prefill(4096, true), group128_prefill(8192, true)};
    static const TuningEntry entries[] = {
        {"mimo_v3_decode", P::FP8Blockwise, 8, 384, 8, 2048, 5120, "situ",
         {{16, decode_g1(32, 16, paired_compact_experts), scatter(bm32n256s3, warp_schedule)},
          {32, decode_g1(32, 16, paired_compact_experts), scatter(bm32n256s3, warp_schedule)},
          {64, decode_g1(32, 24, {.block_n = 128, .quant_lanes = 16}), scatter(bm32n256s3, warp_schedule)},
          {128, decode_g1(64, 12, {}), scatter({64, 256, 128, 32, 64, 4}, warp_schedule)}}, false, 128, 39},
        {"mimo_v3_decode", P::FP8Blockwise, 16, 384, 8, 2048, 5120, "situ",
         {{16, decode_g1(32, 12, {.block_n = 128, .quant_lanes = 32}),
               scatter(bm32n256s4, warp_schedule)},
          {32, decode_g1(64, 8, {.work = Gemm1WorkSchedule::Static, .quant_lanes = 32}),
               scatter(bm32n256s4, warp_schedule)},
          {64, decode_g1(64, 12, {.work = Gemm1WorkSchedule::Static}),
               scatter({32, 128, 128, 16, 32, 3}, {.warp_schedule = true, .force_reuse_smem = true})},
          {128, decode_g1(64, 12, {.work = Gemm1WorkSchedule::Static}), scatter(bm128n256s4, warp_schedule)}},
         false, 128, 39, true},
        {"mimo_v3_decode", P::FP8Blockwise, 32, 384, 8, 2048, 5120, "situ",
         // Preload local routes ahead of the scatter barrier throughout the
         // measured decode range. Only a full workspace uses balanced G2 tails.
         {{.tokens = 255, .preload_routes = true},
          {.tokens = 256, .gemm2 = {.blockwise = {.balance_short_tails = true}}, .preload_routes = true}},
         true, 256, 39, false, 128},
        {"mimo_v3_decode", P::FP8Blockwise, 32, 384, 8, 2048, 5120, "situ",
         {{16, decode_g1(64, 8, {.quant_lanes = 32}), scatter(bm64n128s3, warp_schedule16)},
          {32, decode_g1(64, 16, {}, PullSchedule::Pipelined),
               scatter(bm64n128s3, warp_schedule16), {}, true},
          {64, decode_g1(64, 12, {.quant_lanes = 16}), scatter(bm64n128s3, {.scratch_rows = 16})},
          {128, {.blockwise = {.quant_lanes = 16}},
                scatter(bm128n256s4, {.num_sms = 32, .warp_schedule = true})}},
         false, 128, 39, true},
        {"mimo_v3_prefill", P::FP8Blockwise, 4, 384, 8, 2048, 5120, "situ",
         {{1024, prefill_g1(4, {.blockwise = {.quant_lanes = 16, .stages = 5}}), {bm128n256s5}},
          {prefill_bm128_limit(4), prefill_g1(2)},
          {2048, prefill_g1(2, {.block_m = 192}), {bm192n256s4}},
          {4096, prefill_g1(2)}, {8192, prefill_g1(2)}},
         true, 0, 39, false, prefill_min_tokens},
        {"mimo_v3_prefill", P::FP8Blockwise, 8, 384, 8, 2048, 5120, "situ",
         {{prefill_bm128_limit(8), prefill_g1(2, {.pull_ctas = 8})},
          {1024, prefill_g1(2, {.block_m = 192, .pull_ctas = 8}), {bm192n256s4}},
          {2048, prefill_g1(2)},
          {4096, prefill_g1(4), {bm192n256s3}},
          {8192, prefill_g1(4, {.pull_ctas = 4}), {bm192n256s3}}},
         true, 8192, 39, false, prefill_min_tokens},
        {"kimi_k3", P::W4A8, 8, 896, 16, 3584, 3072, "situ",
         {{4, {w4a8_g1_decode}, {w4a8_g2_decode}},
          {8, {w4a8_g1_decode}, {w4a8_m16n256s3}},
          {64, {w4a8_g1_decode}, {w4a8_g2_decode}},
          {128, {Tile{32, 512, 128, 32, 64, 3}}, {Tile{32, 256, 128, 32, 64, 3}}},
          {1024},
          {2048, {w4a8_native160}, {w4a8_native160}}}, true},
        {"kimi_k3", P::W4A8, 16, 896, 16, 3584, 3072, "situ",
         {{32, {w4a8_g1_decode}, {w4a8_g2_decode}}}},
        {"kimi_k3", P::W4A8, 16, 896, 16, 3584, 3072, "situ",
         {{16, {w4a8_g1_small}, {w4a8_g2_small}},
          {64, {w4a8_g1_medium}, {w4a8_m32n512s3}},
          {4096, {w4a8_g1_large}, {w4a8_g2_large}}}, true},
        {"kimi_k3", P::W4A8, 32, 896, 16, 3584, 3072, "situ",
         {{8, {Tile{16, 512, 128, 16, 64, 2}, {}, 12}, {w4a8_g2_decode}},
          {16, {Tile{16, 512, 128, 16, 64, 3}}, {w4a8_g2_decode}},
          {32, {Tile{32, 512, 128, 32, 64, 3}, {}, 12}, {Tile{32, 256, 128, 32, 64, 3}}},
          {64, {w4a8_g1_large, {}, 12}, {Tile{64, 256, 128, 64, 64, 2}}},
          {128, {Tile{64, 512, 128, 64, 64, 2}, {}, 12}, {w4a8_g2_large}},
          {4096, {w4a8_g1_large}, {w4a8_g2_large}}}, true},
        {"mimo_v26_pro_group128", P::W4A8Group128, 8, 384, 8, 6144, 2048, "swiglu",
         {{32, {{}, {}, 24}},
          {96, group128_wide_g1, {w4a8_m32n256s3}}, {128, group128_wide_g1, {w4a8_m32n256s3}}}},
        {"mimo_v26_pro_group128", P::W4A8Group128, 8, 384, 8, 6144, 2048, "swiglu", mimo_group128_prefill},
        {"mimo_v26_pro_group128", P::W4A8Group128, 16, 384, 8, 6144, 2048, "swiglu",
         {group128_long_k_decode16,
          {64, group128_wide_g1, {w4a8_m32n256s3}}, {128, {.pull_ctas = 18}}}, false, 0, 39},
        {"mimo_v26_pro_group128", P::W4A8Group128, 32, 384, 8, 6144, 2048, "swiglu",
         {{16, {.tile = w4a8_m16n256s3, .pull_ctas = 24, .input_schedule = W4A8InputSchedule::OverlapWeightsUnrollK},
           {w4a8_m32n256s3}, {}, true},
          {32, {.tile = w4a8_m32n512s3, .pull_ctas = 42, .input_schedule = W4A8InputSchedule::OverlapWeights},
           {w4a8_m32n256s3}, {}, true}, {64, {.pull_ctas = 24}},
          {128, group128_wide_g1, {w4a8_m32n256s3}}}, false, 0, 39},
        // EP8 averages M/6 rows per expert. With BM32, 59 routed M tiles
        // need a fourth GEMM2 pass (59 * 8 > 156 * 3). Use BM64 for
        // scatter while retaining the smaller fused GEMM1 through M176.
        {"mimo_v3_group128", P::W4A8Group128, 8, 384, 8, 2048, 5120, "situ",
         {{176, mimo_ep8_fused, mimo_ep8_scatter},
          {256, {.tile = Tile{64, 128, 128, 64, 32, 3}, .pull_ctas = 12,
                 .pull_group_size = 12, .rolling_k32 = true, .reuse_quant_row_mapping = true}, mimo_ep8_scatter}},
         true, 256, 39, false, 128},
        {"mimo_v3_group128", P::W4A8Group128, 8, 384, 8, 2048, 5120, "situ",
         {{16, {w4a8_m16n256s3}}, {32, {w4a8_m16n256s3}}, {64, {w4a8_m16n256s3}},
          {128, group128_fused_g1, {w4a8_m32n256s3}}}, false, 0, 39},
        {"mimo_v3_group128", P::W4A8Group128, 8, 384, 8, 2048, 5120, "situ", mimo_group128_prefill, false, 0, 39},
        {"mimo_v3_group128", P::W4A8Group128, 16, 384, 8, 2048, 5120, "situ",
         {{16, {w4a8_m16n256s3}}, {32, {w4a8_m16n256s3}, {small16}},
          {64, group128_fused_g1, {w4a8_m32n256s3}}, {128, group128_fused_pull18}}, false, 0, 39},
        {"mimo_v3_group128", P::W4A8Group128, 32, 384, 8, 2048, 5120, "situ",
         {{128, {.tile = w4a8_m32n256s3, .pull_ctas = 12,
                 .fused_group_quantization = true, .rolling_k32 = true}, mimo_ep32_scatter},
          {160, mimo_ep32_verify, mimo_ep32_scatter},
          {256, mimo_ep32_verify, mimo_ep32_scatter}},
         false, 256, 39},
        {"mimo_v3_group128", P::W4A8Group128, 32, 384, 8, 2048, 5120, "situ",
         {{16, {w4a8_m16n256s3}},
          {32, group128_fused_g1, {w4a8_m32n256s3}},
          {64, group128_fused_pull18},
          {128, {.tile = w4a8_m32n256s3, .fused_group_quantization = true}}}, false, 0, 39},

        {"kimi_k3",
         P::W4A16,
         8,
         896,
         16,
         3584,
         3072,
         "situ",
         {{1024, {reuse128}, {}, {64}},
          {2048, {reuse128}, {}, {64}},
          {4096, {reuse128}, {}, {64}}}},
        {"kimi_k3",
         P::W4A16,
         16,
         896,
         16,
         3584,
         3072,
         "situ",
         {{1024, {reuse128}}, {2048, {reuse128}},
          {4096, {reuse128}, {}, {256}}}},
        {"kimi_k3", P::W4A16, 32, 896, 16, 3584, 3072, "situ", k3_ep32},
        {"kimi_k3", P::W4A16, 32, 928, 16, 3584, 3072, "situ", k3_ep32},
        {"minimax_m3",
         P::FP8Channelwise,
         8,
         128,
         4,
         6144,
         3072,
         "swiglu_oai",
         {{32, {channelwise_g1_decode}},
          {64, {channelwise_g1_decode}},
          {128, {channelwise_g1_decode}},
          {1024, {{}, {}, 3}}, {2048, {{}, {}, 3}}, {4096, {{}, {}, 3}}}},
        {"minimax_m3_blockwise",
         P::FP8Blockwise,
         8,
         384,
         4,
         7168,
         5120,
         "swiglu_oai",
         {{32, {{}, 32}, {Tile{32, 256, 128, 16, 64, 3}}},
          {64, {{}, 32}, {Tile{32, 256, 128, 16, 64, 3}}},
          {128, {{}, 32}, {Tile{32, 256, 128, 16, 64, 3}}},
          {1024, {{}, {}, 4}}, {4096, {{}, {}, 4}}}},
        {"minimax_m3_blockwise",
         P::FP8Blockwise,
         16,
         384,
         4,
         7168,
         5120,
         "swiglu_oai",
         {{32, {{}, 32}, {Tile{32, 256, 128, 16, 64, 3}}},
          {64, {{}, 32}, {Tile{32, 256, 128, 16, 64, 3}}},
          {128, {{}, 32}, {Tile{32, 256, 128, 16, 64, 3}}}}},
        {"minimax_m3_blockwise",
         P::FP8Blockwise,
         32,
         384,
         4,
         7168,
         5120,
         "swiglu_oai",
         {{32, {{}, 32}, {Tile{32, 256, 128, 16, 64, 3}}},
          {64, {{}, 32}, {Tile{32, 256, 128, 16, 64, 3}}},
          {1024, {{}, {}, 4}}, {4096, {{}, {}, 3}}}},
        {"glm52",
         P::FP8Channelwise,
         8,
         256,
         8,
         6144,
         2048,
         "swiglu",
         {{32, {{}, 128}, {Tile{128, 256, 128, 32, 64, 4}, 4096, true}},
          {64, {channelwise_g1_decode}},
          {128, {channelwise_g1_decode}},
          {1024, {{}, {}, 9}},
          {2048, {{}, {}, 9}},
          {4096, {{}, {}, 9}}}},
        {"glm53_flash",
         P::FP8Channelwise,
         4,
         288,
         8,
         4096,
         2048,
         "swiglu",
         {{32, {Tile{16, 128, 128, 16, 32, 4}, {}, 3}, {Tile{16, 256, 64, 16, 32, 3}}},
          {64, {Tile{32, 256, 128, 16, 32, 5}, {}, 3}, {Tile{16, 256, 64, 16, 32, 3}}},
          {128, {Tile{32, 256, 128, 16, 32, 5}, {}, 3}, {Tile{32, 256, 64, 32, 64, 4}}},
          {1024, {{}, 128, 6}, {Tile{128, 256, 128, 32, 64, 3}}}, {2048}, {4096}}},
        {"qwen38_flash",
         P::FP8Channelwise,
         4,
         512,
         10,
         2560,
         640,
         "swiglu",
         {{32, {Tile{16, 128, 128, 16, 32, 4}, {}, 6}, {Tile{16, 256, 64, 16, 64, 2}}},
          {64, {Tile{32, 256, 128, 16, 32, 5}, {}, 6}, {Tile{16, 256, 64, 16, 64, 2}}},
          {128, {Tile{32, 256, 128, 16, 32, 5}, {}, 6}, {Tile{16, 256, 64, 16, 64, 2}}},
          {1024, {{}, {}, 9}, {Tile{128, 256, 128, 32, 64, 3}}}, {2048, {{}, {}, 12}}, {4096, {{}, {}, 12}}}},
    };
    for (const auto& entry : entries) {
        if (w.precision != entry.precision || w.ranks != entry.ranks || w.experts != entry.experts ||
            w.topk != entry.topk || w.hidden != entry.hidden || w.intermediate != entry.intermediate ||
            (entry.capacity && w.capacity != entry.capacity))
            continue;
        // Every rank uses the workspace's protocol, even when local kernel choices differ.
        result.combine.push |= entry.push_combine;
        if (w.tokens < entry.min_tokens || !result.profile.empty() || w.activation != entry.activation ||
            (entry.num_sms && w.num_sms != entry.num_sms))
            continue;
        for (const auto& c : entry.cases) {
            if (w.tokens == c.tokens || (entry.token_buckets && w.tokens <= c.tokens)) {
                result.profile = entry.model;
                result.gemm1 = c.gemm1;
                result.gemm2 = c.gemm2;
                result.buffer = c.buffer;
                result.combine.preload_routes = c.preload_routes;
                result.cache_group_scales = c.cache_group_scales;
                result.predecode_weights = c.predecode_weights;
                break;
            }
        }
    }
    return result;
}

} // namespace deep_gemm::mega
