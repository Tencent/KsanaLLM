/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace llm_kernels::nvidia::moe {

// Persistent / low-latency HBM-bandwidth-optimized W4A8 Decode MoE launcher.
// Reuses existing Humming W4A8 weights (w1/w2), E8M0 scales (w1_scales/w2_scales),
// and per-expert global scales (w1_global_scale/w2_global_scale) in-place with
// zero extra weight memory.

struct DecodeMoePlan {
  int32_t num_active_pairs;
  int32_t num_tiles;
  int32_t tile_m;
  int32_t dp_mn1;
  int32_t sk_mn_blocks1;
  int32_t sk_iters_per_cta1;
  int32_t split_k1;
  int32_t dp_mn2;
  int32_t sk_mn_blocks2;
  int32_t sk_iters_per_cta2;
  int32_t split_k2;
  int32_t num_tiles2;
  int32_t tile_m2;
};

// Maximum decode tokens / experts / pairs supported by the decode-path kernels.
static constexpr int kDecodeMoeMaxTokens = 512;
static constexpr int kDecodeMoeMaxExperts = 1024;
static constexpr int kDecodeMoeMaxPairs = 8192;

// Select compact zero-padding row tile_m matching DecodeWfp4Afp8GemmKernel instantiations.
inline int32_t SelectDecodeTileM(int32_t total_tokens, int32_t topk, int32_t num_experts, int32_t ep_size = 1,
                                 bool has_expert_bias = false) {
  const int64_t denom = std::max<int32_t>(1, ep_size);
  const int64_t est_active = (static_cast<int64_t>(total_tokens) * topk + denom - 1) / denom;
  if (has_expert_bias && ep_size > 1) {
    // Under skewed EP routing across multiple ranks, switch to TileM=16 early.
    if (est_active <= static_cast<int64_t>(num_experts) * 10) return 16;
    return 32;
  }
  // On TP (ep_size <= 1), TileM=8 + Stream-K/wider-N wins decisively through est_active <= num_experts * 4
  // (e.g. M <= 256 for v41_TP4 E=384, M <= 170 for v41_dspark_tp4 E=128).
  if (est_active <= static_cast<int64_t>(num_experts) * 4) return 8;
  if (est_active <= static_cast<int64_t>(num_experts) * 10) return 16;
  return 32;
}

inline int32_t SelectDecodeTileMForGemm2(int32_t total_tokens, int32_t topk, int32_t num_experts, int32_t ep_size,
                                         bool has_expert_bias) {
  return SelectDecodeTileM(total_tokens, topk, num_experts, ep_size, has_expert_bias);
}

// Metadata bytes with worst-case 256B alignment per buffer, matching the decode workspace layout.
inline size_t GetDecodeMoeMetaBytes(size_t max_pairs) {
  const size_t plan_bytes = ((sizeof(DecodeMoePlan) + 255) / 256) * 256;
  // 10 int32_t + 3 float arrays of length max_pairs (all 4-byte elements), each aligned to 256B.
  const size_t arr_bytes = ((max_pairs * sizeof(int32_t) + 255) / 256) * 256;
  return ((255 + plan_bytes + 13 * arr_bytes + 255) / 256) * 256;
}

// Minimum scratch bytes required at runtime for a batch of total_tokens (clamped to kDecodeMoeMaxTokens).
inline size_t GetDecodeMoeRequiredScratchBytes(int64_t total_tokens, int64_t inter_size, int64_t eff_topk,
                                               size_t elem_bytes = 2, bool include_mulsum = false,
                                               int64_t hidden_size = 0) {
  const int64_t clamped_tokens = std::max<int64_t>(1, std::min<int64_t>(total_tokens, kDecodeMoeMaxTokens));
  const size_t max_pairs =
      static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(kDecodeMoeMaxPairs, clamped_tokens * eff_topk)));
  const size_t meta_bytes = GetDecodeMoeMetaBytes(max_pairs);
  const size_t scalar_bytes = std::max<size_t>(1, elem_bytes);
  const size_t n1 = static_cast<size_t>(std::max<int64_t>(1, inter_size)) * 2;
  const size_t cache1_bytes = ((max_pairs * n1 * scalar_bytes + 255) / 256) * 256;
  const size_t pair_out_bytes =
      include_mulsum ? (max_pairs * static_cast<size_t>(std::max<int64_t>(0, hidden_size)) * scalar_bytes) : 0;
  return ((meta_bytes + cache1_bytes + pair_out_bytes + 255) / 256) * 256;
}

// Minimum shared scratch bytes needed by DecodeMoeWorkspaceLayout starting at
// shared_exec_base (which aliases align_gemm1..kernel.tma_descriptors cleanly).
inline size_t GetDecodeMoeMinScratchBytes(int64_t inter_size, int64_t topk, size_t elem_bytes = 2) {
  const size_t max_pairs =
      static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(kDecodeMoeMaxPairs, kDecodeMoeMaxTokens * topk)));
  const size_t meta_bytes = GetDecodeMoeMetaBytes(max_pairs);
  // GEMM1 writes [num_active_pairs, 2 * inter_size] partials of element type T (e.g. BF16=2B, FP32=4B).
  // Keep at least a 32 MiB floor while expanding whenever [max_pairs, 2 * inter_size] exceeds 32 MiB.
  const size_t n1 = static_cast<size_t>(std::max<int64_t>(1, inter_size)) * 2;
  const size_t cache1_bytes = ((max_pairs * n1 * std::max<size_t>(1, elem_bytes) + 255) / 256) * 256;
  const size_t min_partials_bytes = std::max<size_t>(32ULL * 1024ULL * 1024ULL, cache1_bytes);
  return ((meta_bytes + min_partials_bytes + 255) / 256) * 256;
}

template <typename T>
struct DecodeMoeLaunchParams {
  const T* hidden_states = nullptr;
  T* output = nullptr;
  // Optional shared expert: seeds direct output in prep, or is added in the final pair reduction.
  const T* shared_output = nullptr;
  const int32_t* topk_ids = nullptr;
  const float* topk_weights = nullptr;

  // Optional fused softplus-sqrt TopK gating (bypasses separate TopKSoftplusSqrt kernel for M <= kDecodeMoeMaxTokens).
  const void* gating_output = nullptr;
  bool gating_is_fp32 = false;
  const float* e_score_bias = nullptr;
  bool renormalize = true;
  float routed_scaling_factor = 1.0f;

  const void* w1 = nullptr;
  const void* w2 = nullptr;
  const void* w1_scales = nullptr;
  const void* w2_scales = nullptr;
  const float* w1_global_scale = nullptr;
  const float* w2_global_scale = nullptr;

  int32_t total_tokens = 0;
  int32_t hidden_size = 0;
  int32_t inter_size = 0;
  int32_t num_experts = 0;
  int32_t topk = 0;
  int32_t sm_count = 78;
  int32_t ep_size = 1;
  int32_t local_expert_start = 0;
  bool has_expert_bias = false;
  float swiglu_limit = 0.0f;
  // When true, appends 1 synthetic shared-expert activation per token at expert slot `num_experts`
  // with routing weight 1.0f (requires `w1`/`w2` and scales/global_scale to include slot `num_experts`,
  // `ep_size <= 1`, `local_expert_start == 0`, and `num_experts + 1 <= kDecodeMoeMaxExperts`).
  bool absorb_shared_expert = false;

  // Aliasable scratch buffer [align_gemm1 .. end of kernel.tma_descriptors]
  void* scratch_base = nullptr;
  size_t scratch_bytes = 0;
  // Separate FP8 activation & scale workspace
  void* fp8_activation = nullptr;  // [max(M*K1, M*topk*K2)] uint8
  float* fp8_scales = nullptr;     // [M*topk] float (holds act1_scale)

  // Optional per-kernel timing hooks (nullptr in production)
  cudaEvent_t evt_prep_start = nullptr;
  cudaEvent_t evt_prep_end = nullptr;
  cudaEvent_t evt_gemm1_start = nullptr;
  cudaEvent_t evt_gemm1_end = nullptr;
  cudaEvent_t evt_silu_start = nullptr;
  cudaEvent_t evt_silu_end = nullptr;
  cudaEvent_t evt_gemm2_start = nullptr;
  cudaEvent_t evt_gemm2_end = nullptr;
  cudaEvent_t evt_mulsum_start = nullptr;
  cudaEvent_t evt_mulsum_end = nullptr;

  // Optional shape / TileM overrides for microbenchmarking (0 / -1 = auto)
  int32_t force_tile_m = 0;
  int32_t force_tile_m2 = 0;
  int32_t force_kind1 = -1;
  int32_t force_kind2 = -1;
  int32_t force_sk_mode1 = -1;
  int32_t force_sk_mode2 = -1;
  int32_t force_single_prep_max_m = -1;
  int32_t force_mulsum = -1;  // -1 = auto, 0 = direct RedGlobalAddU32, 1 = pair_out + MulSum
};

// Returns true if the decode MoE kernels were launched, false if pre-launch validation failed
// (e.g., null pointers or insufficient scratch_bytes) so the caller can fall back cleanly.
template <typename T>
bool LaunchHummingWfp4Afp8DecodeMoe(const DecodeMoeLaunchParams<T>& p, cudaStream_t stream);

// Weighted token-major prefill output, or already-weighted expert-major decode
// output when pair_indices is supplied. Accumulate routed and shared outputs
// in FP32, converting to the output dtype only when storing the final result.
// weights and pair_indices are mutually exclusive.
template <typename T>
void InvokeHummingMoeFinalize(const T* expert_output, const float* weights, const int32_t* topk_ids,
                              const int32_t* pair_indices, const T* shared_output, T* output, int tokens,
                              int hidden_size, int topk, bool is_ep, cudaStream_t stream);

}  // namespace llm_kernels::nvidia::moe
