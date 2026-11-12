/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once

// FP4 MoE test — reference computation and accuracy verification: FP4 weight
// dequantization on GPU, FP8 quant-dequant, GPU reference MoE forward, and
// cosine-similarity helper.
//
// Expected to be included after the layer/kernel/torch headers from
// wfp4_moe_layer_test.cpp's ENABLE_CUDA block.

#include "wfp4_moe_layer_test_config.h"

namespace ksana_llm {

// ===========================================================================
// FP4 weight dequantization on GPU (torch vectorized ops)
//
// Input:  w_gpu [E, N, K/2] uint8 (FP4 packed, low nibble first)
//         s_gpu [E, N, K/32] uint8 (E8M0 scales)
// Output: [E, N, K] float32 GPU tensor
// Formula: value = Fp4Lut[nibble] * 2^(scale_byte - 127)  per group of 32
//
// Uses standard torch GPU ops (gather, pow, repeat_interleave) — independent
// code path from Humming/Marlin fused FP4 kernels, so still a valid reference.
// ===========================================================================
torch::Tensor DequantFp4WeightGpu(const Tensor& w_gpu, const Tensor& s_gpu, size_t E, size_t N, size_t K) {
  auto u8_opt = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kUInt8);
  auto f32_opt = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kFloat32);

  auto w = torch::from_blob(w_gpu.GetPtr<void>(),
                            {static_cast<int64_t>(E), static_cast<int64_t>(N), static_cast<int64_t>(K / 2)}, u8_opt);
  auto s = torch::from_blob(s_gpu.GetPtr<void>(),
                            {static_cast<int64_t>(E), static_cast<int64_t>(N), static_cast<int64_t>(K / 32)}, u8_opt);

  // FP4 E2M1 LUT
  static const float kFp4Lut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  auto lut = torch::from_blob(const_cast<float*>(kFp4Lut), {16}, torch::TensorOptions().dtype(torch::kFloat32))
                 .to(torch::kCUDA, /*non_blocking=*/true);

  // Split low/high nibbles: [E, N, K/2] -> gather LUT -> [E, N, K/2]
  auto w_i32 = w.to(torch::kInt32);
  auto low = w_i32 & 0xF;                                  // [E, N, K/2]
  auto high = torch::bitwise_right_shift(w_i32, 4) & 0xF;  // [E, N, K/2]

  // LUT lookup via gather, then interleave into [E, N, K]
  auto low_vals = lut.index_select(0, low.reshape(-1))
                      .reshape({static_cast<int64_t>(E), static_cast<int64_t>(N), static_cast<int64_t>(K / 2)});
  auto high_vals = lut.index_select(0, high.reshape(-1))
                       .reshape({static_cast<int64_t>(E), static_cast<int64_t>(N), static_cast<int64_t>(K / 2)});

  // Interleave: result[..., 2*i] = low_vals[..., i], result[..., 2*i+1] = high_vals[..., i]
  auto values = torch::empty({static_cast<int64_t>(E), static_cast<int64_t>(N), static_cast<int64_t>(K)}, f32_opt);
  auto view2 = values.view({static_cast<int64_t>(E), static_cast<int64_t>(N), static_cast<int64_t>(K / 2), 2});
  view2.select(-1, 0).copy_(low_vals);
  view2.select(-1, 1).copy_(high_vals);

  // Scale: 2^(byte - 127), per group of 32
  auto scales = torch::pow(2.0f, s.to(torch::kFloat32) - 127.0f);  // [E, N, K/32]
  scales = scales.repeat_interleave(32, /*dim=*/-1);               // [E, N, K]

  return values * scales;  // [E, N, K] float32 on GPU
}

// ===========================================================================
// FP8 E4M3 quantize-dequantize on GPU (matches Triton _quant_tensor_kernel)
//
// Per-token: scale = max(|x|, 1e-30) / 448
//            x_fp8 = cast_to_fp8_e4m3fn_rne_sat(x / scale)
//            x_dequant = fp8_to_float(x_fp8) * scale
// ===========================================================================
torch::Tensor Fp8QuantDequantGpu(torch::Tensor x) {
  auto absmax = std::get<0>(x.abs().max(-1)).clamp_min(1e-30);
  auto scale = absmax / 448.0f;
  auto x_scaled = x / scale.unsqueeze(-1);
  auto x_fp8 = x_scaled.to(torch::kFloat8_e4m3fn);
  return x_fp8.to(torch::kFloat32) * scale.unsqueeze(-1);
}

// ===========================================================================
#if (defined(HAS_SM120) || defined(HAS_SM120A))
// FP4 E2M1 quantize-dequantize on GPU (matches the Task-9 Triton kernels:
// humming 0.1.13 quant_input, dtype=float4e2m1, per-32 dynamic groups,
// E8M0 scale, no global scale).
//
// Per group of 32 (last dim):
//   absmax = max(|x|, 1e-30); scale_x = absmax / 6
//   e8m0 exponent = ceil-to-power-of-2(scale_x) via the fp32 bit trick
//     (bits + 0x7FFFFF) & 0x7F800000  (exact powers unchanged)
//   s = 2^(exponent - 127)   (always >= scale_x, so |x/s| <= 6 — the e2m1
//                              satfinite clamp never distorts)
//   q = round_to_e2m1_RNE(x / s)   (ties -> even code)
//   x_dequant = q * s
//
// The E2M1 grid is {0, .5, 1, 1.5, 2, 3, 4, 6} (codes 0-7); RNE with
// ties-to-even-code is decided exactly in float64 (the divide by a power of
// two is exact, so comparisons against the grid midpoints are exact).
// ===========================================================================
torch::Tensor Fp4QuantDequantGpu(torch::Tensor x) {
  const int64_t K = x.size(-1);
  KLLM_CHECK_WITH_INFO(K % 32 == 0, fmt::format("Fp4QuantDequantGpu: last dim must be a multiple of 32, got {}", K));

  auto x_g = x.to(torch::kFloat64).view({-1, K / 32, 32});
  auto absmax = std::get<0>(x_g.abs().max(-1)).clamp_min(1e-30).to(torch::kFloat32);  // [R, K/32] f32
  auto scale_x = absmax / 6.0f;  // fp32 division, matches the kernel

  // ceil-pow2 via the kernel's fp32 bit trick: exact powers of two stay,
  // everything else bumps to the next exponent.
  auto bits = scale_x.view(torch::kInt32);
  auto rounded = (bits + 0x7FFFFF) & 0x7F800000;
  auto expo = torch::bitwise_right_shift(rounded, 23).to(torch::kFloat64);
  auto s = torch::pow(2.0, expo - 127.0).to(torch::kFloat64);  // exact power of two
  auto y = x_g / s.unsqueeze(-1);                              // exact in f64 (÷ pow2)

  // E2M1 RNE with ties -> even code, decided exactly in float64.
  // Grid codes 0..7: {0, .5, 1, 1.5, 2, 3, 4, 6}; the midpoint between codes
  // c and c+1 rounds up when c is odd (code c+1 is even), down when c is even.
  static const double kMid[7] = {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0};
  static const double kGrid[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  auto mid_opts = torch::TensorOptions().dtype(torch::kFloat64);
  auto mids = torch::from_blob(const_cast<double*>(kMid), {7}, mid_opts).to(x.device());
  auto grids = torch::from_blob(const_cast<double*>(kGrid), {8}, mid_opts).to(x.device());
  auto tie_w = torch::tensor({0, 1, 0, 1, 0, 1, 0}, torch::TensorOptions().dtype(torch::kInt64).device(x.device()));

  auto y_abs = y.abs().unsqueeze(-1);  // [R, K/32, 32, 1]
  auto m = mids.view({1, 1, 1, 7});
  auto up = (y_abs > m).to(torch::kInt64).sum(-1);                // strict crossings
  auto tie_odd = ((y_abs == m) * tie_w).to(torch::kInt64).sum(-1);  // odd-c midpoints round up
  auto idx = (up + tie_odd).clamp(0, 7);                          // [R, K/32, 32]

  auto mag = grids.index_select(0, idx.reshape(-1)).reshape(idx.sizes());
  auto q = torch::sign(y) * mag;
  auto out = (q * s.unsqueeze(-1)).to(torch::kFloat32);
  return out.view(x.sizes());
}

// ===========================================================================
#endif
// GPU reference FP4 MOE forward — computes from pre-dequantized FP32 weights
//
// Pipeline: TopK gating -> GEMM1 -> SwiGLU(limit) -> GEMM2 -> weighted sum
// For W4A8: activations are FP8-quantized before each GEMM
//
// All ops use standard torch GPU kernels (cuBLAS matmul, element-wise) — a
// completely independent code path from Humming/Marlin fused FP4 kernels.
// Accepts pre-dequantized weights to avoid redundant dequant across token sizes.
// ===========================================================================
torch::Tensor GpuRefFp4MoeForward(const torch::Tensor& w1_dequant, const torch::Tensor& w2_dequant,
                                  const Fp4MoeTestConfig& cfg, torch::Tensor hs_gpu, torch::Tensor gate_gpu,
                                  Fp4Backend backend, torch::Tensor e_score_bias = {}, size_t expert_begin = 0,
                                  size_t expert_end = std::numeric_limits<size_t>::max(), size_t moe_tp_rank = 0,
                                  size_t moe_tp_size = 1, const std::vector<size_t>& weight_experts = {}) {
  size_t E = ComputeExpertsPerRank(cfg);
  const size_t full_N = ComputeInterPerRank(cfg);
  size_t N = full_N / moe_tp_size;
  size_t K = cfg.hidden_size();
  size_t topk = cfg.topk();
  int64_t M = hs_gpu.size(0);

  const float swiglu_limit = cfg.swiglu_limit();

  // 1. TopK gating: both DeepSeek families use sqrtsoftplus scoring.
  auto gate_f32 = gate_gpu.to(torch::kFloat32);
  auto scores = torch::sqrt(torch::nn::functional::softplus(gate_f32));
  torch::Tensor topk_weights;
  torch::Tensor topk_ids;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // When present, correction bias affects expert selection but not weights.
  // Accept either a shared [E] bias or a per-token [M, E] text/VL bias.
  auto scores_with_bias = e_score_bias.defined() ? scores + e_score_bias.to(torch::kFloat32) : scores;
#else
  // SGLang/vLLM semantics: selection uses biased scores, weights use unbiased scores
  auto scores_with_bias = scores + e_score_bias.to(torch::kFloat32).unsqueeze(0);
#endif
  auto topk_result = torch::topk(scores_with_bias, static_cast<int64_t>(topk), /*dim=*/-1, /*largest=*/true,
                                 /*sorted=*/true);
  topk_ids = std::get<1>(topk_result).to(torch::kInt64);                 // [M, topk]
  topk_weights = scores.gather(1, topk_ids);                             // unbiased weights
  topk_weights = topk_weights / topk_weights.sum(-1, /*keepdim=*/true);  // renormalize
  topk_weights = topk_weights * cfg.routed_scaling_factor();             // scale

  // Flatten routing indices for per-expert grouping
  auto flat_ids = topk_ids.reshape(-1);  // [M*topk]
  auto flat_m = torch::arange(M, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt64))
                    .unsqueeze(1)
                    .expand({M, static_cast<int64_t>(topk)})
                    .reshape(-1);  // [M*topk]

  // 2. GEMM1: per-expert batched matmul
  auto x = hs_gpu.to(torch::kFloat32);  // [M, K]
  if (backend == Fp4Backend::kHummingW4A8) {
    x = Fp8QuantDequantGpu(x);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  } else if (backend == Fp4Backend::kHummingW4A4 || backend == Fp4Backend::kHummingFusedW4A4) {
    // Layer quantizes the M token rows once (per-32 groups along K) and
    // gathers them per pair — identical values per pair of a token.
    x = Fp4QuantDequantGpu(x);
#endif
  }
  auto cache1 = torch::zeros({M * static_cast<int64_t>(topk), static_cast<int64_t>(N * 2)},
                             torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
  // Sparse oracle weights are keyed by explicit GLOBAL expert IDs, not rank-local IDs.
  const size_t weight_count = weight_experts.empty() ? E : weight_experts.size();
  for (size_t weight_index = 0; weight_index < weight_count; ++weight_index) {
    const size_t e = weight_experts.empty() ? weight_index : weight_experts[weight_index];
    if (e < expert_begin || e >= expert_end) continue;
    auto mask = (flat_ids == static_cast<int64_t>(e));
    if (!mask.any().item<bool>()) continue;
    auto row_idx = mask.nonzero().squeeze(1);      // [num_rows]
    auto m_idx = flat_m.index_select(0, row_idx);  // [num_rows]
    auto x_e = x.index_select(0, m_idx);           // [num_rows, K]
    // The mathematical partial uses the matching gate/up intermediate slices;
    // router selection/normalization still sees every expert's unbiased score.
    auto weight = w1_dequant[weight_index];
    if (moe_tp_size > 1) {
      const size_t offset = moe_tp_rank * N;
      weight = torch::cat({weight.slice(0, offset, offset + N),
                            weight.slice(0, full_N + offset, full_N + offset + N)}, 0);
    }
    cache1.index_copy_(0, row_idx, x_e.matmul(weight.t()));
  }

  // The fused W4A4 GEMMs store BF16 before activation and reduction.
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  if (backend == Fp4Backend::kHummingW4A4 || backend == Fp4Backend::kHummingFusedW4A4)
    cache1 = cache1.to(torch::kBFloat16).to(torch::kFloat32);
#endif

  // 3. Activation: SwiGLU with limit.
  auto gate_part = cache1.slice(1, 0, static_cast<int64_t>(N));
  auto up_part = cache1.slice(1, static_cast<int64_t>(N), static_cast<int64_t>(N * 2));
  gate_part = torch::clamp_max(gate_part, swiglu_limit);
  up_part = torch::clamp(up_part, -swiglu_limit, swiglu_limit);
  auto cache2 = torch::nn::functional::silu(gate_part) * up_part;  // [M*topk, N]

  // 4. GEMM2: per-expert batched matmul
  auto x2 = cache2;
  if (backend == Fp4Backend::kHummingW4A8) {
    x2 = Fp8QuantDequantGpu(x2);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  } else if (backend == Fp4Backend::kHummingW4A4 || backend == Fp4Backend::kHummingFusedW4A4) {
    x2 = Fp4QuantDequantGpu(x2);
#endif
  }
  auto cache3 = torch::zeros({M * static_cast<int64_t>(topk), static_cast<int64_t>(K)},
                             torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
  // Sparse oracle weights are keyed by explicit GLOBAL expert IDs, not rank-local IDs.
  for (size_t weight_index = 0; weight_index < weight_count; ++weight_index) {
    const size_t e = weight_experts.empty() ? weight_index : weight_experts[weight_index];
    if (e < expert_begin || e >= expert_end) continue;
    auto mask = (flat_ids == static_cast<int64_t>(e));
    if (!mask.any().item<bool>()) continue;
    auto row_idx = mask.nonzero().squeeze(1);
    auto m_idx = flat_m.index_select(0, row_idx);
    auto x2_e = x2.index_select(0, row_idx);  // [num_rows, N]
    auto weight = w2_dequant[weight_index].slice(1, moe_tp_rank * N, (moe_tp_rank + 1) * N);
    cache3.index_copy_(0, row_idx, x2_e.matmul(weight.t()));
  }

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  if (backend == Fp4Backend::kHummingW4A4 || backend == Fp4Backend::kHummingFusedW4A4)
    cache3 = cache3.to(torch::kBFloat16).to(torch::kFloat32);
#endif

  // 5. Final reduce: output[m] = sum_k topk_weights[m,k] * cache3[m*topk+k]
  auto topk_w = topk_weights.reshape({-1, 1});                                               // [M*topk, 1]
  auto weighted = cache3 * topk_w;                                                           // [M*topk, K]
  return weighted.reshape({M, static_cast<int64_t>(topk), static_cast<int64_t>(K)}).sum(1);  // [M, K]
}

// ===========================================================================
// Cosine similarity helper for flattened tensors
// ===========================================================================
inline float CosineSim(const torch::Tensor& a, const torch::Tensor& b) {
  return torch::nn::functional::cosine_similarity(a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)).item<float>();
}

// ===========================================================================
// Accuracy check result for one (backend, token_size) pair
// ===========================================================================
struct AccuracyResult {
  bool passed;
  const BackendSpec* spec;  // which backend (for name/threshold in messages)
  size_t num_tokens;        // M
  float cos_sim;
  bool has_nan;
  float threshold;  // spec->cos_threshold, copied for the failure message
};

// ===========================================================================
// Accuracy verification (TP configs only).
//
// Dequantizes the base FP4 weights to FP32 on GPU, computes the BF16 and/or
// FP8 GPU reference forward for each token size, then compares each selected
// backend's captured output against the matching reference via cosine
// similarity. Returns one AccuracyResult per (backend, token_size) pair in
// row-major order: [backend][token_size] flattened.
//
// Caller is responsible for the GTest assertion (EXPECT_TRUE on result.passed)
// so this header stays free of gtest coupling.
// ===========================================================================
std::vector<AccuracyResult> VerifyAccuracy(const ProcessedWeights& base, const Fp4MoeTestConfig& cfg,
                                           const std::vector<std::vector<torch::Tensor>>& all_outputs,
                                           const std::vector<BackendSpec>& selected_backends,
                                           const torch::Tensor& hs_full, const torch::Tensor& gate_full,
                                           const torch::Tensor& e_score_bias = {}) {
  size_t K = cfg.hidden_size();
  size_t E_local = ComputeExpertsPerRank(cfg);
  size_t N = ComputeInterPerRank(cfg);

  // Dequant FP4 weights to FP32 on GPU for accuracy reference
  torch::Tensor w1_dequant = DequantFp4WeightGpu(base.w1, base.w1_scales, E_local, N * 2, K);  // [E, N*2, K]
  torch::Tensor w2_dequant = DequantFp4WeightGpu(base.w2, base.w2_scales, E_local, K, N);      // [E, K, N]

  // Determine which references are needed
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  bool need_bf16_ref = false, need_fp8_ref = false, need_fp4_ref = false;
#else
  bool need_bf16_ref = false, need_fp8_ref = false;
#endif
  for (const auto& spec : selected_backends) {
    if (spec.needs_fp8_ref)
      need_fp8_ref = true;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    else if (spec.needs_fp4_ref)
      need_fp4_ref = true;
#endif
    else
      need_bf16_ref = true;
  }

  std::vector<AccuracyResult> results;
  results.reserve(selected_backends.size() * GetTokenSizes().size());

  for (size_t i = 0; i < GetTokenSizes().size(); ++i) {
    size_t M = GetTokenSizes()[i];
    auto hs_m = hs_full.slice(0, 0, static_cast<int64_t>(M));
    auto gate_m = gate_full.slice(0, 0, static_cast<int64_t>(M));

#if (defined(HAS_SM120) || defined(HAS_SM120A))
    torch::Tensor ref_bf16, ref_fp8, ref_fp4;
#else
    torch::Tensor ref_bf16, ref_fp8;
#endif
    if (need_bf16_ref) {
      ref_bf16 = GpuRefFp4MoeForward(w1_dequant, w2_dequant, cfg, hs_m, gate_m, Fp4Backend::kMarlin, e_score_bias);
    }
    if (need_fp8_ref) {
      ref_fp8 = GpuRefFp4MoeForward(w1_dequant, w2_dequant, cfg, hs_m, gate_m, Fp4Backend::kHummingW4A8, e_score_bias);
    }
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    if (need_fp4_ref) {
      ref_fp4 = GpuRefFp4MoeForward(w1_dequant, w2_dequant, cfg, hs_m, gate_m, Fp4Backend::kHummingW4A4, e_score_bias);
    }
#endif

    for (size_t b = 0; b < selected_backends.size(); ++b) {
      const auto& spec = selected_backends[b];
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      const torch::Tensor& ref = spec.needs_fp8_ref ? ref_fp8 : (spec.needs_fp4_ref ? ref_fp4 : ref_bf16);
#else
      const auto& ref = spec.needs_fp8_ref ? ref_fp8 : ref_bf16;
#endif
      float cos = CosineSim(all_outputs[b][i], ref);
      bool has_nan = ref.isnan().any().item<bool>() || all_outputs[b][i].isnan().any().item<bool>();
      float threshold = spec.cos_threshold;
      results.push_back({cos > threshold && !has_nan, &spec, M, cos, has_nan, threshold});
    }
  }

  return results;
}

}  // namespace ksana_llm
