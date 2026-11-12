/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#pragma once

#include "flash_sparse_mla_test_common.h"

#include <cstring>

namespace llm_kernels {
namespace nvidia {
namespace test {

struct GoldenResult {
  torch::Tensor output;
  torch::Tensor lse;
};
#if (defined(HAS_SM120) || defined(HAS_SM120A))

// DSV4 footer-layout reference: build a [tokens_total, 512+512] fp32 KV view
// from the footer pool (data 576B/token: 448 fp8 nope + 128B bf16 rope; scale
// footer 8B/token: 7 UE8M0 + pad). Scales are powers of two: 2^(e8m0 - 127).
inline torch::Tensor BuildFooterKv(const torch::Tensor& kcache, int num_blocks, int block_size,
                                   size_t stride_block, int device, cudaStream_t stream) {
  const int d_nope = 448, d_rope = 64;
  auto opts = torch::TensorOptions().device(torch::kCUDA, device);
  auto kc = kcache.view({num_blocks, static_cast<int64_t>(stride_block)});
  auto data = kc.narrow(1, 0, block_size * (d_nope + d_rope * 2))
                  .view({num_blocks, block_size, d_nope + d_rope * 2});
  auto nope = data.narrow(2, 0, d_nope).view(torch::kFloat8_e4m3fn).to(torch::kFloat32);
  auto rope = data.narrow(2, d_nope, d_rope * 2).view(torch::kBFloat16).to(torch::kFloat32);
  // scales: [num_blocks, block_size, 8] uint8 -> UE8M0 exponent
  auto scale_bytes = kc.narrow(1, block_size * (d_nope + d_rope * 2), block_size * 8)
                         .view({num_blocks, block_size, 8});
  auto scales = scale_bytes.to(torch::kFloat32);
  scales = torch::pow(2.0f, scales - 127.0f);
  scales = scales.narrow(2, 0, 7);  // 7 scale groups of 64 nope dims
  // dequant: nope [nb, bs, 7, 64] * scale [nb, bs, 7, 1]
  auto nope_g = nope.view({num_blocks, block_size, 7, 64});
  auto sc_g = scales.unsqueeze(3);
  auto nope_dq = (nope_g * sc_g).reshape({num_blocks, block_size, d_nope});
  auto kv = torch::cat({nope_dq, rope}, 2).reshape({num_blocks * block_size, d_nope + d_rope});
  return kv.contiguous();
}
#endif

inline GoldenResult ComputeGoldenReference(const torch::Tensor& q_fp8, const torch::Tensor& kcache_fp8,
                                           const torch::Tensor& indices, const torch::Tensor& topk_length,
                                           const torch::Tensor& attn_sink, const torch::Tensor& extra_kcache,
                                           const torch::Tensor& extra_indices, const torch::Tensor& extra_topk_length,
                                           int batch_size, int seqlen_q, int num_heads_q, int head_size_k,
                                           int head_size_v, int topk, int block_size, int num_blocks,
                                           int kcache_batch_stride, int extra_num_blocks, int extra_topk,
                                           int extra_kcache_batch_stride, float sm_scale, int device,
                                           cudaStream_t stream) {
  const int d_qk = head_size_k;
  const int d_v = head_size_v;
  const int per_token_stride = kcache_batch_stride / block_size;

  auto q = q_fp8.to(torch::kFloat32);

  auto kcache_data = kcache_fp8.view({num_blocks, block_size, per_token_stride}).narrow(2, 0, d_qk).contiguous();
  auto kcache_flat = kcache_data.view({-1, d_qk});

  auto indices_3d = indices.view({batch_size, seqlen_q, topk});
  auto idx_safe = torch::clamp_min(indices_3d, 0);
  auto gathered_kv = kcache_flat.index_select(0, idx_safe.reshape({-1})).reshape({batch_size, seqlen_q, topk, d_qk});
  auto invalid_mask = (indices_3d == -1);

  if (topk_length.defined() && topk_length.numel() > 0) {
    auto ar = torch::arange(topk, indices.options()).view({1, 1, topk}).expand({batch_size, seqlen_q, topk});
    invalid_mask = invalid_mask | (ar >= topk_length.view({batch_size, seqlen_q, 1}));
  }

  int topk_total = topk;
  if (extra_kcache.defined() && extra_kcache.numel() > 0) {
    int extra_per_token = extra_kcache_batch_stride / block_size;
    auto extra_data = extra_kcache.view({extra_num_blocks, block_size, extra_per_token})
                          .narrow(2, 0, d_qk)
                          .contiguous()
                          .view({-1, d_qk});
    auto extra_indices_3d = extra_indices.view({batch_size, seqlen_q, extra_topk});
    auto extra_gathered = extra_data.index_select(0, torch::clamp_min(extra_indices_3d, 0).reshape({-1}))
                              .reshape({batch_size, seqlen_q, extra_topk, d_qk});
    auto extra_mask = (extra_indices_3d == -1);
    if (extra_topk_length.defined() && extra_topk_length.numel() > 0) {
      auto ear = torch::arange(extra_topk, extra_indices.options())
                     .view({1, 1, extra_topk})
                     .expand({batch_size, seqlen_q, extra_topk});
      extra_mask = extra_mask | (ear >= extra_topk_length.view({batch_size, seqlen_q, 1}));
    }
    gathered_kv = torch::cat({gathered_kv, extra_gathered}, 2);
    invalid_mask = torch::cat({invalid_mask, extra_mask}, 2);
    topk_total = topk + extra_topk;
  }

  gathered_kv = gathered_kv.to(torch::kFloat32).nan_to_num_(0.0);

  auto q_flat = q.view({batch_size * seqlen_q, num_heads_q, d_qk});
  auto kv_flat = gathered_kv.view({batch_size * seqlen_q, topk_total, d_qk});
  auto attn = q_flat.matmul(kv_flat.transpose(1, 2)) * sm_scale;

  auto mask_flat =
      invalid_mask.view({batch_size * seqlen_q, 1, -1}).expand({batch_size * seqlen_q, num_heads_q, topk_total});
  attn.masked_fill_(mask_flat, -INFINITY);

  auto lse = torch::logsumexp(attn, -1);
  auto prob = (attn - lse.unsqueeze(-1)).exp();

  auto output = prob.matmul(kv_flat.narrow(2, 0, d_v));
  output = output.view({batch_size, seqlen_q, num_heads_q, d_v});
  lse = lse.view({batch_size, seqlen_q, num_heads_q});

  if (attn_sink.defined() && attn_sink.numel() > 0) {
    auto attn_sink_narrowed = attn_sink.narrow(0, 0, num_heads_q).view({1, 1, num_heads_q});
    auto factor = (1.0 / (1.0 + (attn_sink_narrowed - lse).exp())).unsqueeze(-1);
    output = output * factor;
  }

  auto lonely = (lse == -INFINITY);
  output.masked_fill_(lonely.unsqueeze(-1).expand({batch_size, seqlen_q, num_heads_q, d_v}), 0.0);
  lse.masked_fill_(lonely, INFINITY);

  return {output.to(torch::kBFloat16), lse.transpose(1, 2)};
}

struct AccuracyResult {
  bool passed;
  float max_abs_err;
  float ref_abs;
  bool has_nan;
  float relative_rms = 0.0f;
};

inline bool IsBf16NaN(__nv_bfloat16 x) {
  uint16_t u16 = 0;
  static_assert(sizeof(uint16_t) == sizeof(__nv_bfloat16));
  std::memcpy(&u16, &x, sizeof(u16));
  constexpr uint16_t kExpMask = 0x7F80u;
  constexpr uint16_t kMantMask = 0x007Fu;
  uint16_t exp = u16 & kExpMask;
  uint16_t mant = u16 & kMantMask;
  return (exp == kExpMask) && (mant != 0);
}

inline AccuracyResult VerifyAccuracy(const LlamaNvidiaFlashSparseMlaTestSuit& fx, const ModelConfig& cfg,
                                     size_t batch_size, size_t seqlen_q, size_t num_heads_q, size_t seqlen_k,
                                     IndicesStrategy idx_strategy, const torch::Tensor& d_out) {
  auto golden = ComputeGoldenReference(
      fx.d_q_fp8, fx.d_kcache_fp8, fx.d_indices, cfg.IsModel1() ? fx.d_topk_length : torch::Tensor(),
      cfg.IsModel1() ? fx.d_attn_sink : torch::Tensor(), cfg.IsModel1() ? fx.d_extra_kcache_fp8 : torch::Tensor(),
      cfg.IsModel1() ? fx.d_extra_indices : torch::Tensor(), cfg.IsModel1() ? fx.d_extra_topk_length : torch::Tensor(),
      static_cast<int>(batch_size), static_cast<int>(seqlen_q), static_cast<int>(num_heads_q),
      static_cast<int>(cfg.head_size_k), static_cast<int>(cfg.head_size_v), static_cast<int>(cfg.topk),
      static_cast<int>(kBlockSize), static_cast<int>(fx.num_blocks), static_cast<int>(fx.kcache_batch_stride_fp8),
      cfg.IsModel1() ? static_cast<int>(fx.extra_num_blocks) : 0, cfg.IsModel1() ? static_cast<int>(cfg.topk) : 0,
      cfg.IsModel1() ? static_cast<int>(fx.kcache_batch_stride_fp8) : 0, fx.softmax_scale, fx.device, fx.stream);
  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(fx.stream));

  auto kernel_out_f32 = d_out.to(torch::kFloat32);
  auto golden_f32 = golden.output.to(torch::kFloat32);
  auto max_abs_err = (kernel_out_f32 - golden_f32).abs().max().item<float>();
  auto ref_abs = golden_f32.abs().max().item<float>();
  constexpr float atol = 0.5f;
  constexpr float rtol = 0.05f;
  bool passed = max_abs_err <= atol || max_abs_err <= rtol * ref_abs;

  auto h_out = d_out.to(torch::kCPU);
  bool has_nan = false;
  for (size_t i = 0; i < batch_size * seqlen_q * num_heads_q * cfg.head_size_v; i++) {
    if (IsBf16NaN(reinterpret_cast<const __nv_bfloat16*>(h_out.data_ptr())[i])) {
      has_nan = true;
      break;
    }
  }
  passed = passed && !has_nan;

  return {passed, max_abs_err, ref_abs, has_nan};
}

#if (defined(HAS_SM120) || defined(HAS_SM120A))
// Footer-layout accuracy check for the kFp8DsMla (DSV4 footer) path. The
// sm120 kernel reads the same pool the fixture fills randomly; the reference
// interprets it with the footer semantics (data + UE8M0 scale footer).
inline AccuracyResult VerifyAccuracyFooter(const LlamaNvidiaFlashSparseMlaTestSuit& fx, const ModelConfig& cfg,
                                           size_t batch_size, size_t seqlen_q, size_t num_heads_q,
                                           size_t seqlen_k, const torch::Tensor& d_out) {
  const int block_size = static_cast<int>(kBlockSize);
  // Compare the arithmetic using the same quantized KV bytes as the kernel.
  // A pre-quantization source reference conflates KV packing error with the
  // FP8/BF16 QK and PV routes under test.
  auto kv = BuildFooterKv(fx.d_kcache, fx.num_blocks, block_size, cfg.kcache_batch_stride, fx.device, fx.stream);
  auto kv_extra = BuildFooterKv(fx.d_extra_kcache, fx.extra_num_blocks, block_size,
                               cfg.kcache_batch_stride, fx.device, fx.stream);

  auto q = fx.d_q.to(torch::kFloat32);  // bf16 [b, s, h, 512]

  auto indices_3d = fx.d_indices.view({static_cast<int64_t>(batch_size), static_cast<int64_t>(seqlen_q),
                                       static_cast<int64_t>(cfg.topk)});
  auto idx_safe = torch::clamp_min(indices_3d, 0);
  auto gathered = kv.index_select(0, idx_safe.reshape({-1}))
                      .reshape({static_cast<int64_t>(batch_size), static_cast<int64_t>(seqlen_q),
                                static_cast<int64_t>(cfg.topk), 512});
  auto mask = (indices_3d == -1);
  auto ar = torch::arange(static_cast<int64_t>(cfg.topk), fx.d_indices.options())
                .view({1, 1, static_cast<int64_t>(cfg.topk)})
                .expand({static_cast<int64_t>(batch_size), static_cast<int64_t>(seqlen_q),
                         static_cast<int64_t>(cfg.topk)});
  mask = mask | (ar >= fx.d_topk_length.view({static_cast<int64_t>(batch_size),
                                              static_cast<int64_t>(seqlen_q), 1}));

  auto extra_idx = fx.d_extra_indices.view({static_cast<int64_t>(batch_size), static_cast<int64_t>(seqlen_q),
                                            static_cast<int64_t>(cfg.topk)});
  auto extra_gathered = kv_extra.index_select(0, torch::clamp_min(extra_idx, 0).reshape({-1}))
                            .reshape({static_cast<int64_t>(batch_size), static_cast<int64_t>(seqlen_q),
                                      static_cast<int64_t>(cfg.topk), 512});
  auto extra_mask = (extra_idx == -1);
  extra_mask = extra_mask | (ar >= fx.d_extra_topk_length.view({static_cast<int64_t>(batch_size),
                                                                static_cast<int64_t>(seqlen_q), 1}));

  auto gathered_all = torch::cat({gathered, extra_gathered}, 2);
  auto mask_all = torch::cat({mask, extra_mask}, 2);
  const int topk_total = static_cast<int>(cfg.topk) * 2;

  auto q_flat = q.view({static_cast<int64_t>(batch_size * seqlen_q), static_cast<int64_t>(num_heads_q), 512});
  auto kv_flat = gathered_all.view({static_cast<int64_t>(batch_size * seqlen_q), topk_total, 512});
  // Q is bf16 [h, 512]: nope 448 + rope 64 (already rope'd fixture data).
  auto attn = q_flat.matmul(kv_flat.transpose(1, 2)) * fx.softmax_scale;
  auto mask_flat = mask_all.view({static_cast<int64_t>(batch_size * seqlen_q), 1, -1})
                       .expand({static_cast<int64_t>(batch_size * seqlen_q),
                                static_cast<int64_t>(num_heads_q), topk_total});
  attn.masked_fill_(mask_flat, -INFINITY);
  auto lse = torch::logsumexp(attn, -1);
  auto prob = (attn - lse.unsqueeze(-1)).exp();
  // Output = P @ V where V = nope(448) ++ rope(64) per candidate (DSV4: D_V=512
  // concatenates nope and rope regions of the gathered KV row).
  auto output = prob.matmul(kv_flat);
  output = output.view({static_cast<int64_t>(batch_size), static_cast<int64_t>(seqlen_q),
                        static_cast<int64_t>(num_heads_q), 512});
  lse = lse.view({static_cast<int64_t>(batch_size), static_cast<int64_t>(seqlen_q),
                  static_cast<int64_t>(num_heads_q)});

  if (fx.d_attn_sink.defined() && fx.d_attn_sink.numel() > 0) {
    auto sink = fx.d_attn_sink.narrow(0, 0, static_cast<int64_t>(num_heads_q))
                    .view({1, 1, static_cast<int64_t>(num_heads_q)});
    auto factor = (1.0 / (1.0 + (sink - lse).exp())).unsqueeze(-1);
    output = output * factor;
  }
  auto lonely = (lse == -INFINITY);
  output.masked_fill_(lonely.unsqueeze(-1)
                          .expand({static_cast<int64_t>(batch_size), static_cast<int64_t>(seqlen_q),
                                   static_cast<int64_t>(num_heads_q), 512}),
                      0.0);

  auto kernel_out_f32 = d_out.to(torch::kFloat32);
  auto golden_f32 = output.to(torch::kFloat32);
  auto max_abs_err = (kernel_out_f32 - golden_f32).abs().max().item<float>();
  auto ref_abs = golden_f32.abs().max().item<float>();
  constexpr float atol = 0.5f;
  constexpr float rtol = 0.05f;
  bool passed = max_abs_err <= atol || max_abs_err <= rtol * ref_abs;
  auto h_out = d_out.to(torch::kCPU);
  bool has_nan = false;
  for (int64_t i = 0; i < h_out.numel(); ++i) {
    if (IsBf16NaN(reinterpret_cast<const __nv_bfloat16*>(h_out.data_ptr())[i])) {
      has_nan = true;
      break;
    }
  }
  passed = passed && !has_nan;
  const float rms_error = (kernel_out_f32 - golden_f32).square().mean().sqrt().item<float>();
  const float rms_reference = golden_f32.square().mean().sqrt().item<float>();
  return {passed, max_abs_err, ref_abs, has_nan, rms_error / std::max(rms_reference, 1e-8f)};
}

#endif
}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
