/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/dspark_layer.h"

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <infer_ops.h>
#include <infer_ops_fusion.h>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dspark_kernels_launcher.h"

namespace ksana_llm {

namespace xdnn = baidu::xpu::api;

Status DSparkLayer::ForwardCaptureMeanReduce(void* dst, const void* src, int num_tokens, int hc_mult, int hidden_dim,
                                             int64_t dst_pitch_bytes) {
  if (num_tokens == 0) return Status();
  KLLM_CHECK_WITH_INFO(num_tokens > 0 && hc_mult > 0 && hidden_dim > 0,
                       "DSparkCaptureMeanReduce requires positive dimensions");
  const int ret = launch_dspark_capture_mean_reduce(dst, src, num_tokens, hc_mult, hidden_dim, dst_pitch_bytes,
                                                    context_->device->GetPrimaryComputeStream().Get());
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DSparkCaptureMeanReduce failed on Kunlun, ret={}", ret));
  }
  return Status();
}

Status DSparkLayer::ForwardInjectKV(void* kv_in, const void* kv_norm_weight, void* swa_kv_cache,
                                    const int64_t* positions, const void* cos_sin_cache, const int32_t* raw_out_loc,
                                    float norm_eps, int num_tokens, int64_t page_stride, int page_bits,
                                    DataType kv_cache_dtype, int64_t num_blocks) {
  constexpr int64_t kKvHeadSize = 512;
  constexpr int64_t kKvRowBytes = kKvHeadSize * sizeof(::bfloat16);
  constexpr int64_t kWindowSize = 128;
  if (num_tokens == 0) return Status();
  KLLM_CHECK_WITH_INFO(kv_cache_dtype == TYPE_BF16, "DSparkInjectKV on Kunlun requires a BF16 KV cache");
  KLLM_CHECK_WITH_INFO(page_stride >= (int64_t{1} << page_bits) * kKvRowBytes && page_stride % sizeof(uint16_t) == 0,
                       "DSparkInjectKV requires an aligned page stride containing all BF16 token rows");
  KLLM_CHECK_WITH_INFO(num_blocks > 0, "DSparkInjectKV requires a positive pool block count");
  auto* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));
  auto* kv = static_cast<::bfloat16*>(kv_in);
  // M=0 disables the ring write. Normalize and rotate in place, then write to the paged cache.
  int ret = infer_ops::fused_deepseek_v4_window_kv_norm_rope_int8_insert<::bfloat16, ::bfloat16>(
      xctx, kv, static_cast<const ::bfloat16*>(kv_norm_weight), static_cast<const float*>(cos_sin_cache), positions, kv,
      /*k_cache=*/nullptr, /*slot_mapping=*/nullptr, /*cache_row=*/nullptr, num_tokens, /*M=*/0, /*B=*/1,
      /*window_size=*/kWindowSize, /*stride_bytes=*/kKvRowBytes, /*quant_mode=*/0, norm_eps);
  if (ret == 0) {
    const int64_t block_size = int64_t{1} << page_bits;
    ret = infer_ops::reshape_and_cache_cast<::bfloat16, xbfloat16_t, int32_t>(
        xctx, kv, /*v=*/nullptr, static_cast<xbfloat16_t*>(swa_kv_cache), /*v_cache=*/nullptr,
        const_cast<int32_t*>(raw_out_loc), num_tokens, num_blocks, /*num_heads=*/1, /*k_head_size=*/kKvHeadSize,
        /*v_head_size=*/kKvHeadSize, block_size, /*block_stride=*/page_stride / sizeof(uint16_t),
        /*page_stride=*/kKvHeadSize, /*head_stride=*/block_size * kKvHeadSize);
  }
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DSparkInjectKV failed on Kunlun, ret={}", ret));
  }
  return Status();
}

Status DSparkLayer::ForwardMarkovEmbedLookup(void* output, const uint32_t* token_ids, const void* emb_table,
                                             int batch_size, int hidden_dim, int vocab_size) {
  if (batch_size == 0) return Status();
  KLLM_CHECK_WITH_INFO(batch_size > 0 && hidden_dim > 0 && vocab_size > 0,
                       "DSparkMarkovEmbedLookup requires positive dimensions");
  auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(
      context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));
  // Valid token IDs are below the positive int32 vocab_size, so uint32 and int32
  // have identical bits here. The SDK supports int32 indices without a cast buffer.
  const int ret = XpuEmbeddingLookup<bfloat16>(xpuctx, reinterpret_cast<const int32_t*>(token_ids),
                                               static_cast<const bfloat16*>(emb_table), static_cast<bfloat16*>(output),
                                               batch_size, hidden_dim, vocab_size);
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DSparkMarkovEmbedLookup failed on Kunlun, ret={}", ret));
  }
  return Status();
}

Status DSparkLayer::ForwardLogitsAdd(const void* logits, const void* bias, float* out, int batch_size, int vocab_size) {
  if (batch_size == 0) return Status();
  KLLM_CHECK_WITH_INFO(batch_size > 0 && vocab_size > 0, "DSparkLogitsAdd requires positive dimensions");
  const int ret = launch_dspark_logits_add(logits, bias, out, batch_size, vocab_size,
                                           context_->device->GetPrimaryComputeStream().Get());
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DSparkLogitsAdd failed on Kunlun, ret={}", ret));
  }
  return Status();
}

Status DSparkLayer::ForwardConfidence(float* out, const void* hidden, const void* markov_embed, const void* weight,
                                      int batch_size, int hidden_dim, int markov_rank, int out_stride) {
  if (batch_size == 0) return Status();
  KLLM_CHECK_WITH_INFO(batch_size > 0 && hidden_dim > 0 && markov_rank > 0 && out_stride > 0,
                       "DSpark confidence requires positive dimensions and output stride");
  const int ret = launch_dspark_confidence(out, hidden, markov_embed, weight, batch_size, hidden_dim, markov_rank,
                                          out_stride, context_->device->GetPrimaryComputeStream().Get());
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DSpark confidence failed on Kunlun, ret={}", ret));
  }
  return Status();
}

}  // namespace ksana_llm
