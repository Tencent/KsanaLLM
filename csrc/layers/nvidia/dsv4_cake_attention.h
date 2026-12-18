// Copyright 2026 Tencent Inc. All rights reserved.
#pragma once
#if defined(HAS_SM120) || defined(HAS_SM120A)
#include <climits>
#include "csrc/kernels/nvidia/others/flashinfer/main/v2/sparse_mla_sm120/llm_sm120_cake_mla.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/rope.h"
#include "csrc/kernels/nvidia/others/vllm/main/deepseek_v4/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.h"
#include "layers/dsv4_attention_types.h"

namespace ksana_llm {
// Shared Flash/Paged call. Q preparation, cache write, index masks, attention,
// original merge and inverse RoPE all execute on the caller's primary stream.
inline Status ForwardDsv4Cake(const Dsv4AttentionInputs& inputs, Tensor* output,
                              const Dsv4AttentionCapacity& capacity, Tensor* workspace,
                              size_t q_bytes, size_t kernel_bytes, int layer, int heads,
                              int page_bits, int extra_page, size_t extra_stride,
                              const void* cos_sin, bool q_norm, float eps, float scale,
                              cudaStream_t stream) {
  STATUS_CHECK_RETURN(ValidateDsv4Sm120AttentionCapacity(inputs, capacity));
  const size_t tokens = inputs.q->shape[0];
  KLLM_CHECK_WITH_INFO(workspace && workspace->GetTotalBytes() >= q_bytes + kernel_bytes && cos_sin &&
                           inputs.q->dtype == TYPE_BF16 && inputs.kv->dtype == TYPE_BF16 &&
                           inputs.q->GetElementNumber() == tokens * heads * 512 &&
                           inputs.kv->GetElementNumber() >= tokens * 512 &&
                           inputs.raw_out_loc->GetElementNumber() >= tokens,
                       "Cake attention requires BF16 Q/KV and initialized shared workspace");
  const auto& main = *inputs.layer_swa_kv_cache;
  const int64_t blocks = main.GetPtr<int64_t>()[0];
  const int64_t stride = main.GetPtr<int64_t>()[1];
  KLLM_CHECK(blocks > 0 && blocks <= INT_MAX && stride > 0);
  auto* cache = static_cast<uint8_t*>(main.GetPtr<void*>()[2 + layer]);
  auto* q = workspace->GetPtr<uint8_t>();
  auto* positions = inputs.rotary_embedding_pos->GetPtr<int64_t>();
  llm_kernels::nvidia::InvokeFusedQNormRopeKVInsert<llm_kernels::utils::KVCacheType::kNvfp4DsMla>(
      inputs.q->GetPtr<__nv_bfloat16>(), inputs.kv->GetPtr<__nv_bfloat16>(), q, cache, positions,
      static_cast<const __nv_bfloat16*>(cos_sin), inputs.raw_out_loc->GetPtr<int32_t>(),
      eps, static_cast<int>(tokens), heads, stride, page_bits, q_norm, stream, heads);
  const bool prepared = inputs.prepared_swa_indices != nullptr;
  llm_kernels::nvidia::CakeMlaCache primary{
      cache, (prepared ? inputs.prepared_swa_indices : inputs.swa_indices)->GetPtr<int32_t>(),
      prepared ? inputs.prepared_swa_lengths->GetPtr<int32_t>() : nullptr,
      static_cast<int>(inputs.swa_indices->shape[1]), static_cast<int>(blocks), 1 << page_bits,
      static_cast<size_t>(stride)};
  llm_kernels::nvidia::CakeMlaCache extra;
  if (inputs.layer_extra_kv_cache) {
    const auto& pool = *inputs.layer_extra_kv_cache;
    const int64_t count = pool.GetPtr<int64_t>()[0];
    KLLM_CHECK(count > 0 && count <= INT_MAX);
    extra = {static_cast<const uint8_t*>(pool.GetPtr<void*>()[1 + layer * 2]),
             inputs.extra_indices->GetPtr<int32_t>(),
             inputs.extra_topk_length ? inputs.extra_topk_length->GetPtr<int32_t>() : nullptr,
             static_cast<int>(inputs.extra_indices->shape[1]), static_cast<int>(count), extra_page, extra_stride};
  }
  llm_kernels::nvidia::InvokeSm120CakeMla(
      q, primary, extra, static_cast<int>(tokens), heads, scale,
      inputs.attn_sink ? inputs.attn_sink->GetPtr<float>() : nullptr,
      q + q_bytes, kernel_bytes, output->GetPtr<void>(), nullptr, stream);
  llm_kernels::nvidia::fused_qk_rope(
      output->GetPtr<__nv_bfloat16>() + 448, nullptr, cos_sin, positions,
      static_cast<int64_t>(heads) * 512 * 2, 0, 512 * 2, 0, heads, 0,
      static_cast<uint32_t>(tokens), stream, true);
  return Status();
}
}  // namespace ksana_llm
#endif
