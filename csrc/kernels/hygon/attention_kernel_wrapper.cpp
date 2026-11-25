/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/hygon/attention_kernel_wrapper.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <string>

#include "csrc/kernels/hygon/attention/paged_attention.h"

namespace ksana_llm {

void InvokeDensePrefillCuSeqlens(const size_t* offsets, int32_t* cu_seqlens, size_t offset_count, hipStream_t stream) {
  llm_kernels::hygon::InvokeDensePrefillCuSeqlens(offsets, cu_seqlens, offset_count, stream);
}

// Maps ksana_llm-public dtype aliases (uint16_t = fp16) to DCU kernel element types.
template <typename T>
struct DcuAttenDType {
  using type = T;
};
template <>
struct DcuAttenDType<uint16_t> {
  using type = __half;
};
template <>
struct DcuAttenDType<hip_bfloat16> {
  using type = hip_bfloat16;
};
template <>
struct DcuAttenDType<float> {
  using type = float;
};
template <typename T>
using DcuAT = typename DcuAttenDType<T>::type;

template <typename T>
void InvokeQKRmsNorm(void* qkv_ptr, const void* q_gamma, const void* k_gamma, const float layernorm_eps,
                     const int32_t total_tokens, const int32_t num_heads, const int32_t num_kv_heads,
                     const int32_t head_size, const int64_t* mask, hipStream_t stream) {
  using K = DcuAT<T>;
  llm_kernels::hygon::InvokeQKRmsNorm<K>(qkv_ptr, q_gamma, k_gamma, layernorm_eps, total_tokens, num_heads,
                                         num_kv_heads, head_size, mask, stream);
}

template void InvokeQKRmsNorm<float>(void*, const void*, const void*, const float, const int32_t, const int32_t,
                                     const int32_t, const int32_t, const int64_t*, hipStream_t);
template void InvokeQKRmsNorm<uint16_t>(void*, const void*, const void*, const float, const int32_t, const int32_t,
                                        const int32_t, const int32_t, const int64_t*, hipStream_t);
template void InvokeQKRmsNorm<hip_bfloat16>(void*, const void*, const void*, const float, const int32_t, const int32_t,
                                            const int32_t, const int32_t, const int64_t*, hipStream_t);

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status AttenVarlen(void* qkv_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, void* out, void* seqlen,
                   std::optional<llm_kernels::hygon::RotaryEmbeddingHip>& rotary_embedding, int total_tokens,
                   int max_tokens, size_t total_k_tokens, int batch, int num_heads, int num_kv_heads, int head_size,
                   int stride_size, float k_scale, float v_scale, size_t tensor_para_size, bool is_causal, int rank,
                   int block_size, void** k_list, void** v_list, void* prefix_offsets, void* block_offsets,
                   int layer_index, float layernorm_eps, bool use_qk_norm, void* q_norm_weight, void* k_norm_weight,
                   bool use_cache, hipStream_t stream, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                   int64_t kv_cache_block_num, int max_blocks_per_seq, size_t* without_prefix_offsets,
                   int32_t* precomputed_dense_cu_seqlens, int max_forwarding_tokens, bool no_rope,
                   bool enable_blocked_multi_token_forwarding_kv, bool require_graph_safe_attention,
                   bool use_qwen_paged_fa, bool has_cached_prefix) {
  using K = DcuAT<SCALAR_T>;
  using C = DcuAT<CACHE_T>;
  try {
    const bool succeeded = llm_kernels::hygon::AttenVarlen<K, C, KV_DTYPE>(
        qkv_ptr, rotary_embedding_pos, rotary_embedding_mask, out, seqlen, rotary_embedding, total_tokens, max_tokens,
        total_k_tokens, batch, num_heads, num_kv_heads, head_size, stride_size, k_scale, v_scale, tensor_para_size,
        is_causal, rank, block_size, k_list, v_list, prefix_offsets, block_offsets, layer_index, layernorm_eps,
        use_qk_norm, q_norm_weight, k_norm_weight, use_cache, stream, k_cache_ptr, v_cache_ptr, block_table_ptr,
        kv_cache_block_num, max_blocks_per_seq, without_prefix_offsets, precomputed_dense_cu_seqlens,
        max_forwarding_tokens, no_rope, enable_blocked_multi_token_forwarding_kv, require_graph_safe_attention,
        use_qwen_paged_fa, has_cached_prefix);
    if (!succeeded)
      return Status(RET_NOT_IMPLEMENTED, "DCU AttenVarlen cannot provide the requested attention semantics.");
    return Status();
  } catch (const std::exception& error) {
    return Status(RET_RUNTIME_FAILED, std::string("DCU AttenVarlen failed: ") + error.what());
  }
}
#define INSTANTIATE_ATTEN_VARLEN(T)                                                                                    \
  template Status AttenVarlen<T, T, llm_kernels::utils::KVCacheType::kAuto>(                                           \
      void*, void*, void*, void*, void*, std::optional<llm_kernels::hygon::RotaryEmbeddingHip>&, int, int, size_t,     \
      int, int, int, int, int, float, float, size_t, bool, int, int, void**, void**, void*, void*, int, float, bool,   \
      void*, void*, bool, hipStream_t, void*, void*, int32_t*, int64_t, int, size_t*, int32_t*, int, bool, bool, bool, \
      bool, bool);

INSTANTIATE_ATTEN_VARLEN(float)
INSTANTIATE_ATTEN_VARLEN(uint16_t)
INSTANTIATE_ATTEN_VARLEN(hip_bfloat16)
template Status AttenVarlen<hip_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2>(
    void*, void*, void*, void*, void*, std::optional<llm_kernels::hygon::RotaryEmbeddingHip>&, int, int, size_t, int,
    int, int, int, int, float, float, size_t, bool, int, int, void**, void**, void*, void*, int, float, bool, void*,
    void*, bool, hipStream_t, void*, void*, int32_t*, int64_t, int, size_t*, int32_t*, int, bool, bool, bool, bool,
    bool);
#undef INSTANTIATE_ATTEN_VARLEN

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status InvokePagedAttention(void* out, void* query, void** key_cache_ptrs, void** value_cache_ptrs,
                            void* context_lens_ptr, int max_context_len, hipStream_t stream, void* cache_offsets_ptr,
                            int num_seqs, int num_heads, int head_size, int num_kv_heads, int stride_size,
                            int block_size, float k_scale, float v_scale, int batch, void* rotary_embedding_pos,
                            void* rotary_embedding_mask, int total_tokens,
                            std::optional<llm_kernels::hygon::RotaryEmbeddingHip>& rotary_embedding, void* workspace,
                            float layernorm_eps, bool use_qk_norm, void* q_norm_weight, void* k_norm_weight,
                            size_t work_size, int rank, void* qkv_workspace, void* k_cache_ptr, void* v_cache_ptr,
                            int32_t* block_table_ptr, int64_t kv_cache_block_num, int max_blocks_per_seq, bool no_rope,
                            bool enable_blocked_multi_token_forwarding_kv, bool require_graph_safe_attention,
                            bool use_qwen_paged_fa) {
  using K = DcuAT<SCALAR_T>;
  using C = DcuAT<CACHE_T>;
  try {
    const bool succeeded = llm_kernels::hygon::InvokePagedAttention<K, C, KV_DTYPE>(
        out, query, key_cache_ptrs, value_cache_ptrs, context_lens_ptr, max_context_len, stream, cache_offsets_ptr,
        num_seqs, num_heads, head_size, num_kv_heads, stride_size, block_size, k_scale, v_scale, batch,
        rotary_embedding_pos, rotary_embedding_mask, total_tokens, rotary_embedding, workspace, layernorm_eps,
        use_qk_norm, q_norm_weight, k_norm_weight, work_size, rank, qkv_workspace, k_cache_ptr, v_cache_ptr,
        block_table_ptr, kv_cache_block_num, max_blocks_per_seq, no_rope, enable_blocked_multi_token_forwarding_kv,
        require_graph_safe_attention, use_qwen_paged_fa);
    if (!succeeded)
      return Status(RET_NOT_IMPLEMENTED, "DCU InvokePagedAttention cannot provide the requested attention semantics.");
    return Status();
  } catch (const std::exception& error) {
    return Status(RET_RUNTIME_FAILED, std::string("DCU InvokePagedAttention failed: ") + error.what());
  }
}
#define INSTANTIATE_PAGED_ATTENTION(T)                                                                               \
  template Status InvokePagedAttention<T, T, llm_kernels::utils::KVCacheType::kAuto>(                                \
      void*, void*, void**, void**, void*, int, hipStream_t, void*, int, int, int, int, int, int, float, float, int, \
      void*, void*, int, std::optional<llm_kernels::hygon::RotaryEmbeddingHip>&, void*, float, bool, void*, void*,   \
      size_t, int, void*, void*, void*, int32_t*, int64_t, int, bool, bool, bool, bool);

INSTANTIATE_PAGED_ATTENTION(float)
INSTANTIATE_PAGED_ATTENTION(uint16_t)
INSTANTIATE_PAGED_ATTENTION(hip_bfloat16)
template Status InvokePagedAttention<hip_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2>(
    void*, void*, void**, void**, void*, int, hipStream_t, void*, int, int, int, int, int, int, float, float, int,
    void*, void*, int, std::optional<llm_kernels::hygon::RotaryEmbeddingHip>&, void*, float, bool, void*, void*, size_t,
    int, void*, void*, void*, int32_t*, int64_t, int, bool, bool, bool, bool);
#undef INSTANTIATE_PAGED_ATTENTION

}  // namespace ksana_llm
