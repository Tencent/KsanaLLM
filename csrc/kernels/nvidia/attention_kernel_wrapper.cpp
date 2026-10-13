/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/nvidia/attention_kernel_wrapper.h"

#include <fstream>
#include <iostream>

#include "kernels/nvidia/kernel_wrapper.h"

#include "device/device_types.h"
#include "device/device_utils.h"

#include "kernels/nvidia/flash_attn_cpp_wrapper.h"
#include "utils/singleton.h"

#include "kernels/nvidia/triton_wrapper.h"

#include "csrc/kernels/nvidia/activation/activation.h"
#include "csrc/kernels/nvidia/add/add.h"
#include "csrc/kernels/nvidia/all_reduce/custom_all_reduce.h"
#include "csrc/kernels/nvidia/assemble_tokens_hidden/assemble_tokens_hidden.h"
#include "csrc/kernels/nvidia/attention/flashinfer_attention/flashinfer_prefill.h"
#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention.h"
#include "csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm.h"
#include "csrc/kernels/nvidia/cast/cast.h"
#include "csrc/kernels/nvidia/concat/concat.h"
#include "csrc/kernels/nvidia/embedding/embedding.h"
#include "csrc/kernels/nvidia/expand/expand.h"
#include "csrc/kernels/nvidia/flash_mla/flash_mla.h"
#include "csrc/kernels/nvidia/fused_add_norm/fused_add_norm.h"
#include "csrc/kernels/nvidia/gemm_wrapper/gemm_wrapper.h"
#include "csrc/kernels/nvidia/grouped_topk/grouped_topk.h"
#include "csrc/kernels/nvidia/layernorm/layernorm.h"
#include "csrc/kernels/nvidia/moe_utils/moe_utils.h"
#include "csrc/kernels/nvidia/paged_attention/cache_copy.h"
#include "csrc/kernels/nvidia/paged_attention/cache_copy_flash_attn_layout.h"
#include "csrc/kernels/nvidia/paged_attention/mla_cache_copy.h"
#include "csrc/kernels/nvidia/paged_attention/paged_attention.h"
#include "csrc/kernels/nvidia/permute/permute.h"
#include "csrc/kernels/nvidia/qknorm_rope/fused_qknorm_rope.h"
#include "csrc/kernels/nvidia/samplers/greedy.h"
#include "csrc/utils/nvidia/cuda_fp8_utils.h"

#include "kernels/argmax.h"
#include "kernels/cast.h"

#include "device/nvidia/cuda_utils.h"
#include "utils/logger.h"
#include "utils/search_status.h"

namespace ksana_llm {

// Enables kContextDecodeUseFP8Cache to simulate the effect of KV cache quantization on flash attention,
// intended for use in testing accuracy outcomes only.
bool kContextDecodeUseFP8Cache = []() -> bool {
  const char* val = std::getenv("ContextDecodeUseFP8Cache");
  if (val != nullptr) {
    return true;
  }
  return false;
}();

template <typename T>
void InvokeQKRmsNorm(void* qkv_ptr, const void* q_gamma, const void* k_gamma, const float layernorm_eps,
                     const int32_t total_tokens, const int32_t num_heads, const int32_t num_kv_heads,
                     const int32_t head_size, const int64_t* mask, cudaStream_t stream) {
  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFusedQKVRmsNorm<T>(
      reinterpret_cast<T*>(qkv_ptr), reinterpret_cast<const T*>(qkv_ptr), reinterpret_cast<const T*>(q_gamma),
      reinterpret_cast<const T*>(k_gamma), layernorm_eps, total_tokens, num_heads, num_kv_heads, head_size, mask,
      stream));
}
#define INVOKE_QK_LAYER_NORM(T)                                                                                        \
  template void InvokeQKRmsNorm<T>(void* qkv_ptr, const void* q_gamma, const void* k_gamma, const float layernorm_eps, \
                                   const int32_t total_tokens, const int32_t num_heads, const int32_t num_kv_heads,    \
                                   const int32_t head_size, const int64_t* mask, cudaStream_t stream)
INVOKE_QK_LAYER_NORM(float);
INVOKE_QK_LAYER_NORM(half);
INVOKE_QK_LAYER_NORM(__nv_bfloat16);
#undef INVOKE_QK_LAYER_NORM

// Copy the prefix KV from cache to input tensors.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void InvokeReverseCacheCopy(SCALAR_T* k_dst, SCALAR_T* v_dst, void** k_list, void** v_list, size_t* input_offsets,
                            size_t* prefix_offsets, int* block_offsets, int block_size, int bs, int total_len,
                            int num_heads, int head_size, int stride_size, float k_scale, float v_scale,
                            cudaStream_t stream, bool is_flash_attention_layout) {
  if (is_flash_attention_layout) {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::ReverseCacheCopyFlashAttnLayout<SCALAR_T, CACHE_T, KV_DTYPE>(
        k_dst, v_dst, k_list, v_list, input_offsets, prefix_offsets, block_offsets, block_size, bs, total_len,
        num_heads, head_size, stride_size, k_scale, v_scale, stream));
  } else {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::ReverseCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
        k_dst, v_dst, k_list, v_list, input_offsets, prefix_offsets, block_offsets, block_size, bs, total_len,
        num_heads, head_size, stride_size, k_scale, v_scale, stream));
  }
}

#define INVOKE_REVERSE_CACHE_COPY(SCALAR_T, CACHE_T, KV_DTYPE)                                                         \
  template void InvokeReverseCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(                                                   \
      SCALAR_T * k_dst, SCALAR_T * v_dst, void** k_list, void** v_list, size_t* input_offsets, size_t* prefix_offsets, \
      int* block_offsets, int block_size, int bs, int total_len, int num_heads, int head_size, int stride_size,        \
      float k_scale, float v_scale, cudaStream_t stream, bool is_flash_attention_layout)
INVOKE_REVERSE_CACHE_COPY(float, float, llm_kernels::utils::KVCacheType::kAuto);
INVOKE_REVERSE_CACHE_COPY(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
INVOKE_REVERSE_CACHE_COPY(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
INVOKE_REVERSE_CACHE_COPY(half, half, llm_kernels::utils::KVCacheType::kAuto);
INVOKE_REVERSE_CACHE_COPY(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
INVOKE_REVERSE_CACHE_COPY(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
INVOKE_REVERSE_CACHE_COPY(__nv_bfloat16, __nv_bfloat16, llm_kernels::utils::KVCacheType::kAuto);
#if defined(ENABLE_FP8)
INVOKE_REVERSE_CACHE_COPY(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
INVOKE_REVERSE_CACHE_COPY(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
#endif
#undef INVOKE_REVERSE_CACHE_COPY

// Copy full KV from src(cache blocks) to dst(continuous space) for input preparation of FA3 FP8 inference.
template <typename CACHE_T>
void InvokeFP8WithPrefixReverseCacheCopy(CACHE_T* k_src, CACHE_T* v_src, void** k_list, void** v_list,
                                         size_t* input_offsets, int* block_offsets, int block_size, int bs,
                                         int total_len, int num_heads, int head_size, int stride_size,
                                         size_t size_of_scalar_t, cudaStream_t stream, bool is_flash_attention_layout) {
  if (is_flash_attention_layout) {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::FP8WithPrefixReverseCacheCopyFlashAttnLayout<CACHE_T>(
        k_src, v_src, k_list, v_list, input_offsets, block_offsets, block_size, bs, total_len, num_heads, head_size,
        stride_size, size_of_scalar_t, stream));
  } else {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::FP8WithPrefixReverseCacheCopy<CACHE_T>(
        k_src, v_src, k_list, v_list, input_offsets, block_offsets, block_size, bs, total_len, num_heads, head_size,
        stride_size, size_of_scalar_t, stream));
  }
}

#define INVOKE_FP8_WITH_PREFIX_REVERSE_CACHE_COPY(CACHE_T)                                                           \
  template void InvokeFP8WithPrefixReverseCacheCopy<CACHE_T>(                                                        \
      CACHE_T * k_src, CACHE_T * v_src, void** k_list, void** v_list, size_t* input_offsets, int* block_offsets,     \
      int block_size, int bs, int total_len, int num_heads, int head_size, int stride_size, size_t size_of_scalar_t, \
      cudaStream_t stream, bool is_flash_attention_layout)
INVOKE_FP8_WITH_PREFIX_REVERSE_CACHE_COPY(uint8_t);
#undef INVOKE_FP8_WITH_PREFIX_REVERSE_CACHE_COPY

// Compact E4M3 Q for paged FA3 (strided QKV view -> contiguous workspace).
// Only Draft currently sets allow_paged_fa3.
// Limitation: unit k_scale only; this helper does not emit q/k/v descale.
// Non-unit scale is silently wrong. The dense FA3 path below fills
// k_descale/v_descale when k_scale/v_scale != 1.0.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void PreparePagedFp8Q(torch::Tensor& q_tensor, torch::TensorOptions& cache_options, int total_tokens, int num_heads,
                      int head_size, int stride_size, float k_scale, int rank, void* q_workspace, cudaStream_t stream) {
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
    KLLM_THROW("Paged FA3 does not support FP8 E5M2 KV cache; use E4M3.");
  } else if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
    if constexpr (!std::is_same_v<SCALAR_T, __nv_bfloat16>) {
      KLLM_THROW("Flash Attention 3 only supports BF16 output for FP8 input.");
    } else {
      cache_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kFloat8_e4m3fn);
      torch::Tensor quant_q = torch::from_blob(q_workspace, {total_tokens, num_heads, head_size}, cache_options);
      llm_kernels::nvidia::ConvertToCacheType<SCALAR_T, CACHE_T, KV_DTYPE>(
          reinterpret_cast<SCALAR_T*>(q_tensor.data_ptr()), reinterpret_cast<CACHE_T*>(quant_q.data_ptr()),
          total_tokens, num_heads, head_size, stride_size, num_heads * head_size, k_scale, stream);
      q_tensor = quant_q;
    }
  }
}

// Per-token-per-head dynamic FP8 (E4M3) quantization of Q for the hpc-ops fp8 attention kernels.
// Returns {q_fp8 [total_tokens, num_heads, head_size], q_scale [total_tokens, num_heads] fp32}.
//
// Unlike PreparePagedFp8Q above (which rescales by the static k_scale for FA3), hpc's fp8 kernels
// take Q quantized by its own per-row max and dequantize with the scale handed alongside it, so
// the two are not interchangeable. `q_view` may be a strided view into the fused QKV buffer.
inline std::pair<torch::Tensor, torch::Tensor> QuantizeQToFp8PerTokenPerHead(const torch::Tensor& q_view, int rank) {
  constexpr float kE4m3Max = 448.0f;
  auto fp8_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kFloat8_e4m3fn);
  // clamp_min keeps an all-zero row from producing a 0 scale (-> NaN on dequant).
  torch::Tensor q_scale = (q_view.abs().amax(-1).to(torch::kFloat32) / kE4m3Max).clamp_min(1e-8f).contiguous();
  torch::Tensor q_fp8 = (q_view / q_scale.unsqueeze(-1)).to(fp8_options).contiguous();
  return {q_fp8, q_scale};
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void AttenVarlen(void* qkv_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, void* out, void* seqlen,
                 std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda, int total_tokens,
                 int max_tokens, int batch, int num_heads, int num_kv_heads, int head_size, int stride_size,
                 float k_scale, float v_scale, size_t tensor_para_size, bool is_causal, int rank, int block_size,
                 void** k_list, void** v_list, void* prefix_offsets, void* block_offsets,
                 const std::optional<void*>& alibi_slopes, int layer_index, void* flexible_rotary_embedding_pos_ptr,
                 void* flexible_rotary_embedding_mask_ptr, void* dst_flexible_kv_cache_ptr,
                 void* src_flexible_kv_cache_ptr, void* dst_flexible_token_idx_ptr, void* src_flexible_token_idx_ptr,
                 void* flexible_offset_uint64_ptr, int flexible_len, float layernorm_eps, bool use_qk_norm,
                 void* q_norm_weight, void* k_norm_weight, bool use_cache, cudaStream_t stream, void* k_cache_ptr,
                 void* v_cache_ptr, int32_t* block_table_ptr, int64_t kv_cache_block_num, int max_blocks_per_seq,
                 size_t* without_prefix_offsets, int max_forwarding_tokens, bool enable_qk_pre_norm_before_rotary_pos,
                 bool no_rope, bool attn_temperature_tuning, float attn_scale, size_t floor_scale,
                 bool enable_blocked_multi_token_forwarding_kv, bool use_flashinfer_for_decode, bool use_hpc_attention,
                 bool allow_paged_fa3, void* fp8_q_workspace) {
  // qk norm before rotary position embedding
  bool use_fused_qknorm_rope = false;
  if (enable_qk_pre_norm_before_rotary_pos && q_norm_weight != nullptr && k_norm_weight != nullptr) {
    // Try fused QKNorm+RoPE path: ~4.5x faster for BF16 + head_dim=128 + neox RoPE
    if constexpr (std::is_same_v<SCALAR_T, __nv_bfloat16>) {
      if (!no_rope && rotary_embedding_cuda.has_value() && head_size == 128 &&
          rotary_embedding_cuda->GetRotaryDim() == head_size && rotary_embedding_cuda->GetIsNeox() &&
          rotary_embedding_cuda->GetRotaryEmbeddingType() == llm_kernels::nvidia::RotaryEmbeddingType::DEFAULT) {
        use_fused_qknorm_rope = true;
        void* cos_sin_cache = rotary_embedding_cuda->GetCosSinCache();
        int64_t* positions_ptr = reinterpret_cast<int64_t*>(rotary_embedding_pos);
        int64_t* mask_ptr = reinterpret_cast<int64_t*>(rotary_embedding_mask);
        const int qkv_stride = (num_heads + num_kv_heads * 2) * head_size;
        llm_kernels::nvidia::InvokeFusedQKNormRoPE(qkv_ptr, qkv_ptr, q_norm_weight, positions_ptr, cos_sin_cache,
                                                   total_tokens, num_heads, head_size, layernorm_eps, stream,
                                                   qkv_stride, mask_ptr);
        void* k_ptr = static_cast<char*>(qkv_ptr) + num_heads * head_size * sizeof(SCALAR_T);
        llm_kernels::nvidia::InvokeFusedQKNormRoPE(k_ptr, k_ptr, k_norm_weight, positions_ptr, cos_sin_cache,
                                                   total_tokens, num_kv_heads, head_size, layernorm_eps, stream,
                                                   qkv_stride, mask_ptr);
      }
    }
    if (!use_fused_qknorm_rope) {
      InvokeQKRmsNorm<SCALAR_T>(qkv_ptr, q_norm_weight, k_norm_weight, layernorm_eps, total_tokens, num_heads,
                                num_kv_heads, head_size, reinterpret_cast<int64_t*>(rotary_embedding_mask), stream);
    }
  }
  auto options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(GetTorchDataType<SCALAR_T>());
  auto float32_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kFloat32);
  torch::Tensor qkv_tensor =
      torch::from_blob(qkv_ptr, {total_tokens, (num_heads + num_kv_heads * 2) * head_size}, options);
  auto tt = qkv_tensor.split({num_heads * head_size, num_kv_heads * head_size, num_kv_heads * head_size}, -1);
  auto int_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kInt64);
  torch::Tensor seqlen_tensor = torch::from_blob(seqlen, {batch + 1}, int_options);

  c10::optional<at::Tensor> null_tensor = c10::nullopt;
  c10::optional<const at::Tensor> const_null_tensor = c10::nullopt;

  // rotary embedding
  torch::Tensor q_tensor = tt[0];
  torch::Tensor k_tensor = tt[1];
  torch::Tensor v_tensor = tt[2];
  if (flexible_len != 0) {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::FlexibleReverseCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
        reinterpret_cast<CACHE_T**>(src_flexible_kv_cache_ptr), reinterpret_cast<CACHE_T**>(dst_flexible_kv_cache_ptr),
        reinterpret_cast<int*>(src_flexible_token_idx_ptr), reinterpret_cast<int*>(dst_flexible_token_idx_ptr),
        block_size, layer_index, flexible_len, num_kv_heads, head_size, stride_size, stream));
  }

  // Skip reverse cache copy when FA3 FP8 path will be used, because that path does its own
  // FP8-native copy (InvokeFP8WithPrefixReverseCacheCopy) and would overwrite the result anyway.
  const bool skip_reverse_cache_copy_for_fa3_fp8 = [&]() {
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
      return IsUsingFA3() && !alibi_slopes.has_value();
    }
    return false;
  }();

  if (use_cache && !enable_blocked_multi_token_forwarding_kv && !skip_reverse_cache_copy_for_fa3_fp8) {
    InvokeReverseCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
        reinterpret_cast<SCALAR_T*>(k_tensor.data_ptr()), reinterpret_cast<SCALAR_T*>(v_tensor.data_ptr()), k_list,
        v_list, reinterpret_cast<size_t*>(seqlen), reinterpret_cast<size_t*>(prefix_offsets),
        reinterpret_cast<int*>(block_offsets), block_size, batch, total_tokens, num_kv_heads, head_size, stride_size,
        k_scale, v_scale, stream, /*is_flash_attention_layout*/ use_flashinfer_for_decode);
  }

  if (!no_rope && rotary_embedding_cuda.has_value()) {
    if (flexible_len != 0) {
      // reverse rope for flexible cached tokens, with is_reverse flag setting to true.
      // pass 0 params to use default value
      rotary_embedding_cuda->SetInput(reinterpret_cast<int64_t*>(flexible_rotary_embedding_pos_ptr),
                                      reinterpret_cast<int64_t*>(flexible_rotary_embedding_mask_ptr), nullptr,
                                      k_tensor.data_ptr(), total_tokens, stream, 0, 0, 0, 0, /* is_reverse */ true);
      CUDA_CHECK_LAST_ERROR(rotary_embedding_cuda->Forward<SCALAR_T>());
    }

    if (!use_fused_qknorm_rope) {
      // Regular forward RoPE (skip if fused QKNorm+RoPE already applied it)
      rotary_embedding_cuda->SetInput(reinterpret_cast<int64_t*>(rotary_embedding_pos),
                                      reinterpret_cast<int64_t*>(rotary_embedding_mask), q_tensor.data_ptr(),
                                      k_tensor.data_ptr(), total_tokens, stream);
      CUDA_CHECK_LAST_ERROR(rotary_embedding_cuda->Forward<SCALAR_T>());
    }
  }

  if (!no_rope && use_qk_norm) {
    InvokeQKRmsNorm<SCALAR_T>(qkv_ptr, q_norm_weight, k_norm_weight, layernorm_eps, total_tokens, num_heads,
                              num_kv_heads, head_size, reinterpret_cast<int64_t*>(rotary_embedding_mask), stream);
  }

  if (attn_temperature_tuning) {
    torch::Tensor positions_tensor =
        torch::from_blob(rotary_embedding_pos, {total_tokens}, int_options).to(torch::kFloat32);
    torch::Tensor attn_scale_tensor =
        torch::log(torch::floor((positions_tensor + 1.0f) / static_cast<float>(floor_scale)) + 1.0f) * attn_scale +
        1.0f;
    attn_scale_tensor = attn_scale_tensor.unsqueeze(-1).to(q_tensor.dtype());
    // Notice: attn_scale_tensor and q_tensor's multiplication is fp32 in transformers
    torch::mul_out(q_tensor, q_tensor, attn_scale_tensor);
  }

  if (use_cache) {
    if (enable_blocked_multi_token_forwarding_kv || use_flashinfer_for_decode) {
      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::CacheCopyFlashAttnLayout<SCALAR_T, CACHE_T, KV_DTYPE>(
          reinterpret_cast<SCALAR_T*>(k_tensor.data_ptr()), reinterpret_cast<SCALAR_T*>(v_tensor.data_ptr()), k_list,
          v_list, reinterpret_cast<size_t*>(seqlen), reinterpret_cast<size_t*>(prefix_offsets), without_prefix_offsets,
          reinterpret_cast<int*>(block_offsets), block_size, batch, total_tokens, num_kv_heads, head_size, stride_size,
          k_scale, v_scale, stream,
          /*kv_with_prefix=*/!enable_blocked_multi_token_forwarding_kv && use_flashinfer_for_decode));
    } else {
      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::CacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
          reinterpret_cast<SCALAR_T*>(k_tensor.data_ptr()), reinterpret_cast<SCALAR_T*>(v_tensor.data_ptr()), k_list,
          v_list, reinterpret_cast<size_t*>(seqlen), reinterpret_cast<size_t*>(flexible_offset_uint64_ptr),
          reinterpret_cast<int*>(block_offsets), block_size, batch, total_tokens, num_kv_heads, head_size, stride_size,
          k_scale, v_scale, stream));
    }
  }

  // 统一通过 InvokeMhaVarlenFwd 调用，去掉 flash-attn 版本宏判断
  // 参考 Dao-AILab/flash-attention 的说明：当 out 非空且满足特定条件时会 core dump
  bool seqlenq_ngroups_swapped =
      max_tokens == 1 && num_heads > num_kv_heads && head_size % 8 == 0 && !alibi_slopes.has_value();
  c10::optional<at::Tensor> out_tensor = c10::nullopt;
  if (!seqlenq_ngroups_swapped) {
    out_tensor = torch::from_blob(out, {total_tokens, num_heads, head_size}, options);
  }

  at::Tensor q_tmp_tensor = torch::reshape(q_tensor, {total_tokens, num_heads, head_size});
  c10::optional<at::Tensor> seqused_k = c10::nullopt;
  c10::optional<at::Tensor> alibi_slopes_tensor = c10::nullopt;
  if (alibi_slopes.has_value()) {
    alibi_slopes_tensor = torch::from_blob(alibi_slopes.value(), {num_heads}, float32_options);
  }
  // Enables kContextDecodeUseFP8Cache to simulate the effect of KV cache quantization on flash attention,
  // intended for use in testing accuracy outcomes only.
  if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kAuto) {
    if (kContextDecodeUseFP8Cache) {
      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::ConvertFP8AndBack<SCALAR_T, CACHE_T, KV_DTYPE>(
          reinterpret_cast<SCALAR_T*>(k_tensor.data_ptr()), k_tensor.size(0), k_tensor.size(1), stride_size, k_scale,
          stream));
      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::ConvertFP8AndBack<SCALAR_T, CACHE_T, KV_DTYPE>(
          reinterpret_cast<SCALAR_T*>(v_tensor.data_ptr()), v_tensor.size(0), v_tensor.size(1), stride_size, v_scale,
          stream));
    }
  }

  std::vector<at::Tensor> mha_output;
  if (enable_blocked_multi_token_forwarding_kv) {
    torch::Tensor seqlen_q_tensor = torch::from_blob(without_prefix_offsets, {batch + 1}, int_options);
    torch::Tensor kv_lens_i32 =
        (seqlen_tensor.narrow(0, 1, batch) - seqlen_tensor.narrow(0, 0, batch)).to(torch::kInt32);

    // hpc-ops paged prefill. Reads K/V from the paged cache via block_table. bf16 and fp8_e4m3
    // (per-tensor K/V scale) KV caches are supported; head_size=128, GQA group 4 or 8,
    // block_size 32 or 64. See ResolveUseHpcAttention for how this is selected.
    if (use_hpc_attention) {
      torch::Tensor cu_q_i32 = seqlen_q_tensor.to(torch::kInt32);  // cumulative query offsets {batch+1}
      if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
        KLLM_THROW("hpc-ops attention supports an fp8_e4m3 KV cache, not fp8_e5m2.");
      } else if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
        auto [q_fp8, q_scale_2d] = QuantizeQToFp8PerTokenPerHead(q_tmp_tensor, rank);
        // The fp8 prefill kernel wants the scale as [batch, num_heads, max_seq_q_pad] rather than
        // the packed [total_tokens, num_heads] varlen layout, so scatter it.
        //
        // Done entirely on device: reading seqlen_q_tensor back to host to drive a per-sequence loop
        // would put a stream sync plus `batch` small copy launches in every layer of every step.
        const int max_seq_q_pad = (max_forwarding_tokens + 127) / 128 * 128;
        torch::Tensor q_scale_3d = torch::zeros({batch, num_heads, max_seq_q_pad}, float32_options);
        {
          // Each token's (sequence, position-within-sequence) from the cumulative offsets:
          // searchsorted(cu[1:], t, right=True) is the sequence t belongs to.
          torch::Tensor token_ids = torch::arange(total_tokens, seqlen_q_tensor.options());
          torch::Tensor token_batch = torch::searchsorted(seqlen_q_tensor.narrow(0, 1, batch), token_ids,
                                                          /*out_int32=*/false, /*right=*/true);
          torch::Tensor token_pos = token_ids - seqlen_q_tensor.index_select(0, token_batch);
          // Flat destination of [b, h, pos] in the 3-D scale tensor, for every head at once.
          torch::Tensor head_offsets =
              torch::arange(num_heads, seqlen_q_tensor.options()).mul(max_seq_q_pad).unsqueeze(0);
          torch::Tensor dst = (token_batch * (num_heads * max_seq_q_pad) + token_pos).unsqueeze(1) + head_offsets;
          q_scale_3d.view({-1}).scatter_(0, dst.reshape({-1}), q_scale_2d.reshape({-1}));
        }
        // K/V dequant scales are per-tensor; the kernel reads them from device memory.
        torch::Tensor k_scale_dev = torch::full({1}, k_scale, float32_options);
        torch::Tensor v_scale_dev = torch::full({1}, v_scale, float32_options);
        llm_kernels::nvidia::HpcPagedPrefillAttentionFp8(
            out, q_fp8.data_ptr(), q_scale_3d.data_ptr<float>(), k_scale_dev.data_ptr<float>(),
            v_scale_dev.data_ptr<float>(), k_cache_ptr, v_cache_ptr, block_table_ptr, kv_lens_i32.data_ptr<int32_t>(),
            cu_q_i32.data_ptr<int32_t>(), batch, total_tokens, max_forwarding_tokens, max_seq_q_pad, num_heads,
            num_kv_heads, head_size, block_size, static_cast<int>(kv_cache_block_num), max_blocks_per_seq,
            /*ldq=*/num_heads * head_size, rank, stream);
      } else {
        llm_kernels::nvidia::HpcPagedPrefillAttention(
            out, q_tmp_tensor.data_ptr(), k_cache_ptr, v_cache_ptr, block_table_ptr, kv_lens_i32.data_ptr<int32_t>(),
            cu_q_i32.data_ptr<int32_t>(), batch, total_tokens, max_forwarding_tokens, num_heads, num_kv_heads,
            head_size, block_size, static_cast<int>(kv_cache_block_num), max_blocks_per_seq,
            /*ldq=*/(num_heads + num_kv_heads * 2) * head_size, rank, stream);
      }
      return;
    }

    auto cache_options = options;
    if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kAuto) {
      PreparePagedFp8Q<SCALAR_T, CACHE_T, KV_DTYPE>(q_tmp_tensor, cache_options, total_tokens, num_heads, head_size,
                                                    stride_size, k_scale, rank, fp8_q_workspace, stream);
    }
    // kv_cache[num_blocks, block_size, num_kv_heads, head_size]
    torch::Tensor k_cache_tensor =
        torch::from_blob(k_cache_ptr, {kv_cache_block_num, block_size, num_kv_heads, head_size}, cache_options);
    torch::Tensor v_cache_tensor =
        torch::from_blob(v_cache_ptr, {kv_cache_block_num, block_size, num_kv_heads, head_size}, cache_options);
    auto int32_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(GetTorchDataType<int32_t>());
    c10::optional<at::Tensor> block_table =
        torch::from_blob(block_table_ptr, {batch, max_blocks_per_seq}, int32_options);

    // FA3 paged prefill consumes per-sequence KV lengths via seqused_k. FA2/vLLM ignore it when block_table is set.
    seqused_k = kv_lens_i32;

    MhaVarlenFwdParams params;
    params.q = q_tmp_tensor;
    params.k = k_cache_tensor;
    params.v = v_cache_tensor;
    params.out = out_tensor;
    params.seqlen_q = seqlen_q_tensor.to(torch::kInt32);
    params.seqlen_k = seqlen_tensor.to(torch::kInt32);
    params.seqused_k = seqused_k;
    params.block_table = block_table;
    params.alibi_slopes = alibi_slopes_tensor;
    params.max_seqlen_q = max_forwarding_tokens;
    params.max_seqlen_k = max_tokens;
    params.p_dropout = 0.f;
    params.softmax_scale = 1.0 / sqrt(head_size);
    params.zero_tensors = false;
    params.is_causal = is_causal;
    params.window_size_left = -1;
    params.window_size_right = -1;
    params.softcap = 0.f;
    params.return_softmax = false;
    params.gen = c10::nullopt;
    params.allow_paged_fa3 = allow_paged_fa3;
    mha_output = InvokeMhaVarlenFwd(params);
  } else {
    c10::optional<at::Tensor> block_table = c10::nullopt;  // batch_size x max_num_blocks_per_seq

    // Only use fp8 inference for FA3
    // The architecture check is IsUsingFA3()'s job (it means "FA3 will really be dispatched"), so no
    // SM check is needed here.
    void* k_scale_ptr = nullptr;
    void* v_scale_ptr = nullptr;
    c10::optional<at::Tensor> k_descale = c10::nullopt;
    c10::optional<at::Tensor> v_descale = c10::nullopt;
    // InvokeMhaVarlenFwd will not call FA3 if there is alibi_slopes
    if (IsUsingFA3() && !alibi_slopes.has_value()) {
      if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
        KLLM_THROW("Flash Attention 3 not support fp8_e5m2 KV Cache. Please use fp8_e4m3.");
      } else if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
        if constexpr (!std::is_same<SCALAR_T, __nv_bfloat16>::value) {
          KLLM_THROW("Flash Attention 3 only supports BF16 output for FP8 input.");
        }

        // Quantize Q tensor for E4M3 KV cache type
        KLLM_LOG_DEBUG << "FP8 kv cache and flash attention 3 enabled, using FP8 inference, quantizing q tensor.";

        auto cache_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kFloat8_e4m3fn);
        const size_t quant_qkv_offset = total_tokens * num_heads * head_size * sizeof(SCALAR_T);
        void* const quant_qkv_ptr = out + quant_qkv_offset;
        torch::Tensor quant_qkv_tensor =
            torch::from_blob(quant_qkv_ptr, {total_tokens, (num_heads + num_kv_heads * 2) * head_size}, cache_options);
        auto split_quant_qkv_tensors =
            quant_qkv_tensor.split({num_heads * head_size, num_kv_heads * head_size, num_kv_heads * head_size}, -1);
        torch::Tensor quant_q_tensor = split_quant_qkv_tensors[0];
        torch::Tensor quant_k_tensor = split_quant_qkv_tensors[1];
        torch::Tensor quant_v_tensor = split_quant_qkv_tensors[2];

        // Quant q to cache type
        const float q_scale = k_scale;
        llm_kernels::nvidia::ConvertToCacheType<SCALAR_T, CACHE_T, KV_DTYPE>(
            /*q_src*/ reinterpret_cast<SCALAR_T*>(q_tmp_tensor.data_ptr()),
            /*q_dst*/ reinterpret_cast<CACHE_T*>(quant_q_tensor.data_ptr()), total_tokens, num_heads, head_size,
            stride_size, q_scale, stream);

        // Copy kv from cache
        if (use_cache) {
          InvokeFP8WithPrefixReverseCacheCopy<CACHE_T>(
              reinterpret_cast<CACHE_T*>(quant_k_tensor.data_ptr()),
              reinterpret_cast<CACHE_T*>(quant_v_tensor.data_ptr()), k_list, v_list, reinterpret_cast<size_t*>(seqlen),
              reinterpret_cast<int*>(block_offsets), block_size, batch, total_tokens, num_kv_heads, head_size,
              stride_size, sizeof(SCALAR_T), stream, /*is_flash_attention_layout*/ use_flashinfer_for_decode);
        } else {
          KLLM_THROW("Please enable kv cache to use flash attention 3 fp8 inference.");
        }

        q_tmp_tensor = torch::reshape(quant_q_tensor, {total_tokens, num_heads, head_size});
        k_tensor = torch::reshape(quant_k_tensor, {total_tokens, num_kv_heads, head_size});
        v_tensor = torch::reshape(quant_v_tensor, {total_tokens, num_kv_heads, head_size});

        // FA3 requires scale inputs in [batch = 1, num_heads]
        // qkv_ptr layout: [qkv]
        // out ptr layout: [out] [quant_qkv] [kv scale]
        if (k_scale != 1.0f || v_scale != 1.0f) {
          KLLM_LOG_DEBUG << "Valid kv scale detected, preparing FA3 scale inputs.";
          const size_t scale_k_offset = total_tokens * (num_heads + num_kv_heads * 2) * head_size * sizeof(CACHE_T);
          const size_t scale_v_offset = num_heads * sizeof(float);
          k_scale_ptr = quant_qkv_ptr + scale_k_offset;
          v_scale_ptr = k_scale_ptr + scale_v_offset;
          llm_kernels::nvidia::InvokeFillKVScaleIntoBuffer(k_scale_ptr, v_scale_ptr, &k_scale, &v_scale, num_kv_heads,
                                                           stream);

          const auto scale_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(GetTorchDataType<float>());
          k_descale = torch::from_blob(k_scale_ptr, {1, num_kv_heads}, scale_options);
          v_descale = torch::from_blob(v_scale_ptr, {1, num_kv_heads}, scale_options);
        }
      }
    }

    MhaVarlenFwdParams params;
    params.q = q_tmp_tensor;
    params.k = torch::reshape(k_tensor, {total_tokens, num_kv_heads, head_size});
    params.v = torch::reshape(v_tensor, {total_tokens, num_kv_heads, head_size});
    params.out = out_tensor;
    params.seqlen_q = seqlen_tensor.to(torch::kInt32);
    params.seqlen_k = seqlen_tensor.to(torch::kInt32);
    params.seqused_k = seqused_k;
    params.block_table = block_table;
    params.alibi_slopes = alibi_slopes_tensor;
    params.max_seqlen_q = max_tokens;
    params.max_seqlen_k = max_tokens;
    params.p_dropout = 0.f;
    params.softmax_scale = 1.0 / sqrt(head_size);
    params.zero_tensors = false;
    params.is_causal = is_causal;
    params.window_size_left = -1;
    params.window_size_right = -1;
    params.softcap = 0.f;
    params.return_softmax = false;
    params.gen = c10::nullopt;
    params.q_descale = k_descale;
    params.k_descale = k_descale;
    params.v_descale = v_descale;
    mha_output = InvokeMhaVarlenFwd(params);
  }

  if (seqlenq_ngroups_swapped) {
    KLLM_LOG_DEBUG << "To prevent a core dump when seqlenq_ngroups_swapped is True, set the output tensor to nullptr.";
    at::Tensor& out_data = mha_output[0];
    size_t total_size = out_data.numel() * out_data.element_size();
    CUDA_CHECK(cudaMemcpyAsync(out, out_data.data_ptr(), total_size, cudaMemcpyDeviceToDevice, stream));
  }
}

#define ATTEN_VARLEN(SCALAR_T, CACHE_T, KV_DTYPE)                                                                     \
  template void AttenVarlen<SCALAR_T, CACHE_T, KV_DTYPE>(                                                             \
      void* qkv_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, void* out, void* seqlen,                \
      std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda, int total_tokens,               \
      int max_tokens, int batch, int num_heads, int num_kv_heads, int head_size, int stride_size, float k_scale,      \
      float v_scale, size_t tensor_para_size, bool is_causal, int rank, int block_size, void** k_list, void** v_list, \
      void* prefix_offsets, void* block_offsets, const std::optional<void*>& alibi_slopes, int layer_index,           \
      void* flexible_rotary_embedding_pos_ptr, void* flexible_rotary_embedding_mask_ptr,                              \
      void* dst_flexible_kv_cache_ptr, void* src_flexible_kv_cache_ptr, void* dst_flexible_token_idx_ptr,             \
      void* src_flexible_token_idx_ptr, void* flexible_offset_uint64_ptr, int flexible_len, float layernorm_eps,      \
      bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, bool use_cache, cudaStream_t stream,                \
      void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr, int64_t kv_cache_block_num,                     \
      int max_blocks_per_seq, size_t* without_prefix_offsets, int max_forwarding_tokens,                              \
      bool enable_qk_pre_norm_before_rotary_pos, bool no_rope, bool attn_temperature_tuning, float attn_scale,        \
      size_t floor_scale, bool enable_blocked_multi_token_forwarding_kv, bool use_flashinfer_for_decode,              \
      bool use_hpc_attention, bool allow_paged_fa3, void* fp8_q_workspace);
ATTEN_VARLEN(float, float, llm_kernels::utils::KVCacheType::kAuto);
ATTEN_VARLEN(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
ATTEN_VARLEN(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
ATTEN_VARLEN(half, half, llm_kernels::utils::KVCacheType::kAuto);
ATTEN_VARLEN(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
ATTEN_VARLEN(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
ATTEN_VARLEN(__nv_bfloat16, __nv_bfloat16, llm_kernels::utils::KVCacheType::kAuto);
#if defined(ENABLE_FP8)
ATTEN_VARLEN(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
ATTEN_VARLEN(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
#endif
#undef ATTEN_VARLEN

#define PAGED_ATTENTION(T1, T2, CACHE_T1, CACHE_T2, KV_DTYPE)                                                        \
  template <>                                                                                                        \
  void PagedAttentionOp<T1, CACHE_T1, KV_DTYPE>(                                                                     \
      int num_heads, int head_size, int num_kv_heads, int stride_size, int block_size, float k_scale, float v_scale, \
      void* out, void* q_tensor_ptr, void* key_cache_ptrs, void* value_cache_ptrs, void* cache_offsets_ptr,          \
      void* context_lens_ptr, int max_context_len, int num_seqs, cudaStream_t& stream, void* workspace,              \
      size_t work_size, const float* alibi_slopes_ptr) {                                                             \
    llm_kernels::nvidia::PagedAttentionCuda<T2, CACHE_T2, KV_DTYPE> op;                                              \
    op.SetConfig(num_kv_heads, num_heads, head_size, block_size, stride_size, k_scale, v_scale);                     \
    op.SetInput(reinterpret_cast<T2*>(out), reinterpret_cast<const T2*>(q_tensor_ptr),                               \
                reinterpret_cast<CACHE_T2**>(key_cache_ptrs), reinterpret_cast<CACHE_T2**>(value_cache_ptrs),        \
                reinterpret_cast<const int*>(cache_offsets_ptr), reinterpret_cast<const int*>(context_lens_ptr),     \
                max_context_len, num_seqs, stream, workspace, work_size, alibi_slopes_ptr);                          \
    CUDA_CHECK_LAST_ERROR(op.Forward());                                                                             \
  }
PAGED_ATTENTION(float, float, float, float, llm_kernels::utils::KVCacheType::kAuto);
PAGED_ATTENTION(float, float, uint8_t, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
PAGED_ATTENTION(float, float, uint8_t, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
PAGED_ATTENTION(half, uint16_t, half, uint16_t, llm_kernels::utils::KVCacheType::kAuto);
PAGED_ATTENTION(half, uint16_t, uint8_t, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
PAGED_ATTENTION(half, uint16_t, uint8_t, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
PAGED_ATTENTION(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, llm_kernels::utils::KVCacheType::kAuto);
PAGED_ATTENTION(__nv_bfloat16, __nv_bfloat16, uint8_t, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
PAGED_ATTENTION(__nv_bfloat16, __nv_bfloat16, uint8_t, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
#undef PAGED_ATTENTION

#define FLASHINFER_BATCH_PREFILL_PAGED_ATTENTION(SCALAR_T, KV_DTYPE, IdType)                                         \
  template <>                                                                                                        \
  void FlashinferBatchPrefillPagedAttentionOp<SCALAR_T, KV_DTYPE, IdType>(                                           \
      int num_heads, int head_size, int num_kv_heads, int block_size, void* out, void* q_tensor_ptr,                 \
      void* k_cache_ptr, void* v_cache_ptr, IdType* block_table_ptr, void* context_lens_ptr, int max_blocks_per_seq, \
      int num_seqs, float* alibi_slopes_ptr, bool is_causal, float softmax_scale, void* workspace, size_t work_size, \
      void* flashinfer_extra_workspace, void* page_locked_workspace, bool is_first_layer_on_node,                    \
      cudaStream_t& stream, void* flashinfer_prefill_helper) {                                                       \
    using HelperType = llm_kernels::nvidia::FlashinferBatchPrefillHelper<SCALAR_T, KV_DTYPE, SCALAR_T, IdType>;      \
    if (!flashinfer_prefill_helper) {                                                                                \
      KLLM_THROW("FlashInfer prefill helper is not initialized");                                                    \
    }                                                                                                                \
    auto* op = static_cast<HelperType*>(flashinfer_prefill_helper);                                                  \
    op->Prepare(num_heads, head_size, num_kv_heads, block_size, max_blocks_per_seq, num_seqs, q_tensor_ptr, out,     \
                context_lens_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr, alibi_slopes_ptr, is_causal,            \
                softmax_scale, workspace, work_size, flashinfer_extra_workspace, page_locked_workspace,              \
                is_first_layer_on_node, stream);                                                                     \
    CUDA_CHECK_LAST_ERROR(op->Forward());                                                                            \
  }

#if defined(ENABLE_FP8)
FLASHINFER_BATCH_PREFILL_PAGED_ATTENTION(half, llm_kernels::utils::KVCacheType::kFp8E5M2, int32_t)
FLASHINFER_BATCH_PREFILL_PAGED_ATTENTION(half, llm_kernels::utils::KVCacheType::kFp8E4M3, int32_t)
FLASHINFER_BATCH_PREFILL_PAGED_ATTENTION(__nv_bfloat16, llm_kernels::utils::KVCacheType::kFp8E5M2, int32_t)
FLASHINFER_BATCH_PREFILL_PAGED_ATTENTION(__nv_bfloat16, llm_kernels::utils::KVCacheType::kFp8E4M3, int32_t)
#endif
FLASHINFER_BATCH_PREFILL_PAGED_ATTENTION(half, llm_kernels::utils::KVCacheType::kAuto, int32_t)
FLASHINFER_BATCH_PREFILL_PAGED_ATTENTION(__nv_bfloat16, llm_kernels::utils::KVCacheType::kAuto, int32_t)
#undef FLASHINFER_BATCH_PREFILL_PAGED_ATTENTION

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void InvokePagedAttention(void* output_ptr, void* query_ptr, void** key_cache_ptrs, void** value_cache_ptrs,
                          void* context_lens_ptr, int max_context_len, cudaStream_t stream, void* cache_offsets_ptr,
                          int seqs_num, int num_heads, int head_size, int num_kv_heads, int stride_size, int block_size,
                          float k_scale, float v_scale, int batch, void* rotary_embedding_pos,
                          void* rotary_embedding_mask, int total_tokens,
                          std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda,
                          void* workspace_ptr, float layernorm_eps, bool use_qk_norm, void* q_norm_weight,
                          void* k_norm_weight, size_t work_size, int rank, const std::optional<void*>& alibi_slopes,
                          void* qkv_workspace, void* flashinfer_extra_workspace, void* page_locked_workspace,
                          void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr, int64_t kv_cache_block_num,
                          int max_blocks_per_seq, bool enable_qk_pre_norm_before_rotary_pos, bool no_rope,
                          bool attn_temperature_tuning, float attn_scale, size_t floor_scale,
                          bool enable_blocked_multi_token_forwarding_kv, bool is_first_layer_on_node,
                          bool use_flashinfer_for_decode, bool use_hpc_attention, bool allow_paged_fa3,
                          void* fp8_q_workspace, void* flashinfer_prefill_helper) {
  // qk norm before rotary position embedding for paged attention
  bool use_fused_qknorm_rope_paged = false;
  if (enable_qk_pre_norm_before_rotary_pos && q_norm_weight != nullptr && k_norm_weight != nullptr) {
    // Try fused QKNorm+RoPE path for decode
    if constexpr (std::is_same_v<SCALAR_T, __nv_bfloat16>) {
      if (!no_rope && rotary_embedding_cuda.has_value() && head_size == 128 &&
          rotary_embedding_cuda->GetRotaryDim() == head_size && rotary_embedding_cuda->GetIsNeox() &&
          rotary_embedding_cuda->GetRotaryEmbeddingType() == llm_kernels::nvidia::RotaryEmbeddingType::DEFAULT) {
        use_fused_qknorm_rope_paged = true;
        void* cos_sin_cache = rotary_embedding_cuda->GetCosSinCache();
        int64_t* positions_ptr = reinterpret_cast<int64_t*>(rotary_embedding_pos);
        int64_t* mask_ptr = reinterpret_cast<int64_t*>(rotary_embedding_mask);
        const int qkv_stride = (num_heads + num_kv_heads * 2) * head_size;
        llm_kernels::nvidia::InvokeFusedQKNormRoPE(query_ptr, query_ptr, q_norm_weight, positions_ptr, cos_sin_cache,
                                                   total_tokens, num_heads, head_size, layernorm_eps, stream,
                                                   qkv_stride, mask_ptr);
        void* k_ptr = static_cast<char*>(query_ptr) + num_heads * head_size * sizeof(SCALAR_T);
        llm_kernels::nvidia::InvokeFusedQKNormRoPE(k_ptr, k_ptr, k_norm_weight, positions_ptr, cos_sin_cache,
                                                   total_tokens, num_kv_heads, head_size, layernorm_eps, stream,
                                                   qkv_stride, mask_ptr);
      }
    }
    if (!use_fused_qknorm_rope_paged) {
      InvokeQKRmsNorm<SCALAR_T>(query_ptr, q_norm_weight, k_norm_weight, layernorm_eps, total_tokens, num_heads,
                                num_kv_heads, head_size, reinterpret_cast<int64_t*>(rotary_embedding_mask), stream);
    }
  }
  auto options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(GetTorchDataType<SCALAR_T>());
  auto float32_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kFloat32);
  auto int_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kInt64);
  torch::Tensor qkv_tensor =
      torch::from_blob(query_ptr, {total_tokens, (num_heads + num_kv_heads * 2) * head_size}, options);
  auto tt = qkv_tensor.split({num_heads * head_size, num_kv_heads * head_size, num_kv_heads * head_size}, -1);

  torch::Tensor q_tensor = tt[0];
  torch::Tensor k_tensor = tt[1];
  torch::Tensor v_tensor = tt[2];
  void* q_tensor_ptr = q_tensor.data_ptr();
  void* k_tensor_ptr = k_tensor.data_ptr();
  void* v_tensor_ptr = v_tensor.data_ptr();

  if (!no_rope && rotary_embedding_cuda.has_value() && !use_fused_qknorm_rope_paged) {
    rotary_embedding_cuda->SetInput(reinterpret_cast<int64_t*>(rotary_embedding_pos),
                                    reinterpret_cast<int64_t*>(rotary_embedding_mask), q_tensor_ptr, k_tensor_ptr,
                                    total_tokens, stream);
    CUDA_CHECK_LAST_ERROR(rotary_embedding_cuda->Forward<SCALAR_T>());
  }
  if (!no_rope && use_qk_norm) {
    InvokeQKRmsNorm<SCALAR_T>(query_ptr, q_norm_weight, k_norm_weight, layernorm_eps, total_tokens, num_heads,
                              num_kv_heads, head_size, reinterpret_cast<int64_t*>(rotary_embedding_mask), stream);
  }

  if (attn_temperature_tuning) {
    torch::Tensor positions_tensor =
        torch::from_blob(rotary_embedding_pos, {total_tokens}, int_options).to(torch::kFloat32);
    torch::Tensor attn_scale_tensor =
        torch::log(torch::floor((positions_tensor + 1.0f) / static_cast<float>(floor_scale)) + 1.0f) * attn_scale +
        1.0f;
    attn_scale_tensor = attn_scale_tensor.unsqueeze(-1).to(q_tensor.dtype());
    // Notice: attn_scale_tensor and q_tensor's multiplication is fp32 in transformers
    torch::mul_out(q_tensor, q_tensor, attn_scale_tensor);
  }

  if (enable_blocked_multi_token_forwarding_kv || use_flashinfer_for_decode) {
    // FlashInfer uses the same kv_layout as FlashAttention.
    // Calculate q_seq_len dynamically to support multi-token decode (e.g., MTP verification phase)
    const size_t q_seq_len = (batch > 0) ? total_tokens / batch : 1;
    KLLM_CHECK_WITH_INFO(total_tokens == q_seq_len * batch,
                         "Page attention requires uniform q_seq_len across batch, got total_tokens=" +
                             std::to_string(total_tokens) + ", batch=" + std::to_string(batch));
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::CachePosCopyFlashAttnLayout<SCALAR_T, CACHE_T, KV_DTYPE>(
        reinterpret_cast<SCALAR_T*>(k_tensor_ptr), reinterpret_cast<SCALAR_T*>(v_tensor_ptr), key_cache_ptrs,
        value_cache_ptrs, reinterpret_cast<int*>(context_lens_ptr), reinterpret_cast<int*>(cache_offsets_ptr),
        block_size, batch, q_seq_len, num_kv_heads, head_size, stride_size, k_scale, v_scale, stream));
  } else {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::CachePosCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
        reinterpret_cast<SCALAR_T*>(k_tensor_ptr), reinterpret_cast<SCALAR_T*>(v_tensor_ptr), key_cache_ptrs,
        value_cache_ptrs, reinterpret_cast<int*>(context_lens_ptr), reinterpret_cast<int*>(cache_offsets_ptr),
        block_size, batch, total_tokens, num_kv_heads, head_size, stride_size, k_scale, v_scale, stream));
  }

  // hpc-ops paged decode. bf16 and fp8_e4m3 (per-tensor K/V scale) KV caches are supported;
  // head_size=128, GQA group 4 or 8, block_size 32 or 64. Decode q_seq_len (1 + mtp_step_num) is at
  // most 3 for bf16 and 4 for fp8_e4m3 — see ResolveUseHpcAttention, which holds both the explicit
  // and the auto path to all of these. Assumes the flashattn KV layout, i.e.
  // enable_blocked_multi_token_forwarding_kv or use_flashinfer_for_decode.
  if (use_hpc_attention) {
    const int q_seq_len = (batch > 0) ? total_tokens / batch : 1;
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
      KLLM_THROW("hpc-ops attention supports an fp8_e4m3 KV cache, not fp8_e5m2.");
    } else if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
      // Q is a strided view into the fused QKV buffer; quantize it into a contiguous fp8 buffer.
      const int qkv_stride = (num_heads + num_kv_heads * 2) * head_size;
      torch::Tensor q_view =
          torch::from_blob(query_ptr, {total_tokens, num_heads, head_size},
                           {static_cast<int64_t>(qkv_stride), static_cast<int64_t>(head_size), 1}, options);
      auto [q_fp8, q_scale] = QuantizeQToFp8PerTokenPerHead(q_view, rank);
      // K/V dequant scales are per-tensor; the kernel reads them from device memory.
      torch::Tensor k_scale_dev = torch::full({1}, k_scale, float32_options);
      torch::Tensor v_scale_dev = torch::full({1}, v_scale, float32_options);
      llm_kernels::nvidia::HpcPagedDecodeAttentionFp8(
          output_ptr, q_fp8.data_ptr(), q_scale.data_ptr<float>(), k_scale_dev.data_ptr<float>(),
          v_scale_dev.data_ptr<float>(), k_cache_ptr, v_cache_ptr, block_table_ptr,
          reinterpret_cast<const int*>(context_lens_ptr), batch, q_seq_len, num_heads, num_kv_heads, head_size,
          block_size, max_blocks_per_seq, static_cast<int>(kv_cache_block_num),
          /*qscale_pad_stride=*/static_cast<int>(q_scale.stride(0)), /*ldq=*/num_heads * head_size,
          is_first_layer_on_node, rank, stream);
    } else {
      llm_kernels::nvidia::HpcPagedDecodeAttention(output_ptr, q_tensor_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr,
                                                   reinterpret_cast<const int*>(context_lens_ptr), batch, q_seq_len,
                                                   num_heads, num_kv_heads, head_size, block_size, max_blocks_per_seq,
                                                   static_cast<int>(kv_cache_block_num),
                                                   (num_heads + num_kv_heads * 2) * head_size, rank, stream);
    }
    return;
  }

  if (use_flashinfer_for_decode) {
    // When enable_blocked_multi_token_forwarding_kv is also set as true, FlashInfer backend takes precedence over
    // FlashAttention.
    const float* alibi_slopes_ptr =
        reinterpret_cast<const float*>(alibi_slopes.has_value() ? alibi_slopes.value() : nullptr);
    if constexpr (std::is_same<SCALAR_T, float>::value) {
      KLLM_THROW("FlashInfer only supports fp16/bfloat16 input and output!");
    }
    if (alibi_slopes_ptr != nullptr) {
      KLLM_THROW("FlashInfer does not support alibi slopes!");
    }
    // TODO(ryanyhuang): 支持 FlashInfer decode 路径的非 1.0 k_scale / v_scale，并在支持后移除上层配置防呆。
    FlashinferBatchPrefillPagedAttentionOp<SCALAR_T, KV_DTYPE, int32_t>(
        num_heads, head_size, num_kv_heads, block_size, output_ptr, q_tensor_ptr, k_cache_ptr, v_cache_ptr,
        block_table_ptr, context_lens_ptr, max_blocks_per_seq, seqs_num, nullptr, false, 1.0 / sqrt(head_size),
        workspace_ptr, work_size, flashinfer_extra_workspace, page_locked_workspace, is_first_layer_on_node, stream,
        flashinfer_prefill_helper);
  } else if (enable_blocked_multi_token_forwarding_kv) {
    auto cache_options = options;
    // Calculate q_seq_len dynamically to support multi-token decode (e.g., MTP verification phase)
    const size_t q_seq_len = (batch > 0) ? total_tokens / batch : 1;
    q_tensor = q_tensor.reshape({total_tokens, num_heads, head_size});
    if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kAuto) {
      PreparePagedFp8Q<SCALAR_T, CACHE_T, KV_DTYPE>(q_tensor, cache_options, total_tokens, num_heads, head_size,
                                                    stride_size, k_scale, rank, fp8_q_workspace, stream);
    }
    // kv_cache[num_blocks, 2, block_size, num_kv_heads, head_size]
    torch::Tensor k_cache_tensor =
        torch::from_blob(k_cache_ptr, {kv_cache_block_num, block_size, num_kv_heads, head_size}, cache_options);
    torch::Tensor v_cache_tensor =
        torch::from_blob(v_cache_ptr, {kv_cache_block_num, block_size, num_kv_heads, head_size}, cache_options);
    auto int32_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(GetTorchDataType<int32_t>());
    c10::optional<at::Tensor> block_table_tensor =
        torch::from_blob(block_table_ptr, {batch, max_blocks_per_seq}, int32_options);
    c10::optional<const at::Tensor> seqlens_k_tensor =
        c10::optional<const at::Tensor>(torch::from_blob(context_lens_ptr, {batch}, int32_options));
    q_tensor = q_tensor.reshape({batch, static_cast<int64_t>(q_seq_len), num_heads, head_size});
    c10::optional<at::Tensor> out_tensor =
        torch::from_blob(output_ptr, {batch, static_cast<int64_t>(q_seq_len), num_heads, head_size}, options);
    float softmax_scale = 1.0 / sqrt(head_size);
    c10::optional<at::Tensor> null_tensor = c10::nullopt;
    c10::optional<const at::Tensor> const_null_tensor = c10::nullopt;
    c10::optional<at::Tensor> alibi_slopes_tensor = c10::nullopt;
    if (alibi_slopes.has_value()) {
      alibi_slopes_tensor = torch::from_blob(alibi_slopes.value(), {num_heads}, float32_options);
    }

    //  Not support flash-attn < 2.6.0 && != 2.5.6
    // Use unified wrapper InvokeMhaFwdKvcCache instead of version-specific macros
    // seqlen_q_tensor is cumulative sum for ragged batch: [0, q_seq_len, 2*q_seq_len, ..., batch*q_seq_len]
    c10::optional<at::Tensor> seqlen_q_tensor = c10::optional<at::Tensor>(
        torch::arange(0, (batch + 1) * q_seq_len, q_seq_len,
                      torch::TensorOptions().device(torch::kCUDA, rank).dtype(GetTorchDataType<int32_t>())));
    c10::optional<at::Tensor> seqlens_k_tensor2 = c10::optional<at::Tensor>(
        torch::from_blob(context_lens_ptr, {batch},
                         torch::TensorOptions().device(torch::kCUDA, rank).dtype(GetTorchDataType<int32_t>())));

    ksana_llm::MhaFwdKVCacheParams fa_params;
    fa_params.q = q_tensor;              // [batch, q_seq_len, num_heads, head_size]
    fa_params.k_cache = k_cache_tensor;  // [num_blocks, block_size, num_kv_heads, head_size]
    fa_params.v_cache = v_cache_tensor;
    fa_params.seqlen_q = seqlen_q_tensor;        // cu_seqlens_q: [batch+1]
    fa_params.seqlens_k = seqlens_k_tensor2;     // [batch]
    fa_params.block_table = block_table_tensor;  // [batch, max_blocks_per_seq]
    fa_params.alibi_slopes = alibi_slopes_tensor;
    fa_params.out = out_tensor;  // [batch, q_seq_len, num_heads, head_size]
    fa_params.softmax_scale = softmax_scale;
    fa_params.is_causal = true;
    fa_params.window_size_left = -1;
    fa_params.window_size_right = -1;
    fa_params.softcap = 0.0f;
    fa_params.allow_paged_fa3 = allow_paged_fa3;
    InvokeMhaFwdKvcCache(fa_params);
  } else {
    const float* alibi_slopes_ptr =
        reinterpret_cast<const float*>(alibi_slopes.has_value() ? alibi_slopes.value() : nullptr);
    PagedAttentionOp<SCALAR_T, CACHE_T, KV_DTYPE>(num_heads, head_size, num_kv_heads, stride_size, block_size, k_scale,
                                                  v_scale, output_ptr, q_tensor_ptr, key_cache_ptrs, value_cache_ptrs,
                                                  cache_offsets_ptr, context_lens_ptr, max_context_len, seqs_num,
                                                  stream, workspace_ptr, work_size, alibi_slopes_ptr);
  }
}

#define RUN_PAGED_ATTENTION(SCALAR_T, CACHE_T, KV_DTYPE)                                                             \
  template void InvokePagedAttention<SCALAR_T, CACHE_T, KV_DTYPE>(                                                   \
      void* output_ptr, void* query_ptr, void** key_cache_ptrs, void** value_cache_ptrs, void* context_lens_ptr,     \
      int max_context_len, cudaStream_t stream, void* cache_offsets_ptr, int seqs_num, int num_heads, int head_size, \
      int num_kv_heads, int stride_size, int block_size, float k_scale, float v_scale, int batch,                    \
      void* rotary_embedding_pos, void* rotary_embedding_mask, int total_tokens,                                     \
      std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda, void* workspace_ptr,           \
      float layernorm_eps, bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, size_t work_size, int rank,   \
      const std::optional<void*>& alibi_slopes, void* qkv_workspace, void* flashinfer_extra_workspace,               \
      void* page_locked_workspace, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,                   \
      int64_t kv_cache_block_num, int max_blocks_per_seq, bool enable_qk_pre_norm_before_rotary_pos, bool no_rope,   \
      bool attn_temperature_tuning, float attn_scale, size_t floor_scale,                                            \
      bool enable_blocked_multi_token_forwarding_kv, bool is_first_layer_on_node, bool use_flashinfer_for_decode,    \
      bool use_hpc_attention, bool allow_paged_fa3, void* fp8_q_workspace, void* flashinfer_prefill_helper);
RUN_PAGED_ATTENTION(float, float, llm_kernels::utils::KVCacheType::kAuto);
RUN_PAGED_ATTENTION(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
RUN_PAGED_ATTENTION(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
RUN_PAGED_ATTENTION(half, half, llm_kernels::utils::KVCacheType::kAuto);
RUN_PAGED_ATTENTION(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
RUN_PAGED_ATTENTION(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
RUN_PAGED_ATTENTION(__nv_bfloat16, __nv_bfloat16, llm_kernels::utils::KVCacheType::kAuto);
RUN_PAGED_ATTENTION(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
RUN_PAGED_ATTENTION(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
#undef RUN_PAGED_ATTENTION

}  // namespace ksana_llm
