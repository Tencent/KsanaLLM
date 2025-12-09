/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/flash_mla_attention_layer.h"
#include "kernels/nvidia/kernel_wrapper.h"
#include "runtime/layer_progress_tracker.h"
#include "utils/string_utils.h"

#include "device/device_types.h"
#include "device/device_utils.h"

#include "kernels/nvidia/flash_attn_cpp_wrapper.h"
#include "utils/singleton.h"

#include "kernels/nvidia/triton_wrapper.h"

#include "csrc/kernels/nvidia/activation/activation.h"
#include "csrc/kernels/nvidia/add/add.h"
#include "csrc/kernels/nvidia/all_reduce/custom_all_reduce.h"
#include "csrc/kernels/nvidia/assemble_tokens_hidden/assemble_tokens_hidden.h"
#include "csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm.h"
#include "csrc/kernels/nvidia/cast/cast.h"
#include "csrc/kernels/nvidia/concat/concat.h"
#include "csrc/kernels/nvidia/embedding/embedding.h"
#include "csrc/kernels/nvidia/expand/expand.h"
#include "csrc/kernels/nvidia/flash_mla/flash_mla.h"
#include "csrc/kernels/nvidia/fused_add_norm/fused_add_norm.h"
#include "csrc/kernels/nvidia/fused_moe_gptq_int4_fp8_kernel/dequant.h"
#include "csrc/kernels/nvidia/gemm_wrapper/gemm_wrapper.h"
#include "csrc/kernels/nvidia/grouped_topk/grouped_topk.h"
#include "csrc/kernels/nvidia/layernorm/layernorm.h"
#include "csrc/kernels/nvidia/moe_utils/moe_utils.h"
#include "csrc/kernels/nvidia/moe_wna16/moe_wna16.h"
#include "csrc/kernels/nvidia/others/sglang/main/quantization/fp8/per_token_group_quant.h"
#include "csrc/kernels/nvidia/paged_attention/cache_copy.h"
#include "csrc/kernels/nvidia/paged_attention/cache_copy_flash_attn_layout.h"
#include "csrc/kernels/nvidia/paged_attention/mla_cache_copy.h"
#include "csrc/kernels/nvidia/paged_attention/paged_attention.h"
#include "csrc/kernels/nvidia/permute/permute.h"
#include "csrc/kernels/nvidia/samplers/greedy.h"
#include "csrc/utils/nvidia/cuda_fp8_utils.h"

#include "kernels/argmax.h"
#include "kernels/cast.h"

#include "device/nvidia/cuda_utils.h"
#include "utils/logger.h"
#include "utils/search_status.h"

namespace ksana_llm {

extern bool kContextDecodeUseFP8Cache;

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void MlaAttenVarlenAbsorb(void* output_buffer, void* q_nope_rope_ptr, void* k_pe_ptr, void* compressed_kv_ptr,
                          void* kv_b_nope_proj_weight, void* v_head_proj_weight, void* kv_b_nope_weight_scale,
                          void* v_head_weight_scale, void* gemm_workspace, cublasHandle_t& cublas_handles,
                          cublasLtHandle_t& cublaslt_handles, void* rotary_embedding_pos, void* rotary_embedding_mask,
                          void* mla_workspace, void* seqlens_with_prefix_ptr, void* seqlens_with_prefix_int32_ptr,
                          float attn_scale,
                          std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda,
                          int total_q_tokens, int max_tokens, int batch, int num_heads, int qk_rope_head_dim,
                          int qk_nope_head_dim, int kv_lora_rank, int v_head_dim, int num_kv_heads, float k_scale,
                          float v_scale, bool is_causal, int rank, int block_size, void** k_list, void** v_list,
                          void* prefix_offsets, void* block_offsets, const std::optional<void*>& alibi_slopes,
                          cudaStream_t stream, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                          int64_t kv_cache_block_num, int max_blocks_per_seq, int max_forwarding_tokens,
                          int total_prefix_tokens, void* seqlens_without_prefix_ptr,
                          void* seqlens_without_prefix_int32_ptr, void* prefix_kv_buffer, QuantMode mm_quant_mode) {
  if (rotary_embedding_cuda.has_value()) {
    rotary_embedding_cuda->SetInput(
        reinterpret_cast<int64_t*>(rotary_embedding_pos), reinterpret_cast<int64_t*>(rotary_embedding_mask),
        reinterpret_cast<SCALAR_T*>(q_nope_rope_ptr) + qk_nope_head_dim, reinterpret_cast<SCALAR_T*>(k_pe_ptr),
        total_q_tokens, stream, num_heads * (qk_nope_head_dim + qk_rope_head_dim), qk_nope_head_dim + qk_rope_head_dim,
        qk_rope_head_dim);
    CUDA_CHECK_LAST_ERROR(rotary_embedding_cuda->Forward<SCALAR_T>());
  }

  // copy new k&v to kv cache block
  // Use compressed kvcache, k is [num_token, qk_rope_head_dim], v is  [num_token, kv_lora_rank]
  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::MlaFlashKVCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
      reinterpret_cast<SCALAR_T*>(k_pe_ptr), reinterpret_cast<SCALAR_T*>(compressed_kv_ptr), k_list, v_list,
      reinterpret_cast<size_t*>(prefix_offsets), reinterpret_cast<size_t*>(seqlens_without_prefix_ptr),
      reinterpret_cast<int*>(block_offsets), block_size, batch, total_q_tokens, qk_rope_head_dim, kv_lora_rank, k_scale,
      v_scale, stream));

  const int total_tokens = total_q_tokens + total_prefix_tokens;
  // get latent and k_rope from cache block (include prefix and new)
  void* latent_buffer = compressed_kv_ptr;
  void* k_rope_buffer = k_pe_ptr;
  if (total_prefix_tokens > 0) {
    latent_buffer = prefix_kv_buffer;
    k_rope_buffer = prefix_kv_buffer + total_tokens * kv_lora_rank * sizeof(CACHE_T);
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::MlaGetFromCompressedCache<SCALAR_T, CACHE_T, KV_DTYPE>(
        k_rope_buffer, latent_buffer, k_list, total_tokens, reinterpret_cast<size_t*>(seqlens_with_prefix_ptr),
        reinterpret_cast<int*>(block_offsets), block_size, qk_rope_head_dim, kv_lora_rank, stream));
  }

  constexpr size_t kValueSize = sizeof(SCALAR_T);
  const size_t k_nope_size = total_tokens * num_heads * qk_nope_head_dim * kValueSize;
  const size_t v_size = total_tokens * num_heads * v_head_dim * kValueSize;

  // WARNING: output_buffer & mla_workspace size verification is not checked. validation must be added in future.​
  // output_buffer layout: [k_nope] [k_nope+k_rope]
  void* const k_nope_ptr = output_buffer;
  void* const k_ptr = output_buffer + k_nope_size;

  // mla_workspace layout: [value] [k_rope] [vaule_pad_part_size] [value_padded]
  void* const v_ptr = mla_workspace;
  void* const k_rope_ptr = mla_workspace + v_size;

  // calc k_nope by latent_buffer @ kv_b_nope_proj. k_nope: [token_num, head, qk_nope_head_dim]
  if (kv_b_nope_weight_scale != nullptr) {
    if (gemm_workspace == nullptr) {
      KLLM_THROW("Quantized matmul has not gemm_workspace");
    }
    if (mm_quant_mode == QUANT_BLOCK_FP8_E4M3) {
      SCALAR_T* a = static_cast<SCALAR_T*>(latent_buffer);
      void* a_q = gemm_workspace;
      float* a_s = static_cast<float*>(a_q + sizeof(uint8_t) * total_tokens * kv_lora_rank);
      InvokePerTokenGroupQuantFp8E4m3<SCALAR_T>(a, a_q, a_s, total_tokens, kv_lora_rank, true, stream);
      float* b_scale = static_cast<float*>(kv_b_nope_weight_scale);
      InvokeBlockGemm<SCALAR_T>(a_q, a_s, kv_b_nope_proj_weight, b_scale, k_nope_ptr, total_tokens, kv_lora_rank,
                                num_heads * qk_nope_head_dim, stream);
    } else if (mm_quant_mode == QUANT_GPTQ) {
      int64_t workspace_size = 0;
      std::vector<std::string> machete_schedule_map =
          Singleton<MacheteSearchStatus>::GetInstance()->GetMacheteSchedule(num_heads * qk_nope_head_dim, kv_lora_rank);
      std::optional<std::string> best_schedule = std::nullopt;
      if (static_cast<size_t>(total_tokens) < machete_schedule_map.size()) {
        best_schedule = std::optional<std::string>(machete_schedule_map[total_tokens]);
      }
      InvokeMacheteGemm(workspace_size, gemm_workspace, stream, total_tokens, num_heads * qk_nope_head_dim,
                        kv_lora_rank, latent_buffer, kv_b_nope_proj_weight, k_nope_ptr, GetMacheteDataType<SCALAR_T>(),
                        llm_kernels::nvidia::vllm_dtype::kU4B8, kv_b_nope_weight_scale,
                        std::optional<std::vector<size_t>>({static_cast<size_t>(kv_lora_rank / 128),
                                                            static_cast<size_t>(num_heads * qk_nope_head_dim)}),
                        GetMacheteDataType<SCALAR_T>(), std::nullopt, std::nullopt, std::nullopt, 128, best_schedule);
    }
  } else {
    InvokeMatMul<SCALAR_T>(cublas_handles, cublaslt_handles, total_tokens, num_heads * qk_nope_head_dim, kv_lora_rank,
                           reinterpret_cast<const void*>(latent_buffer),
                           reinterpret_cast<const void*>(kv_b_nope_proj_weight), k_nope_ptr, stream, nullptr, nullptr);
  }

  // calc value by latent_buffer @ v_head_proj. value: [token_num, head, v_head_dim]
  if (v_head_weight_scale != nullptr) {
    if (mm_quant_mode == QUANT_BLOCK_FP8_E4M3) {
      void* a_q = gemm_workspace;
      float* a_s = static_cast<float*>(a_q + sizeof(uint8_t) * total_tokens * kv_lora_rank);
      float* b_scale = static_cast<float*>(v_head_weight_scale);
      InvokeBlockGemm<SCALAR_T>(a_q, a_s, v_head_proj_weight, b_scale, v_ptr, total_tokens, kv_lora_rank,
                                num_heads * v_head_dim, stream);
    } else if (mm_quant_mode == QUANT_GPTQ) {
      int64_t workspace_size = 0;
      std::vector<std::string> machete_schedule_map =
          Singleton<MacheteSearchStatus>::GetInstance()->GetMacheteSchedule(num_heads * v_head_dim, kv_lora_rank);
      std::optional<std::string> best_schedule = std::nullopt;
      if (static_cast<size_t>(total_tokens) < machete_schedule_map.size()) {
        best_schedule = std::optional<std::string>(machete_schedule_map[total_tokens]);
      }
      InvokeMacheteGemm(workspace_size, gemm_workspace, stream, total_tokens, num_heads * v_head_dim, kv_lora_rank,
                        latent_buffer, v_head_proj_weight, v_ptr, GetMacheteDataType<SCALAR_T>(),
                        llm_kernels::nvidia::vllm_dtype::kU4B8, v_head_weight_scale,
                        std::optional<std::vector<size_t>>(
                            {static_cast<size_t>(kv_lora_rank / 128), static_cast<size_t>(num_heads * v_head_dim)}),
                        GetMacheteDataType<SCALAR_T>(), std::nullopt, std::nullopt, std::nullopt, 128, best_schedule);
    }
  } else {
    InvokeMatMul<SCALAR_T>(cublas_handles, cublaslt_handles, total_tokens, num_heads * v_head_dim, kv_lora_rank,
                           reinterpret_cast<const void*>(latent_buffer),
                           reinterpret_cast<const void*>(v_head_proj_weight), v_ptr, stream, nullptr, nullptr);
  }

  const auto options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(GetTorchDataType<SCALAR_T>());
  torch::Tensor q_tensor =
      torch::from_blob(q_nope_rope_ptr, {total_q_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim}, options);

  torch::Tensor k_tensor =
      torch::from_blob(k_ptr, {total_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim}, options);
  torch::Tensor v_tensor = torch::from_blob(v_ptr, {total_tokens, num_heads, v_head_dim}, options);
  const size_t kv_outer_dim = total_tokens * num_heads;
  constexpr size_t inner_dim = 1;

  // cat(k_nope, k_pe)
  Expand<SCALAR_T>(k_rope_buffer, k_rope_ptr, total_tokens, num_heads, qk_rope_head_dim, 0, stream);
  Concat<SCALAR_T>(output_buffer, k_rope_ptr, qk_nope_head_dim, qk_rope_head_dim, kv_outer_dim, inner_dim, k_ptr,
                   stream);

  // FA3 handles variable dimensions natively, no padding needed

  // refer to github Dao-AILab/flash-attention csrc/flash_attn/flash_api.cpp#L374
  // When the flag is set to True and the output is not nullptr, calling the function mha_varlen_fwd
  // leads to a core dump.
  c10::optional<at::Tensor> out_tensor =
      torch::from_blob(output_buffer, {total_q_tokens, num_heads, v_head_dim}, options);
  if (alibi_slopes.has_value()) {
    KLLM_THROW("Flash attention 3 不支持 alibi_slopes");
  }
  // Enables kContextDecodeUseFP8Cache to simulate the effect of KV cache quantization on flash attention,
  // intended for use in testing accuracy outcomes only.
  if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kAuto) {
    if (kContextDecodeUseFP8Cache) {
      const int stride_size = num_heads * (qk_nope_head_dim + qk_rope_head_dim);
      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::ConvertFP8AndBack<SCALAR_T, CACHE_T, KV_DTYPE>(
          reinterpret_cast<SCALAR_T*>(k_tensor.data_ptr()), k_tensor.size(0), k_tensor.size(1), stride_size, k_scale,
          stream));
      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::ConvertFP8AndBack<SCALAR_T, CACHE_T, KV_DTYPE>(
          reinterpret_cast<SCALAR_T*>(v_tensor.data_ptr()), v_tensor.size(0), v_tensor.size(1), stride_size, v_scale,
          stream));
    }
  }

  c10::optional<at::Tensor> block_table = c10::nullopt;
  c10::optional<at::Tensor> seqused_k = c10::nullopt;
  const auto int32_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kInt32);
  const torch::Tensor seqlen_q_tensor = torch::from_blob(seqlens_without_prefix_int32_ptr, {batch + 1}, int32_options);
  const torch::Tensor seqlen_kv_tensor = torch::from_blob(seqlens_with_prefix_int32_ptr, {batch + 1}, int32_options);

  std::vector<at::Tensor> mha_output;
  {
    MhaVarlenFwdParams params;
    params.q = q_tensor;
    params.k = k_tensor;
    params.v = v_tensor;
    params.out = out_tensor;
    params.seqlen_q = seqlen_q_tensor;
    params.seqlen_k = seqlen_kv_tensor;
    params.seqused_k = seqused_k;
    params.max_seqlen_q = max_tokens;
    params.max_seqlen_k = max_tokens;
    params.block_table = block_table;
    params.p_dropout = 0.f;
    params.softmax_scale = static_cast<double>(attn_scale);
    params.zero_tensors = false;
    params.is_causal = is_causal;
    params.window_size_left = -1;
    params.window_size_right = -1;
    params.softcap = 0.0f;
    params.return_softmax = false;
    params.gen = c10::nullopt;
    mha_output = InvokeMhaVarlenFwd(params);
  }
}

#define MLA_ATTEN_VARLEN_ABSORB(SCALAR_T, CACHE_T, KV_DTYPE)                                                          \
  template void MlaAttenVarlenAbsorb<SCALAR_T, CACHE_T, KV_DTYPE>(                                                    \
      void* output_buffer, void* q_nope_rope_ptr, void* k_pe_ptr, void* compressed_kv_ptr,                            \
      void* kv_b_nope_proj_weight, void* v_head_proj_weight, void* kv_b_nope_weight_scale, void* v_head_weight_scale, \
      void* gemm_workspace, cublasHandle_t& cublas_handles, cublasLtHandle_t& cublaslt_handles,                       \
      void* rotary_embedding_pos, void* rotary_embedding_mask, void* mla_workspace, void* seqlens_with_prefix_ptr,    \
      void* seqlens_with_prefix_int32_ptr, float attn_scale,                                                          \
      std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda, int total_q_tokens,             \
      int max_tokens, int batch, int num_heads, int qk_rope_head_dim, int qk_nope_head_dim, int kv_lora_rank,         \
      int v_head_dim, int num_kv_heads, float k_scale, float v_scale, bool is_causal, int rank, int block_size,       \
      void** k_list, void** v_list, void* prefix_offsets, void* block_offsets,                                        \
      const std::optional<void*>& alibi_slopes, cudaStream_t stream, void* k_cache_ptr, void* v_cache_ptr,            \
      int32_t* block_table_ptr, int64_t kv_cache_block_num, int max_blocks_per_seq, int max_forwarding_tokens,        \
      int total_prefix_tokens, void* seqlens_without_prefix_ptr, void* seqlens_without_prefix_int32_ptr,              \
      void* prefix_kv_buffer, QuantMode mm_quant_mode)
MLA_ATTEN_VARLEN_ABSORB(float, float, llm_kernels::utils::KVCacheType::kAuto);
MLA_ATTEN_VARLEN_ABSORB(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
MLA_ATTEN_VARLEN_ABSORB(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
MLA_ATTEN_VARLEN_ABSORB(half, half, llm_kernels::utils::KVCacheType::kAuto);
MLA_ATTEN_VARLEN_ABSORB(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
MLA_ATTEN_VARLEN_ABSORB(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
MLA_ATTEN_VARLEN_ABSORB(__nv_bfloat16, __nv_bfloat16, llm_kernels::utils::KVCacheType::kAuto);
#if defined(ENABLE_FP8)
MLA_ATTEN_VARLEN_ABSORB(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
MLA_ATTEN_VARLEN_ABSORB(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
#endif
#undef MLA_ATTEN_VARLEN_ABSORB

Status FlashMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                    std::shared_ptr<Context> context, int rank) {
#ifndef ENABLE_FLASH_ATTN_WITH_CACHE
  KLLM_THROW("MLA Only support ENABLE_FLASH_ATTN_WITH_CACHE.");
#endif
  if (!IsUsingFA3()) {
    KLLM_THROW("MLA只支持FA3，请在配置中启用FlashAttention 3");
  }
  return AttentionLayer::Init(parameters, runtime_config, context, rank);
}

Status FlashMlaAttentionLayer::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, input_tensors, output_tensors);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashMlaAttentionLayer::ForwardT(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  auto input_iter = input_tensors.cbegin();
  const Tensor& hidden_buffer = *input_iter++;
  const Tensor& dp_input_offset = *input_iter++;
  const Tensor& dp_input_offset_int32 = *input_iter++;
  const Tensor& kv_list = *input_iter++;
  const Tensor& dp_input_prefix = *input_iter++;
  const Tensor& dp_prefill_q_offset = *input_iter++;
  const Tensor& dp_prefill_q_offset_int32 = *input_iter++;
  const Tensor& kv_cache_offset = *input_iter++;
  const Tensor& rotary_embedding_pos = *input_iter++;
  const Tensor& rotary_embedding_mask = *input_iter++;
  const Tensor& dp_flexible_rotary_embedding_pos = *input_iter++;   // not supported
  const Tensor& dp_flexible_rotary_embedding_mask = *input_iter++;  // not supported
  const Tensor& dp_dst_flexible_kv_cache = *input_iter++;           // not supported
  const Tensor& dp_src_flexible_kv_cache = *input_iter++;           // not supported
  const Tensor& dp_dst_flexible_token_idx = *input_iter++;          // not supported
  const Tensor& dp_src_flexible_token_idx = *input_iter++;          // not supported
  const Tensor& dp_flexible_offset_uint64 = *input_iter++;          // not supported
  const Tensor& forward_shape = *input_iter++;
  const Tensor& layer_kv_cache = *input_iter++;
  const Tensor& block_table = *input_iter++;
  const Tensor& q_nope_rope_tensor = *input_iter++;
  const Tensor& kv_buffer = *input_iter++;
  const Tensor& k_rope_buffer = *input_iter++;
  const Tensor& kv_b_nope_proj_weight = *input_iter++;
  const Tensor& v_head_proj_weight = *input_iter++;
  const Tensor& attn_o_proj_weight = *input_iter++;
  const Tensor& prefix_kv_buffer = *input_iter++;
  const Tensor& workspace_buffer = *input_iter++;

  Tensor& out = output_tensors[0];

  const int flexible_len = dp_dst_flexible_kv_cache.shape[0];
  KLLM_CHECK_WITH_INFO(flexible_len == 0, "Not support flexible length cache.");

  const int layer_block_num = forward_shape.shape[2];
  const int max_forwarding_tokens = forward_shape.shape[6];
  const int batch_size = forward_shape.shape[8];
  const int max_tokens = forward_shape.shape[9];
  const int total_prefix_tokens = forward_shape.shape[12];

  const int total_q_tokens = q_nope_rope_tensor.shape[0];

  void** const k_list = (kv_list.GetPtr<void*>()) + this->layer_index_ * layer_block_num * 2;
  void** const v_list = k_list + layer_block_num;

  void* kv_b_nope_weight_scale = nullptr;
  void* v_head_weight_scale = nullptr;
  if (this->mm_quant_mode_ == QUANT_BLOCK_FP8_E4M3) {
    kv_b_nope_weight_scale = kv_b_nope_proj_weight.weight_scales->GetPtr<void>();
    v_head_weight_scale = v_head_proj_weight.weight_scales->GetPtr<void>();
  } else if (this->mm_quant_mode_ == QUANT_GPTQ) {
    kv_b_nope_weight_scale = kv_b_nope_proj_weight.scales->GetPtr<void>();
    v_head_weight_scale = v_head_proj_weight.scales->GetPtr<void>();
  }

  const int64_t kv_cache_block_num = *(layer_kv_cache.GetPtr<int64_t>());
  void** const layer_kv_cache_ptr = layer_kv_cache.GetPtr<void*>() + 1;
  void* const k_cache_ptr = layer_kv_cache_ptr[this->layer_index_ * 2];
  void* const v_cache_ptr = layer_kv_cache_ptr[this->layer_index_ * 2 + 1];
  const int max_blocks_per_seq = block_table.shape[1];

  void* const fp8_work_buffer = this->workspace_buffer_ ? this->workspace_buffer_->template GetPtr<void>() : nullptr;

  MlaAttenVarlenAbsorb<SCALAR_T, CACHE_T, KV_DTYPE>(
      out.GetPtr<void>(), q_nope_rope_tensor.GetPtr<void>(), k_rope_buffer.GetPtr<void>(), kv_buffer.GetPtr<void>(),
      kv_b_nope_proj_weight.GetPtr<void>(), v_head_proj_weight.GetPtr<void>(), kv_b_nope_weight_scale,
      v_head_weight_scale, fp8_work_buffer, this->context_->device->ext->GetCublasHandle(),
      this->context_->device->ext->GetCublasLtHandle(), rotary_embedding_pos.GetPtr<void>(),
      rotary_embedding_mask.GetPtr<void>(), workspace_buffer.GetPtr<void>(), dp_input_offset.GetPtr<void>(),
      dp_input_offset_int32.GetPtr<void>(), this->attn_scale_, this->rotary_embedding_cuda_, total_q_tokens, max_tokens,
      batch_size, this->num_heads_, this->qk_rope_head_dim_, this->qk_nope_head_dim_, this->kv_lora_rank_,
      this->v_head_dim_, this->num_kv_heads_, this->k_scale_, this->v_scale_, this->is_causal_, this->rank_,
      this->block_token_num_, k_list, v_list, dp_input_prefix.GetPtr<void>(), kv_cache_offset.GetPtr<void>(),
      this->alibi_slopes_, this->context_->device->GetPrimaryComputeStream().Get(), k_cache_ptr, v_cache_ptr,
      block_table.GetPtr<int32_t>(), kv_cache_block_num, max_blocks_per_seq, max_forwarding_tokens, total_prefix_tokens,
      dp_prefill_q_offset.GetPtr<void>(), dp_prefill_q_offset_int32.GetPtr<void>(), prefix_kv_buffer.GetPtr<void>(),
      this->mm_quant_mode_);

  KLLM_LOG_DEBUG << "RecordLayerProgress, layer_index: " << this->layer_index_ << ", rank: " << this->rank_;
  // 通知 LayerProgressTracker 该层已完成，它会在内部记录 event 并在单独的线程中监控完成情况
  Singleton<LayerProgressTracker>::GetInstance()->RecordLayerProgress(
      this->rank_, this->layer_index_, this->context_->device->GetPrimaryComputeStream());

  const size_t o_proj_dim =
      this->mm_quant_mode_ == QUANT_BLOCK_FP8_E4M3 ? attn_o_proj_weight.shape[0] : attn_o_proj_weight.shape[1];
  out.shape = {total_q_tokens, o_proj_dim};
  out.dtype = hidden_buffer.dtype;
  return Status();
}

}  // namespace ksana_llm
