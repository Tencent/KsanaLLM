/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU prefill attention supports blocked KV forwarding and dense_varlen prefill.
Cached requests require blocked KV forwarding. Flexible KV cache copies and
FlashInfer are unsupported.
==============================================================================*/

#include "layers/flash_attention_layer.h"
#include "kernels/hygon/attention_kernel_wrapper.h"

namespace ksana_llm {

Status FlashAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                 std::shared_ptr<Context> context, int rank) {
  if (runtime_config.enable_flexible_caching) {
    return Status(RET_NOT_IMPLEMENTED, "DCU attention does not support flexible KV cache copies.");
  }
  enable_blocked_multi_token_forwarding_kv_ =
      runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv;
  use_flashinfer_for_decode_ = runtime_config.attn_backend_config.use_flashinfer_for_decode;
  const bool dense_varlen_prefill =
      runtime_config.attn_backend_config.prefill_attention_mode == PrefillAttentionMode::DENSE_VARLEN;
  if (!enable_blocked_multi_token_forwarding_kv_ && !dense_varlen_prefill) {
    return Status(RET_UNDEFINED_REFERENCE,
                  "DCU FlashAttentionLayer requires blocked KV forwarding or dense_varlen prefill.");
  }
  if (use_flashinfer_for_decode_) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU FlashAttentionLayer does not support FlashInfer.");
  }
  return AttentionLayer::Init(parameters, runtime_config, context, rank);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashAttentionLayer::ForwardT(const CudaForwardParams& p, Tensor* output) {
  // A complete single-step prefill can omit KV storage.
  // Reject cached requests before accessing metadata omitted by that setup.
  if (p.use_cache && !enable_blocked_multi_token_forwarding_kv_) {
    return Status(RET_INVALID_ARGUMENT,
                  "DCU cached prefill requires setting.attn_backend.enable_blocked_multi_token_forwarding_kv=true.");
  }
  if (p.use_cache && (p.block_table == nullptr || p.block_table->shape.size() != 2 ||
                      p.block_table->shape[0] < static_cast<size_t>(p.batch_size) || p.block_table->shape[1] == 0)) {
    return Status(RET_INVALID_ARGUMENT, "DCU cached prefill requires a block table covering the request batch.");
  }
  int total_tokens = p.qkv->shape[0] - p.decode_token_num;

  void** k_list = nullptr;
  void** v_list = nullptr;
  int64_t kv_cache_block_num = 0;
  void* k_cache_ptr = nullptr;
  void* v_cache_ptr = nullptr;
  int32_t* block_table_ptr = nullptr;
  int max_blocks_per_seq = 0;
  if (p.use_cache) {
    k_list = p.kv_list->GetPtr<void*>() + this->layer_index_ * p.layer_block_num * 2;
    v_list = k_list + p.layer_block_num;
    kv_cache_block_num = *(p.kv_cache_base_ptr->GetPtr<int64_t>());
    void** layer_kv_cache_ptr = p.kv_cache_base_ptr->GetPtr<void*>() + 1;
    k_cache_ptr = layer_kv_cache_ptr[this->layer_index_ * 2];
    v_cache_ptr = layer_kv_cache_ptr[this->layer_index_ * 2 + 1];
    block_table_ptr = p.block_table->GetPtr<int32_t>();
    max_blocks_per_seq = p.block_table->shape[1];
  }
  size_t* input_without_prefix_offset = p.input_without_prefix_offset->GetPtr<size_t>();
  int32_t* precomputed_dense_cu_seqlens =
      p.precomputed_dense_cu_seqlens == nullptr ? nullptr : p.precomputed_dense_cu_seqlens->GetPtr<int32_t>();

  // The current ModelInput no longer carries the graph-only prefix seqused_k
  // tensor. DFlash uses the eager path, where the backend derives this metadata.
  int32_t* precomputed_prefix_seqused_k = nullptr;
  const bool attention_succeeded = AttenVarlen<SCALAR_T, CACHE_T, KV_DTYPE>(
      p.qkv->GetPtr<void>(), p.rotary_embedding_pos->GetPtr<void>(), p.rotary_embedding_mask->GetPtr<void>(),
      output->GetPtr<void>(), p.token_offset->GetPtr<void>(), this->rotary_embedding_cuda_, total_tokens, p.max_tokens,
      p.total_k_tokens, p.batch_size, this->num_heads_, this->num_kv_heads_, this->head_size_, this->stride_size_,
      this->k_scale_, this->v_scale_, this->tensor_para_size_, this->is_causal_, this->rank_, this->block_token_num_,
      k_list, v_list, p.prefix_offset->GetPtr<void>(), p.kv_cache_offset->GetPtr<void>(), this->layer_index_,
      this->layernorm_eps_, this->use_qk_norm_, p.query_layernorm_weight->GetPtr<void>(),
      p.key_layernorm_weight->GetPtr<void>(), p.use_cache, this->context_->device->GetPrimaryComputeStream().Get(),
      k_cache_ptr, v_cache_ptr, block_table_ptr, kv_cache_block_num, max_blocks_per_seq, input_without_prefix_offset,
      precomputed_dense_cu_seqlens, precomputed_prefix_seqused_k, p.max_forwarding_tokens, this->no_rope_,
      this->enable_blocked_multi_token_forwarding_kv_, p.require_graph_safe_attention, p.use_qwen_paged_fa,
      this->sliding_window_);

  if (!attention_succeeded) {
    return Status(RET_RUNTIME_FAILED, "DCU variable-length attention rejected the selected shape.");
  }

  output->shape = {static_cast<size_t>(total_tokens), static_cast<size_t>(this->num_heads_ * this->head_size_)};
  output->dtype = p.qkv->dtype;
  return Status();
}

Status FlashAttentionLayer::Forward(const CudaForwardParams& p, Tensor* output, const LayerExecContext& exec_ctx) {
  if (kv_cache_dtype_ == TYPE_FP8_E5M2 && inter_data_type_ == TYPE_BF16) {
    return ForwardT<bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2>(p, output);
  }
  DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, p, output);
}

}  // namespace ksana_llm
