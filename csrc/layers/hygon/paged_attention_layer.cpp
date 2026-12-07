/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU blocked-KV decode and verification, including BF16/E5M2 Qwen DAS.
Dense prefill-only configurations cannot decode. FlashInfer is unsupported.
==============================================================================*/

#include "layers/paged_attention_layer.h"
#include "csrc/kernels/hygon/attention/dcu_attention_bridge.h"
#include "kernels/hygon/attention_kernel_wrapper.h"

namespace ksana_llm {

Status PagedAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                 std::shared_ptr<Context> context, int rank) {
  enable_blocked_multi_token_forwarding_kv_ =
      runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv;
  return AttentionLayer::Init(parameters, runtime_config, context, rank);
}

Status PagedAttentionLayer::Forward(const PagedAttentionInputs& inputs, std::vector<Tensor>& output_tensors) {
  if (!enable_blocked_multi_token_forwarding_kv_) {
    return Status(RET_NOT_IMPLEMENTED, "DCU decode requires blocked KV forwarding; dense prefill-only remains valid.");
  }
  if (output_tensors.empty() || inputs.query == nullptr || inputs.context_lens == nullptr ||
      inputs.kv_list == nullptr || inputs.cache_offset == nullptr || inputs.rotary_embedding_pos == nullptr ||
      inputs.rotary_embedding_mask == nullptr || inputs.workspace == nullptr || inputs.forward_shape == nullptr ||
      inputs.qkv_workspace == nullptr || inputs.layer_kv_cache_ptr == nullptr || inputs.block_table == nullptr ||
      inputs.query_layernorm_weight == nullptr || inputs.key_layernorm_weight == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "DCU paged attention requires complete input metadata and an output tensor.");
  }
  if (inputs.query->shape.size() != 2 || inputs.kv_list->shape.size() != 2 || inputs.forward_shape->shape.size() < 6 ||
      inputs.block_table->shape.size() != 2) {
    return Status(RET_INVALID_ARGUMENT, "DCU paged attention received malformed tensor shapes.");
  }
  if (inputs.use_qwen_paged_fa && !paged_attention_warmed_) {
    if (inputs.require_graph_safe_attention) {
      return Status(RET_GRAPH_CAPTURE_FAILED, "DCU paged attention must be warmed on its worker before capture.");
    }
    const auto cache_type =
        kv_cache_dtype_ == TYPE_FP8_E5M2 ? HygonKvCacheDtype::kFp8E5M2 : HygonKvCacheDtype::kActivation;
    if (!PrewarmDasPagedAttention(num_heads_, num_kv_heads_, head_size_, cache_type, rank_,
                                  context_->device->GetPrimaryComputeStream().Get())) {
      return Status(RET_RUNTIME_FAILED, "Required Qwen DAS paged attention specialization is unavailable.");
    }
    paged_attention_warmed_ = true;
  }
  if (kv_cache_dtype_ == TYPE_FP8_E5M2 && inter_data_type_ == TYPE_BF16) {
    return ForwardT<bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2>(inputs, output_tensors);
  }
  DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, inputs, output_tensors);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedAttentionLayer::ForwardT(const PagedAttentionInputs& inputs, std::vector<Tensor>& output_tensors) {
  const Tensor& query = *inputs.query;
  const Tensor& context_lens = *inputs.context_lens;
  const Tensor& kv_list = *inputs.kv_list;
  const Tensor& cache_offset = *inputs.cache_offset;
  const Tensor& rotary_embedding_pos = *inputs.rotary_embedding_pos;
  const Tensor& rotary_embedding_mask = *inputs.rotary_embedding_mask;
  const Tensor& workspace = *inputs.workspace;
  const Tensor& forward_shape = *inputs.forward_shape;
  const Tensor& qkv_workspace = *inputs.qkv_workspace;
  const bool multi_bucket = inputs.bucket_batch_size >= 0;
  int layer_block_num = multi_bucket ? static_cast<int>(kv_list.shape[1] / 2) : forward_shape.shape[5];
  int max_tokens = forward_shape.shape[4];
  int batch_size = multi_bucket ? inputs.bucket_batch_size : forward_shape.shape[3];
  int decode_tokens = (forward_shape.shape.size() > 12 && forward_shape.shape[12] > 0)
                          ? static_cast<int>(forward_shape.shape[12])
                          : forward_shape.shape[3];
  int total_tokens = multi_bucket ? inputs.bucket_token_num : decode_tokens;
  if (batch_size <= 0 || total_tokens < batch_size || total_tokens % batch_size != 0 || decode_tokens < total_tokens ||
      inputs.bucket_offset_tokens < 0 || query.shape[0] < static_cast<size_t>(decode_tokens) ||
      static_cast<size_t>(inputs.bucket_offset_tokens) + total_tokens > static_cast<size_t>(decode_tokens)) {
    return Status(RET_INVALID_ARGUMENT, "DCU paged attention requires a bounded uniform query-length bucket.");
  }
  size_t context_tokens = query.shape[0] - decode_tokens + inputs.bucket_offset_tokens;

  void** const k_list_base = kv_list.GetPtr<void*>();
  void** const k_list = k_list_base + static_cast<size_t>(this->layer_index_ * layer_block_num * 2);
  void** const v_list = k_list + layer_block_num;

  Tensor& out = output_tensors[0];
  out.dtype = query.dtype;
  out.shape = {query.shape[0], this->num_heads_ * (size_t)this->head_size_};

  int64_t kv_cache_block_num = *(inputs.layer_kv_cache_ptr->GetPtr<int64_t>());
  void** layer_kv_cache_ptr = inputs.layer_kv_cache_ptr->GetPtr<void*>() + 1;
  void* k_cache_ptr = layer_kv_cache_ptr[this->layer_index_ * 2];
  void* v_cache_ptr = layer_kv_cache_ptr[this->layer_index_ * 2 + 1];
  int32_t* block_table_ptr = inputs.block_table->GetPtr<int32_t>();
  int max_blocks_per_seq = inputs.block_table->shape[1];

  // clang on DCU rejects void* arithmetic — cast through uint8_t*.
  void* skipped_context_out_ptr =
      static_cast<uint8_t*>(out.GetPtr<void>()) + context_tokens * (out.GetTotalBytes() / out.shape[0]);
  void* skipped_context_query_ptr =
      static_cast<uint8_t*>(query.GetPtr<void>()) + context_tokens * (query.GetTotalBytes() / query.shape[0]);

  const bool attention_succeeded = InvokePagedAttention<SCALAR_T, CACHE_T, KV_DTYPE>(
      skipped_context_out_ptr, skipped_context_query_ptr, k_list, v_list, context_lens.GetPtr<void>(), max_tokens,
      this->context_->device->GetPrimaryComputeStream().Get(), cache_offset.GetPtr<void>(), batch_size,
      this->num_heads_, this->head_size_, this->num_kv_heads_, this->stride_size_, this->block_token_num_,
      this->k_scale_, this->v_scale_, batch_size, rotary_embedding_pos.GetPtr<void>(),
      rotary_embedding_mask.GetPtr<void>(), total_tokens, this->rotary_embedding_cuda_, workspace.GetPtr<void>(),
      this->layernorm_eps_, this->use_qk_norm_, inputs.query_layernorm_weight->GetPtr<void>(),
      inputs.key_layernorm_weight->GetPtr<void>(), workspace.GetTotalBytes(), this->rank_, qkv_workspace.GetPtr<void>(),
      k_cache_ptr, v_cache_ptr, block_table_ptr, kv_cache_block_num, max_blocks_per_seq, this->no_rope_,
      this->enable_blocked_multi_token_forwarding_kv_, inputs.require_graph_safe_attention, inputs.use_qwen_paged_fa,
      inputs.use_dflash_paged_fa, this->sliding_window_, this->is_causal_);

  if (!attention_succeeded) {
    return Status(RET_RUNTIME_FAILED, "DCU paged attention rejected the selected query/KV shape.");
  }

  return Status();
}

}  // namespace ksana_llm
