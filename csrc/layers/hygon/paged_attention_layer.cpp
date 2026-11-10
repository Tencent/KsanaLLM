/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU port of csrc/layers/nvidia/paged_attention_layer.cpp. Phase-2 scope:
- Only enable_blocked_multi_token_forwarding_kv=true path (Qwen2 default).
- No flashinfer, no custom all-reduce, no workspace aliasing tricks.
==============================================================================*/

#include "layers/paged_attention_layer.h"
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
  if (inputs.bucket_batch_size >= 0 || inputs.bucket_token_num >= 0 || inputs.bucket_offset_tokens != 0) {
    return Status(RET_NOT_IMPLEMENTED, "DCU paged attention does not support bucket views.");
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
  int layer_block_num = forward_shape.shape[5];
  int max_tokens = forward_shape.shape[4];
  int batch_size = forward_shape.shape[3];
  int total_tokens = (forward_shape.shape.size() > 12 && forward_shape.shape[12] > 0)
                         ? static_cast<int>(forward_shape.shape[12])
                         : batch_size;
  if (total_tokens != batch_size || total_tokens < 0 || query.shape[0] < static_cast<size_t>(total_tokens)) {
    return Status(RET_NOT_IMPLEMENTED, "DCU paged attention supports one query token per decode request.");
  }
  size_t context_tokens = query.shape[0] - total_tokens;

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

  const Status attention_status = InvokePagedAttention<SCALAR_T, CACHE_T, KV_DTYPE>(
      skipped_context_out_ptr, skipped_context_query_ptr, k_list, v_list, context_lens.GetPtr<void>(), max_tokens,
      this->context_->device->GetPrimaryComputeStream().Get(), cache_offset.GetPtr<void>(), batch_size,
      this->num_heads_, this->head_size_, this->num_kv_heads_, this->stride_size_, this->block_token_num_,
      this->k_scale_, this->v_scale_, batch_size, rotary_embedding_pos.GetPtr<void>(),
      rotary_embedding_mask.GetPtr<void>(), total_tokens, this->rotary_embedding_cuda_, workspace.GetPtr<void>(),
      this->layernorm_eps_, this->use_qk_norm_, inputs.query_layernorm_weight->GetPtr<void>(),
      inputs.key_layernorm_weight->GetPtr<void>(), workspace.GetTotalBytes(), this->rank_, qkv_workspace.GetPtr<void>(),
      k_cache_ptr, v_cache_ptr, block_table_ptr, kv_cache_block_num, max_blocks_per_seq, this->no_rope_,
      this->enable_blocked_multi_token_forwarding_kv_);

  STATUS_CHECK_RETURN(attention_status);

  return Status();
}

}  // namespace ksana_llm
