/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/paged_attention_layer.h"
#include "kernels/nvidia/flash_attn_cpp_wrapper.h"
#include "kernels/nvidia/kernel_wrapper.h"
#include "layers/flashinfer_resource_manager.h"

#ifdef ENABLE_FLASHINFER
#  include "csrc/kernels/nvidia/attention/flashinfer_attention/flashinfer_prefill.h"
#endif

namespace ksana_llm {

Status PagedAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                 std::shared_ptr<Context> context, int rank) {
  enable_blocked_multi_token_forwarding_kv_ =
      runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv;
  use_flashinfer_for_decode_ = runtime_config.attn_backend_config.use_flashinfer_for_decode;
  use_hpc_attention_ = IsUsingHpcAttention();

  // Initialize shared workspace pointers and helper to nullptr.
  shared_pinned_host_workspace_ = nullptr;
  shared_device_workspace_ = nullptr;
  flashinfer_prefill_helper_ = nullptr;

  return AttentionLayer::Init(parameters, runtime_config, context, rank);
}

Status PagedAttentionLayer::Forward(const PagedAttentionInputs& inputs, std::vector<Tensor>& output_tensors) {
  DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, inputs, output_tensors);
}

Status PagedAttentionLayer::SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) {
  // initialize FlashInfer workspaces if using FlashInfer backend.
  if (use_flashinfer_for_decode_) {
    SetFlashInferWorkspace(num_heads_, num_kv_heads_, head_size_, rank_);
  }

  return AttentionLayer::SetWorkspaceBuffer(workspace_buffer);
}

void PagedAttentionLayer::SetFlashInferWorkspace(int num_heads, int num_kv_heads, int head_dim, int rank) {
  // Retrieve workspaces from static FlashInferResourceManager.
  shared_pinned_host_workspace_ =
      FlashInferResourceManager::GetPinnedHostWorkspace(num_heads, num_kv_heads, head_dim, rank);
  shared_device_workspace_ = FlashInferResourceManager::GetDeviceWorkspace(num_heads, num_kv_heads, head_dim, rank);
  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Layer[{}] Initialized shared FlashInfer workspaces", rank,
                                this->layer_index_);
}

/*
kv_list  [layers_num * (total_blocks * 2)]
|              layer1               |
| bs1 |     bs2   | bs1 |     bs2   |
|k|k|k|k|k|k|k|k|k|v|v|v|v|v|v|v|v|v|
每个k,v代表一个指针,存储的数据个数为一个block块能存的token个数
需要在model中将block按kv分开存储指针，方便后续计算
*/
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedAttentionLayer::ForwardT(const PagedAttentionInputs& inputs, std::vector<Tensor>& output_tensors) {
  const Tensor& query = *inputs.query;
  const Tensor& context_lens = *inputs.context_lens;
  const Tensor& kv_list = *inputs.kv_list;
  const Tensor& cache_offset = *inputs.cache_offset;
  const Tensor& rotary_embedding_pos = *inputs.rotary_embedding_pos;
  const Tensor& rotary_embedding_mask = *inputs.rotary_embedding_mask;
  const Tensor& workspace = *inputs.workspace;
  const Tensor& qkv_workspace = *inputs.qkv_workspace;
  const bool multi_bucket = inputs.bucket_batch_size >= 0;
  // In multi-bucket mode `kv_list` is a per-bucket view whose shape[1] is this bucket's block count
  // times 2, so the per-layer stride comes from it; forward_shape[5] is the sum over all buckets.
  int layer_block_num =
      multi_bucket ? static_cast<int>(inputs.kv_list->shape[1] / 2) : static_cast<int>(inputs.forward_shape->shape[5]);
  int max_tokens = inputs.forward_shape->shape[4];
  int batch_size = multi_bucket ? inputs.bucket_batch_size : static_cast<int>(inputs.forward_shape->shape[3]);
  // Read the real total decode tokens from forward_shape[12] (dp_decode_tokens).
  // For multi-token decode (e.g., MTP validation), decode_tokens > decode request count.
  // Falls back to the request count for backward compatibility when shape[12] is not present.
  int decode_tokens = (inputs.forward_shape->shape.size() > 12 && inputs.forward_shape->shape[12] > 0)
                          ? static_cast<int>(inputs.forward_shape->shape[12])
                          : static_cast<int>(inputs.forward_shape->shape[3]);
  int total_tokens = multi_bucket ? inputs.bucket_token_num : decode_tokens;
  // Start of this bucket's slice: past the prefill region, then past the preceding buckets.
  size_t skipped_tokens = query.shape[0] - decode_tokens + inputs.bucket_offset_tokens;

  const int cache_layer_index = this->layer_index_;
  void** const k_list_base = kv_list.GetPtr<void*>();
  void** const k_list = k_list_base + static_cast<size_t>(cache_layer_index * layer_block_num * 2);
  void** const v_list = k_list + layer_block_num;

  Tensor& out = output_tensors[0];
  out.dtype = query.dtype;
  out.shape = {query.shape[0], this->num_heads_ * (size_t)this->head_size_};

  int64_t kv_cache_block_num = 0;
  void** layer_kv_cache_ptr = nullptr;
  void* k_cache_ptr = nullptr;
  void* v_cache_ptr = nullptr;
  int32_t* block_table_ptr = nullptr;
  int max_blocks_per_seq = 0;

  if (enable_blocked_multi_token_forwarding_kv_ || use_flashinfer_for_decode_) {
    kv_cache_block_num = *(inputs.layer_kv_cache_ptr->GetPtr<int64_t>());
    layer_kv_cache_ptr = inputs.layer_kv_cache_ptr->GetPtr<void*>() + 1;
    k_cache_ptr = layer_kv_cache_ptr[cache_layer_index * 2];
    v_cache_ptr = layer_kv_cache_ptr[cache_layer_index * 2 + 1];
    block_table_ptr = inputs.block_table->GetPtr<int32_t>();
    max_blocks_per_seq = inputs.block_table->shape[1];
  }

  auto skipped_context_out_ptr = out.GetPtr<void>() + skipped_tokens * (out.GetTotalBytes() / out.shape[0]);
  auto skipped_context_query_ptr = query.GetPtr<void>() + skipped_tokens * (query.GetTotalBytes() / query.shape[0]);

  if (use_flashinfer_for_decode_ && !flashinfer_prefill_helper_) {
    if constexpr (std::is_same<SCALAR_T, float>::value) {
      KLLM_THROW("FlashInfer only supports fp16/bfloat16 input and output!");
    } else {
      flashinfer_prefill_helper_ = FlashInferResourceManager::GetPrefillHelper(rank_);
      if (!flashinfer_prefill_helper_) {
        flashinfer_prefill_helper_ = std::make_shared<
            llm_kernels::nvidia::FlashinferBatchPrefillHelper<SCALAR_T, KV_DTYPE, SCALAR_T, int32_t>>();
        FlashInferResourceManager::SetPrefillHelper(rank_, flashinfer_prefill_helper_);
        KLLM_LOG_DEBUG << fmt::format("Rank[{}] Layer[{}] Created FlashInfer prefill helper", rank_, layer_index_);
      }
    }
  }

  // FlashInfer reuses its Plan across layers when told this is the first layer on the node. Each
  // bucket has its own num_seqs / kv_indices, so multi-bucket dispatch must re-plan every call.
  // Other backends ignore the flag.
  const bool is_first_layer_on_node = (this->layer_index_ == 0) || multi_bucket;
  InvokePagedAttention<SCALAR_T, CACHE_T, KV_DTYPE>(
      skipped_context_out_ptr, skipped_context_query_ptr, k_list, v_list, context_lens.GetPtr<void>(), max_tokens,
      this->context_->device->GetPrimaryComputeStream().Get(), cache_offset.GetPtr<void>(), batch_size,
      this->num_heads_, this->head_size_, this->num_kv_heads_, this->stride_size_, this->block_token_num_,
      this->k_scale_, this->v_scale_, batch_size, rotary_embedding_pos.GetPtr<void>(),
      rotary_embedding_mask.GetPtr<void>(), total_tokens, this->rotary_embedding_cuda_, workspace.GetPtr<void>(),
      this->layernorm_eps_, this->use_qk_norm_, inputs.query_layernorm_weight->GetPtr<void>(),
      inputs.key_layernorm_weight->GetPtr<void>(), workspace.GetTotalBytes(), this->rank_, this->alibi_slopes_,
      qkv_workspace.GetPtr<void>(),
      shared_device_workspace_ != nullptr ? shared_device_workspace_->GetPtr<void>() : nullptr,
      shared_pinned_host_workspace_, k_cache_ptr, v_cache_ptr, block_table_ptr, kv_cache_block_num, max_blocks_per_seq,
      this->enable_qk_pre_norm_before_rotary_pos_, this->no_rope_, this->attn_temperature_tuning_, this->attn_scale_,
      this->floor_scale_, this->enable_blocked_multi_token_forwarding_kv_, is_first_layer_on_node,
      use_flashinfer_for_decode_, use_hpc_attention_, inputs.allow_paged_fa3,
      this->workspace_buffer_ ? this->workspace_buffer_->GetPtr<void>() : nullptr, flashinfer_prefill_helper_.get());

  return Status();
}

}  // namespace ksana_llm
