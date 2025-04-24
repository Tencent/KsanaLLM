/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/layers/paged_mla_attention_layer.h"
#include "ksana_llm/kernels/nvidia/kernel_wrapper.h"

namespace ksana_llm {

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedMlaAttentionLayer<SCALAR_T, CACHE_T, KV_DTYPE>::Init(const std::vector<std::any>& parameters,
                                                                 std::shared_ptr<Context> context, int rank) {
  return AttentionLayer<SCALAR_T>::Init(parameters, context, rank);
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
Status PagedMlaAttentionLayer<SCALAR_T, CACHE_T, KV_DTYPE>::Forward(const std::vector<Tensor>& input_tensors,
                                                                    std::vector<Tensor>& output_tensors) {
  // PagedAttention部分
  // input_tensors:
  //   0: 临时空间
  //   1: int_input_tokens_tensor
  //   2: kv_list
  //   3: kv_cache_offset_tensor
  //   4: rotary_embedding_pos
  //   5: rotary_embedding_mask
  //   6: workspace 空间
  //   7: forward_shape (multi_token_request_num, multi_token_request_max_tokens, context_total_block_num,
  //      single_token_request_num, single_token_request_max_tokens, decode_total_block_num)
  //   8: 用于存储 qk 的临时空间(TODO:)
  //   9: query_layernorm_weight (if not use_qk_norm, value is nullptr)
  //  10: key_layernorm_weight (if not use_qk_norm, value is nullptr)
#ifdef ENABLE_FLASH_ATTN_WITH_CACHE
  //   11: kv_cache_base_ptr_tensor: [layer_num, 2]
  //   12: block_table: [batch_size, max_tokens]
#endif
  // output_tensors:
  //   0: paged attention output
  const Tensor& query = input_tensors[0];
  const Tensor& context_lens = input_tensors[1];
  // 块的位移情况
  // 如上kv_list的情况
  // 一块有8个token时
  // context_lens是17,41
  // input_offse是0,17,58
  // cache_offset是0,3,9
  const Tensor& kv_list = input_tensors[2];
  const Tensor& cache_offset = input_tensors[3];
  size_t multi_token_request_num = input_tensors[7].shape[0];
  const Tensor& rotary_embedding_pos = input_tensors[4];
  const Tensor& rotary_embedding_mask = input_tensors[5];
  const Tensor& workspace = input_tensors[6];
  const Tensor& qkv_workspace = input_tensors[8];
  int layer_block_num = input_tensors[7].shape[5];
  int context_layer_block_num = input_tensors[7].shape[2];
  int max_tokens = input_tensors[7].shape[4];
  int batch_size = input_tensors[7].shape[3];
  int total_tokens = batch_size;
  size_t context_tokens = query.shape[0] - batch_size;
  void** k_list_base = (kv_list.GetPtr<void*>() + this->layer_num_ * context_layer_block_num * 2);
  void** k_list = k_list_base + static_cast<size_t>(this->layer_index_ * layer_block_num * 2);
  void** v_list = k_list + layer_block_num;
  Tensor& out = output_tensors[0];
  out.dtype = query.dtype;

  int64_t kv_cache_block_num = *(input_tensors[11].GetPtr<int64_t>());

  KLLM_LOG_DEBUG << "kv_cache_block_num " << kv_cache_block_num;
  void** layer_kv_cache_ptr = input_tensors[11].GetPtr<void*>() + 1;
  void* k_cache_ptr = layer_kv_cache_ptr[this->layer_index_ * 2];
  void* v_cache_ptr = layer_kv_cache_ptr[this->layer_index_ * 2 + 1];
  int32_t* block_table_ptr = input_tensors[12].GetPtr<int32_t>();
  int max_blocks_per_seq = input_tensors[12].shape[1];
  // for mla

  const Tensor& q_nope_tensor = input_tensors[13];
  // auto skipped_q_nope_ptr =
  //     q_nope_tensor.GetPtr<void>() + context_tokens * (q_nope_tensor.GetTotalBytes() / q_nope_tensor.shape[0]);
  // 权重吸收时外部已经做了偏移处理
  auto skipped_q_nope_ptr = q_nope_tensor.GetPtr<void>();
  const Tensor& q_pe_tensor = input_tensors[14];
  auto skipped_q_pe_ptr =
      q_pe_tensor.GetPtr<void>() + context_tokens * (q_pe_tensor.GetTotalBytes() / q_pe_tensor.shape[0]);
  const Tensor& compressed_kv_tensor = input_tensors[15];
  auto skipped_compressed_kv_ptr =
      compressed_kv_tensor.GetPtr<void>() +
      context_tokens * (compressed_kv_tensor.GetTotalBytes() / compressed_kv_tensor.shape[0]);
  const Tensor& k_pe_tensor = input_tensors[16];
  auto skipped_k_pe_ptr =
      k_pe_tensor.GetPtr<void>() + context_tokens * (k_pe_tensor.GetTotalBytes() / k_pe_tensor.shape[0]);

  void* kv_b_nope_proj_weight = input_tensors[17].GetPtr<void>();
  void* v_head_proj_weight = input_tensors[18].GetPtr<void>();
  void* o_proj_weight = input_tensors[19].GetPtr<void>();

  void* kv_b_nope_weight_scale = nullptr;
  void* v_head_weight_scale = nullptr;
  void* o_weight_scale = nullptr;
  if (this->mm_quant_mode_ == QUANT_BLOCK_FP8_E4M3) {
    kv_b_nope_weight_scale = input_tensors[17].weight_scales->GetPtr<void>();
    v_head_weight_scale = input_tensors[18].weight_scales->GetPtr<void>();
    o_weight_scale = input_tensors[19].weight_scales->GetPtr<void>();
  } else if (this->mm_quant_mode_ == QUANT_GPTQ) {
    kv_b_nope_weight_scale = input_tensors[17].scales->GetPtr<void>();
    v_head_weight_scale = input_tensors[18].scales->GetPtr<void>();
    o_weight_scale = input_tensors[19].scales->GetPtr<void>();
  }

  size_t o_proj_dim = input_tensors[19].shape[1];
  if (this->mm_quant_mode_ == QUANT_BLOCK_FP8_E4M3) {
    o_proj_dim = input_tensors[19].shape[0];
  }
  out.shape = {query.shape[0], o_proj_dim};
  // end for mla

  // KLLM_LOG_DEBUG << "context_tokens " << context_tokens;
  // KLLM_LOG_DEBUG << "skipped_q_nope_ptr " << skipped_q_nope_ptr << " " << q_nope_tensor.GetPtr<void>();
  // KLLM_LOG_DEBUG << "skipped_q_pe_ptr " << skipped_q_pe_ptr << " " << q_pe_tensor.GetPtr<void>();
  // KLLM_LOG_DEBUG << "skipped_compressed_kv_ptr " << skipped_compressed_kv_ptr << " " <<
  // compressed_kv_tensor.GetPtr<void>(); KLLM_LOG_DEBUG << "skipped_k_pe_ptr " << skipped_k_pe_ptr << " " <<
  // k_pe_tensor.GetPtr<void>();
  auto skipped_context_out_ptr = out.GetPtr<void>() + context_tokens * (out.GetTotalBytes() / out.shape[0]);
  auto skipped_context_query_ptr = query.GetPtr<void>() + context_tokens * (query.GetTotalBytes() / query.shape[0]);
  auto skipped_context_cache_offset_ptr =
      cache_offset.GetPtr<void>() + (multi_token_request_num + 1) * GetTypeSize(cache_offset.dtype);
  auto skipped_context_rotary_embedding_pos_ptr =
      rotary_embedding_pos.GetPtr<void>() +
      (rotary_embedding_pos.shape[0] - batch_size) * GetTypeSize(rotary_embedding_pos.dtype);
  auto skipped_context_rotary_embedding_mask_ptr =
      rotary_embedding_mask.GetPtr<void>() +
      (rotary_embedding_mask.shape[0] - batch_size) * GetTypeSize(rotary_embedding_mask.dtype);
  std::shared_ptr<Tensor>& work_buffer = this->workspace_buffer_;
  void* fp8_work_buffer = work_buffer == nullptr ? nullptr : work_buffer->GetPtr<void>();

  void* w_q_uk_weight = input_tensors[20].GetPtr<void>();
  // Absorb
  if (w_q_uk_weight) {
    KLLM_LOG_DEBUG << "InvokeAbsorbMlaPagedAttention";
    void* w_q_uk_weight_scale =
        input_tensors[20].weight_scales == nullptr ? nullptr : input_tensors[20].weight_scales->GetPtr<void>();
    void* w_uv_o_weight = input_tensors[21].GetPtr<void>();
    void* w_uv_o_weight_scale =
        input_tensors[21].weight_scales == nullptr ? nullptr : input_tensors[21].weight_scales->GetPtr<void>();

    const Tensor& tile_scheduler_metadata_tensor = input_tensors[22];
    const Tensor& num_splits_tensor = input_tensors[23];
    InvokeAbsorbMlaPagedAttention<SCALAR_T, CACHE_T, KV_DTYPE>(
        skipped_context_out_ptr, skipped_context_query_ptr, skipped_q_nope_ptr, skipped_q_pe_ptr,
        skipped_compressed_kv_ptr, skipped_k_pe_ptr, w_q_uk_weight, nullptr, w_uv_o_weight, w_q_uk_weight_scale,
        nullptr, w_uv_o_weight_scale, o_proj_dim, fp8_work_buffer, this->context_->ext->GetCublasHandles()[this->rank_],
        this->context_->ext->GetCublasLtHandles()[this->rank_], k_list, v_list, context_lens.GetPtr<void>(), max_tokens,
        this->context_->GetComputeStreams()[this->rank_].Get(), skipped_context_cache_offset_ptr, batch_size,
        this->num_heads_, this->qk_rope_head_dim_, this->qk_nope_head_dim_, this->kv_lora_rank_, this->v_head_dim_,
        this->head_size_, this->num_kv_heads_, this->stride_size_, this->block_token_num_, this->k_scale_,
        this->v_scale_, batch_size, skipped_context_rotary_embedding_pos_ptr, skipped_context_rotary_embedding_mask_ptr,
        total_tokens, this->attn_scale_, this->rotary_embedding_cuda_, tile_scheduler_metadata_tensor.GetPtr<void>(),
        num_splits_tensor.GetPtr<void>(), workspace.GetPtr<void>(), this->layernorm_eps_, this->use_qk_norm_,
        input_tensors[9].GetPtr<void>(), input_tensors[10].GetPtr<void>(), workspace.GetTotalBytes(), this->rank_,
        this->alibi_slopes_, qkv_workspace.GetPtr<void>(), k_cache_ptr, v_cache_ptr, block_table_ptr,
        kv_cache_block_num, max_blocks_per_seq);
    return Status();
  }
  InvokeMlaPagedAttention<SCALAR_T, CACHE_T, KV_DTYPE>(
      skipped_context_out_ptr, skipped_context_query_ptr, skipped_q_nope_ptr, skipped_q_pe_ptr,
      skipped_compressed_kv_ptr, skipped_k_pe_ptr, kv_b_nope_proj_weight, v_head_proj_weight, o_proj_weight,
      kv_b_nope_weight_scale, v_head_weight_scale, o_weight_scale, o_proj_dim, fp8_work_buffer,
      this->context_->ext->GetCublasHandles()[this->rank_], this->context_->ext->GetCublasLtHandles()[this->rank_],
      k_list, v_list, context_lens.GetPtr<void>(), max_tokens, this->context_->GetComputeStreams()[this->rank_].Get(),
      skipped_context_cache_offset_ptr, batch_size, this->num_heads_, this->qk_rope_head_dim_, this->qk_nope_head_dim_,
      this->kv_lora_rank_, this->v_head_dim_, this->head_size_, this->num_kv_heads_, this->stride_size_,
      this->block_token_num_, this->k_scale_, this->v_scale_, batch_size, skipped_context_rotary_embedding_pos_ptr,
      skipped_context_rotary_embedding_mask_ptr, total_tokens, this->attn_scale_, this->rotary_embedding_cuda_,
      workspace.GetPtr<void>(), this->layernorm_eps_, this->use_qk_norm_, input_tensors[9].GetPtr<void>(),
      input_tensors[10].GetPtr<void>(), workspace.GetTotalBytes(), this->rank_, this->alibi_slopes_,
      qkv_workspace.GetPtr<void>(), k_cache_ptr, v_cache_ptr, block_table_ptr, kv_cache_block_num, max_blocks_per_seq,
      this->mm_quant_mode_);

  return Status();
}

using llm_kernels::utils::KVCacheType;
template class PagedMlaAttentionLayer<float, float, KVCacheType::kAuto>;
template class PagedMlaAttentionLayer<float, uint8_t, KVCacheType::kFp8E4M3>;
template class PagedMlaAttentionLayer<float, uint8_t, KVCacheType::kFp8E5M2>;
template class PagedMlaAttentionLayer<half, half, KVCacheType::kAuto>;
template class PagedMlaAttentionLayer<half, uint8_t, KVCacheType::kFp8E4M3>;
template class PagedMlaAttentionLayer<half, uint8_t, KVCacheType::kFp8E5M2>;
#ifdef ENABLE_BFLOAT16
template class PagedMlaAttentionLayer<__nv_bfloat16, __nv_bfloat16, KVCacheType::kAuto>;
template class PagedMlaAttentionLayer<__nv_bfloat16, uint8_t, KVCacheType::kFp8E4M3>;
template class PagedMlaAttentionLayer<__nv_bfloat16, uint8_t, KVCacheType::kFp8E5M2>;
#endif

}  // namespace ksana_llm
