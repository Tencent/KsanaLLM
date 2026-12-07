/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/attention_layer.h"

namespace ksana_llm {

struct PagedAttentionInputs {
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  const Tensor* query;
  const Tensor* context_lens;
  const Tensor* kv_list;
  const Tensor* cache_offset;
  const Tensor* rotary_embedding_pos;
  const Tensor* rotary_embedding_mask;
  const Tensor* workspace;
  const Tensor* forward_shape;
  const Tensor* qkv_workspace;
  const Tensor* query_layernorm_weight;
  const Tensor* key_layernorm_weight;
  const Tensor* layer_kv_cache_ptr;
  const Tensor* block_table;
  // Per-bucket overrides, set by PagedAttention::Forward only when `page_metas` holds more than one
  // q_seq_len bucket (MTP verify mixed with fresh decodes). The tensors above are already
  // per-bucket views; these describe which slice of the shared query/output buffers this bucket
  // occupies. Left at their defaults the layer reads the whole decode region out of forward_shape,
  // which is byte-identical to the single-bucket behaviour.
  int bucket_batch_size = -1;
  int bucket_token_num = -1;
  int bucket_offset_tokens = 0;  // tokens of preceding buckets, relative to the decode region
  // AUTO paged FA3 opt-in. Only the split Draft cache is validated today.
  bool allow_paged_fa3 = false;
#  ifdef ENABLE_DCU
  bool use_qwen_paged_fa = false;
  bool require_graph_safe_attention = false;
  // DFlash submits one fixed multi-token draft block through the native DAS
  // block-paged kernel instead of expanding it into independent decode rows.
  bool use_dflash_paged_fa = false;
#  endif
#elif defined(ENABLE_ACL)
  const Tensor* qkv_tensor;
  const Tensor* rotary_embedding_pos;
  const Tensor* layers_slot_mapping;
  const Tensor* layers_block_table;
  const Tensor* k_cache_blocks_base;
  const Tensor* v_cache_blocks_base;
  const Tensor* context_len_host;
  const Tensor* forward_shape;
  const Tensor* atb_attention_attr;
#elif defined(ENABLE_KUNLUN)
  // Same tensor protocol as Ascend/ATB, plus optional QK-Norm weights.
  const Tensor* qkv_tensor;
  const Tensor* rotary_embedding_pos;
  const Tensor* layers_slot_mapping;
  const Tensor* layers_block_table;
  const Tensor* k_cache_blocks_base;
  const Tensor* v_cache_blocks_base;
  const Tensor* context_len_device;  // DEVICE: context lengths [batch_size], int32
  const Tensor* forward_shape;
  const Tensor* atb_attention_attr;
  const Tensor* query_layernorm_weight = nullptr;
  const Tensor* key_layernorm_weight = nullptr;
#endif
};

class PagedAttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const PagedAttentionInputs& inputs, std::vector<Tensor>& output_tensors);

#ifdef ENABLE_CUDA
  // Override SetWorkspaceBuffer to initialize FlashInfer workspaces.
  virtual Status SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) override;

  // Initialize shared FlashInfer workspaces for the given rank.
  // This function should be called after Init() if using FlashInfer backend.
  void SetFlashInferWorkspace(int num_heads, int num_kv_heads, int head_dim, int rank);
#endif

 private:
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const PagedAttentionInputs& inputs, std::vector<Tensor>& output_tensors);

 private:
#ifdef ENABLE_ACL
  // ATB attention implement for ascend device, for ATB run with graph, each layer need's one kernel implement instance
  std::shared_ptr<llm_kernels::ascend::ATBAttention> atb_paged_attn_;
#endif
  bool enable_blocked_multi_token_forwarding_kv_;
#ifdef ENABLE_DCU
  bool paged_attention_warmed_ = false;
#endif
#ifdef ENABLE_CUDA
  bool use_flashinfer_for_decode_;
  bool use_hpc_attention_ = false;
  // Shared FlashInfer workspaces across all layers on the same rank.
  void* shared_pinned_host_workspace_ = nullptr;
  std::shared_ptr<Tensor> shared_device_workspace_;
  // Shared FlashInfer prefill helper across all layers on the same rank.
  std::shared_ptr<void> flashinfer_prefill_helper_;
#endif
};

}  // namespace ksana_llm
