/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/attention_layer.h"

namespace ksana_llm {

class FlashAttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  // Typed parameters for the CUDA forward path.
  struct CudaForwardParams {
    const Tensor* qkv;
    const Tensor* token_offset;
    const Tensor* kv_list;
    const Tensor* prefix_offset;
    const Tensor* kv_cache_offset;
    const Tensor* rotary_embedding_pos;
    const Tensor* rotary_embedding_mask;
    const Tensor* src_flexible_rotary_embedding_pos;
    const Tensor* flexible_rotary_embedding_mask;
    const Tensor* dst_flexible_kv_cache;
    const Tensor* src_flexible_kv_cache;
    const Tensor* dst_flexible_token_idx;
    const Tensor* src_flexible_token_idx;
    const Tensor* flexible_offset_uint64;
    // Scalars formerly encoded in forward_shape (input[14]):
    int layer_block_num;  // shape[2]
    // Number of decode-stage TOKENS in this batch (shape[12], dp_decode_tokens). Used to carve the
    // prefill region out of the shared qkv buffer: prefill_tokens = qkv->shape[0] - decode_token_num.
    // This must be a token count, not a request count: with MTP verify each decode request carries
    // 1 + draft_num tokens, so the request count (shape[3]) over-counts the prefill region in any
    // mixed prefill+decode batch and AttenVarlen's per-token kernels then run past its end.
    int decode_token_num;
    int max_forwarding_tokens;  // shape[6]
    int batch_size;             // shape[7]
    int max_tokens;             // shape[8]
    const Tensor* query_layernorm_weight;
    const Tensor* key_layernorm_weight;
    bool use_cache;
    // Optional blocked-prefill / flashinfer-decode path (nullptr = disabled):
    const Tensor* kv_cache_base_ptr;
    const Tensor* block_table;
    const Tensor* input_without_prefix_offset;
    // AUTO paged FA3 opt-in. Only the split Draft cache is validated today.
    bool allow_paged_fa3 = false;
    // Optional DCU varlen metadata prepared once for this whole forward.
#  ifdef ENABLE_DCU
    const Tensor* precomputed_dense_cu_seqlens = nullptr;
    size_t total_k_tokens = 0;
    bool use_qwen_paged_fa = false;
    bool require_graph_safe_attention = false;

    bool has_cached_prefix = false;
#  endif
  };
  Status Forward(const CudaForwardParams& params, Tensor* output, const LayerExecContext& exec_ctx = {});
#endif

#ifdef ENABLE_ACL
  // Typed parameters for the Ascend ATB forward path.
  struct AclForwardParams {
    const Tensor* qkv;
    const Tensor* rotary_embedding_pos;
    const Tensor* layers_slot_mapping;
    const Tensor* k_cache_blocks_base;
    const Tensor* v_cache_blocks_base;
    const Tensor* context_len_host;
    // Scalars formerly encoded in forward_shape (input[6]):
    int batch_size;       // shape[0]
    int max_tokens;       // shape[1]
    int layer_block_num;  // shape[2]
    const Tensor* atb_attention_attr;
  };
  Status Forward(const AclForwardParams& params, Tensor* output, const LayerExecContext& exec_ctx = {});
#endif

#ifdef ENABLE_KUNLUN
  // Typed parameters for the Kunlun XPU forward path.
  // Same tensor protocol as Ascend/ATB, plus QK Norm weights.
  struct KunlunForwardParams {
    const Tensor* qkv;
    const Tensor* rotary_embedding_pos;
    const Tensor* layers_slot_mapping;
    const Tensor* k_cache_blocks_base;
    const Tensor* v_cache_blocks_base;
    // Scalars from CUDA 13D forward_shape (see forwarding_context.cpp):
    int batch_size;                    // shape[7] = dp_multi_token_request_num
    int max_tokens;                    // shape[8]
    int layer_block_num;               // shape[2]
    int single_token_request_num = 0;  // shape[9]；混部时 decode token 在 QKV 尾巴
    // shape[12] = dp_decode_tokens：decode 段的 TOKEN 数（非请求数）。用于从 [prefill|decode] 混排
    // QKV 里切出 prefill 段：prefill_tokens = qkv->shape[0] - decode_token_num。MTP verify 下每个
    // decode 请求带 1+draft_num 个 token，用请求数(shape[9])会少减、把 decode token 误留在 flash 段。
    int decode_token_num = 0;
    // xfa max_seq hints, precomputed in model_input (flash dp group) and passed via forward_shape,
    // replacing the per-layer HOST lod 逐差分. max_seq_q = max q_len (new tokens) = forward_shape[14].
    // max_seq_kv = extend ? max total_len (shape[8]) : max q_len (shape[14]): non-extend aliases
    // kvlod≡qlod so the kv span equals the q span; extend carries the full prefix+new kv length.
    int max_seq_q = 0;
    int max_seq_kv = 0;
    const Tensor* atb_attention_attr;
    // QK Norm weights (Kunlun-specific, for use_qk_norm)
    const Tensor* query_layernorm_weight;
    const Tensor* key_layernorm_weight;
    // HOST int32 cumulative q offsets [batch_size+1] (avoids per-layer D2H cumsum)
    const Tensor* qlod;
    // DEVICE mirror of qlod.
    const Tensor* qlod_device = nullptr;
    // Non-null block_table selects cached extend with the supplied main-model or draft KV pool;
    // both kvlod tensors and a positive max_blocks_per_seq are required. Otherwise, pure prefill
    // aliases the kernel's KV lod to Q lod. block_size comes from block_token_num_.
    // Full-KV offsets are cumulative: prefix_len = (kvlod[i+1]-kvlod[i]) - (qlod[i+1]-qlod[i]);
    // no separate cachelod field is needed.
    const Tensor* kvlod = nullptr;         // HOST int32 [batch_size+1] = dp_input_offset_int32_host_tensor
    const Tensor* kvlod_device = nullptr;  // DEVICE int32 [batch_size+1] = dp_input_offset_int32_tensor
    const Tensor* block_table = nullptr;   // DEVICE int32 = draft_layers_block_table / layers_flash_block_table
    // Actual block-table row stride; required for extend, unused when block_table is null.
    size_t max_blocks_per_seq = 0;
    // Whether this prefill batch populates the kv-cache tensors.
    bool use_cache;
  };
  Status Forward(const KunlunForwardParams& params, Tensor* output, const LayerExecContext& exec_ctx = {});
#endif

 private:
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const CudaForwardParams& p, Tensor* output);
#endif
#ifdef ENABLE_KUNLUN
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const KunlunForwardParams& p, Tensor* output);
#endif

 private:
#ifdef ENABLE_ACL
  // ATB attention implement for ascend device, for ATB run with graph, each layer need's one kernel implement
  // instance
  std::shared_ptr<llm_kernels::ascend::ATBAttention> atb_flash_attn_;
#endif
  bool enable_blocked_multi_token_forwarding_kv_;
  bool use_flashinfer_for_decode_;
  bool use_hpc_attention_ = false;
};

}  // namespace ksana_llm
