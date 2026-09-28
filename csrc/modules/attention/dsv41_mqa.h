/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "layers/flash_dsv4_attention_layer.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "models/base/buffer_manager.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "modules/attention/compressor_v41.h"
#include "modules/attention/sparse_mla_indexer.h"
#include "modules/basic/bmm.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "utils/status.h"

namespace ksana_llm {

// Buffers used in DSV4.1 MQA attention.
// Pre-allocated once during model creation and shared across all DSV4.1 MQA layers.
struct Dsv41AttnBuffer {
  TensorBuffer* kv_compressed_output_buffer;  // [max_token_num, head_dim]
  TensorBuffer* topk_indices_buffer;          // [max_token_num, index_topk]
};

/*
 * Dsv41Mqa: Multi-Query Attention module for DeepSeek V4.1 (CSA2, compress_ratio 0/1/2).
 */
class Dsv41Mqa {
 public:
  Dsv41Mqa(int layer_idx, bool is_neox, LayerCreationContext& creation_context,
           ModelCreationConfig& model_creation_config, Dsv41AttnBuffer& dsv41_attn_buffer);
  ~Dsv41Mqa() = default;

  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 ForwardingContext& forwarding_context);

  // Pre-allocate dsv41_attn_buffer. Called once during model creation.
  static Status CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                              const RuntimeConfig& runtime_config, Dsv41AttnBuffer& dsv41_attn_buffer);

 private:
  template <typename LayerT>
  Status RunDsv4Attention(LayerT* attention_layer, StandardAttentionMeta& model_input_info,
                          MqaV41AttentionMeta& mqa_input_info, Tensor& q_tensor, Tensor& kv_tensor, Tensor& attn_output,
                          Tensor& topk_indices_tensor, Tensor& layer_kv_cache_ptr,
                          Tensor& layer_swa_kv_cache_ptr_tensor, size_t token_count, size_t token_offset,
                          size_t q_stride, size_t kv_stride);

 private:
  // ── Q path ──────────────────────────────────────────────────────────────────
  // wqkv_a: [hidden_size → q_lora_rank + head_dim], replicated
  std::unique_ptr<Linear> wqkv_a_proj_;
  // Parallel q_norm + kv_norm: strided RMSNorm on q_lora_rank and head_dim
  std::unique_ptr<Layernorm> qkv_a_norm_;
  // wq_b: [q_lora_rank → n_heads * head_dim], TP column-parallel
  std::unique_ptr<Linear> wq_b_proj_;

  // ── Attention ────────────────────────────────────────────────────────────────
  // Flash DSV4 attention (prefill/context phase)
  std::unique_ptr<FlashDsv4AttentionLayer> flash_dsv4_attention_layer_;
  // Paged DSV4 attention (decode phase)
  std::unique_ptr<PagedDsv4AttentionLayer> paged_dsv4_attention_layer_;
  // Attention sink weight: [n_local_heads, head_dim]
  Tensor attn_sink_weight_;

  // ── Output path ─────────────────────────────────────────────────────────────
  // wo_a: group-wise Bmm, einsum "tgd,grd->tgr"
  // weight shape [n_local_groups, o_lora_rank, head_dim * n_local_heads / n_local_groups]
  std::unique_ptr<Bmm> wo_a_bmm_;
  // wo_b: [o_groups * o_lora_rank → hidden_size], TP row-parallel
  std::unique_ptr<Linear> wo_b_proj_;

  // ── Flags & dimensions ───────────────────────────────────────────────────────
  // 0 = pure SWA, 1 = C1 (per-token latent), 2 = C2 (pair-pooled latent)
  uint32_t compress_ratio_;

  // Dimension fields derived from model config at construction time
  uint32_t head_dim_;      // qk_nope_head_dim + qk_rope_head_dim
  uint32_t q_lora_rank_;   // LoRA rank for Q projection
  uint32_t o_lora_rank_;   // LoRA rank for output projection
  size_t n_local_heads_;   // head_num / attn_tensor_parallel_size
  size_t o_local_groups_;  // o_groups / attn_tensor_parallel_size

  // ── Shared pre-allocated buffers ────────────────────────────────────────────
  Dsv41AttnBuffer& dsv41_attn_buffer_;

  // ── Compressor / Indexer ────────────────────────────────────────────────────
  // Non-null when this layer is a V4.1 kv-source layer (compress_ratio 1/2).
  std::unique_ptr<CompressorV41> compressor_v41_;
  // Non-null when this layer is a V4.1 index-source layer.
  std::unique_ptr<SparseMlaIndexer> sparse_mla_indexer_;
};

}  // namespace ksana_llm
