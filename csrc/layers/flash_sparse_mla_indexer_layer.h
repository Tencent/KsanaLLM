/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "configure/model_structures.h"  // For RoPEScalingFactor
#include "layers/base_layer.h"
#include "layers/kpool_types.h"

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/rotary_embedding/rotary_embedding.h"
#endif

namespace ksana_llm {

class FlashSparseMlaIndexerLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;
  struct FlashSparseMlaIndexerParams {
    const Tensor* q;
    const Tensor* k;
    const Tensor* k_norm_weight;
    const Tensor* k_norm_bias;
    float k_norm_eps;
    const Tensor* weights;
    const Tensor* quant_workspace;
    const Tensor* rotary_embedding_pos;
    const Tensor* store_out_loc = nullptr;
    const Tensor* seq_len_offset;
    const Tensor* block_table;
    const Tensor* cu_seq_len_start = nullptr;
    const Tensor* cu_seq_len_end;
    const Tensor* cu_seq_len_k_start;
    const Tensor* cu_seq_len_k_end;
    const Tensor* batch_indices;
    const Tensor* layer_kv_cache_ptr;
    const Tensor* chunk_token_starts_host;
    const Tensor* chunk_kv_token_ranges_host;
    const Tensor* chunk_max_compressed_kv_lens_host;
    // Scalars formerly encoded in forward_shape (input[14]):
    int batch_size;           // shape[7]
    int total_prefix_tokens;  // shape[11]
    const Tensor* gate_score = nullptr;
    const Tensor* index_kpool_compress_ape = nullptr;
    const Tensor* layer_kpool_state_ptr = nullptr;
    const Tensor* kpool_state_buffer = nullptr;
    const KpoolAssemblePlan* kpool_assemble_plan = nullptr;
    const KpoolTailScatterPlan* kpool_tail_scatter_plan = nullptr;
    const Tensor* kpool_seq_lens = nullptr;
    const std::vector<int32_t>* kpool_seq_lens_host = nullptr;
    // Derived once per step in the attention meta builder; identical for all layers.
    const Tensor* kpool_visible_lengths = nullptr;
    // Packed [lengths, {0, rows}, pool counts, tail remainders] for the all-visible
    // expand path, built once per step in the attention meta builder.
    const Tensor* kpool_visible_row_data = nullptr;
    // Per-token prefix length inside its own request; the dense top-k ranks each
    // row over exactly that many columns.
    const Tensor* dense_local_lengths = nullptr;
    const Tensor* kpool_tail_lengths = nullptr;
    const Tensor* kpool_query_starts = nullptr;              // [batch + 1], request boundaries
    const Tensor* kpool_pages = nullptr;                     // [batch, page_stride], identity page table
    const std::vector<int32_t>* kpool_qlod_host = nullptr;   // [batch][2] = {0, rows}
    const std::vector<int32_t>* kpool_kvlod_host = nullptr;  // [batch][2] = {0, pooled_len}
    const Tensor* kpool_qlod = nullptr;
    const Tensor* kpool_kvlod = nullptr;
    const Tensor* hierarchical_candidate_blocks = nullptr;
    const Tensor* cu_seq_len_blocks = nullptr;
    // Request Q boundaries, not compute chunks (which may contain several requests).
    const std::vector<int32_t>* kpool_query_starts_host = nullptr;
#ifdef ENABLE_KUNLUN
    const std::vector<int32_t>* cu_seq_len_end_host = nullptr;
    const Tensor* chunk_meta = nullptr;
    const std::vector<int32_t>* chunk_meta_host = nullptr;
    const std::vector<size_t>* chunk_meta_offsets = nullptr;
    int attn_head_dim = 0;  // Nonzero: emit flat attention-cache rows; zero: retain physical slots.
#endif
    // DCP only (dcp_size > 1): companion outputs for the cross-rank indexer top-K merge (see
    // DcpCommunicator::MergeDcpTopK). Non-null only when the caller enabled DCP for this layer.
    // out_raw_topk_indices: [tokens, index_topk] int32. The LOGICAL (pre-page-table) position of
    //   each selected local top-K entry -- the same value `output` holds before page_table folds
    //   it into a physical cache slot. Emitted by TopKLayer::Forward's DUAL_OUTPUT mode whenever a
    //   non-null Tensor is passed here.
    // out_local_topk_scores: [tokens, index_topk] float32. The indexer score at each of those
    //   positions, gathered from this call's own local score matrix.
    Tensor* out_raw_topk_indices = nullptr;
    Tensor* out_local_topk_scores = nullptr;
  };
  virtual Status Forward(const FlashSparseMlaIndexerParams& params, Tensor* output,
                         const LayerExecContext& exec_ctx = {});

  // Get workspace size needed for this layer
  virtual size_t GetWorkspaceSize() override;

#ifndef ENABLE_KUNLUN
  // Workspace layout.
  struct FlashWorkspace {
    // Region sizes (static; set by GetWorkspaceSize)
    size_t k_fp8_bytes = 0;
    size_t head_bytes = 0;  // max(k_fp8 + k_scale, topkv2_metadata)
    size_t hier_bytes = 0;
    // Per call: views into the caller-provided quant workspace.
    uint8_t* q_fp8_ptr;
    float* q_scale_ptr;
    // Re-based every Forward from base + sizes.
    uint8_t* topkv2_metadata_ptr;
    uint8_t* k_fp8_ptr;
    float* k_scale_ptr;
    uint8_t* hierarchical_flags_ptr;  // hierarchical consumer only
    float* logits_ptr;                // pinned at the workspace end
  };
#endif

 private:
  template <typename SCALAR_T>
  Status ForwardT(const FlashSparseMlaIndexerParams& p, Tensor* output);

 protected:
  // Model parameters
  int n_heads_;                          // number of index heads
  int head_dim_;                         // index head dimension
  int rope_head_dim_;                    // rope head dimension
  int index_topk_;                       // top-k value
  int block_size_;                       // kv block size: number of tokens in one block
  int page_bits_;                        // log2(block_size)
  float n_heads_inv_sqrt_;               // n_heads ** -0.5
  float softmax_scale_;                  // head_dim ** -0.5
  int max_seq_len_;                      // max sequence length
  int layer_index_;                      // layer index
  int layer_num_;                        // number of layers on this node
  size_t max_step_token_num_;            // max step token num from runtime_config
  size_t max_chunked_q_tokens_;          // max Q tokens per logits chunk
  size_t max_chunked_kv_tokens_;         // max KV tokens per chunk
  bool scale_ue8m0_;                     // use ue8m0 format for fp8 scales
  bool is_neox_;                         // true: NeoX style rotary, false: GPT-J interleaved style
  const void* cos_sin_cache_ = nullptr;  // device [max_position, rope_head_dim], cos then sin
  int rope_max_position_ = 0;
  size_t compress_ratio_;  // for indexer using compressor
  bool use_kpool_;         // kpool path, inferred from (index_topk == 2048 && compress_ratio == 4)
#ifdef ENABLE_KUNLUN
  Tensor visible_identity_pages_;  // Immutable token-position mapping, owned by this layer.
  // Dense (non-kpool) top-k maps a column to begin + column through this table.
  Tensor token_identity_;  // Immutable 0..max_step_token_num-1 page table.
#endif
  int64_t block_stride_;               // stride of KV block in cache elements
  int hierarchical_mode_;              // two-level top-k: 0 = off, 1 = source, 2 = consumer
  uint32_t hierarchical_topk_blocks_;  // level-one top-k over blocks, source only
  uint32_t hierarchical_block_size_;   // compressed positions per block

#ifndef ENABLE_KUNLUN
  FlashWorkspace ws_;
#endif

  std::unique_ptr<BaseLayer> topk_layer_;  // shared topk dispatch logic

#ifdef ENABLE_CUDA
  // RoPE embedding
  std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda> rotary_embedding_cuda_;
#endif
};

}  // namespace ksana_llm
