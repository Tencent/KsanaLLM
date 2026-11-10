/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "layers/compressor_layer.h"
#include "layers/flash_sparse_mla_indexer_layer.h"
#include "layers/paged_sparse_mla_indexer_layer.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "models/communicator/dcp_communicator.h"
#include "modules/basic/linear.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Sparse MLA Indexer module
// Implements the indexer logic for sparse multi-head latent attention
class SparseMlaIndexer {
 public:
  SparseMlaIndexer(int layer_idx, LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config);

  ~SparseMlaIndexer() = default;

  // Forward pass
  // Inputs:
  //   - x: hidden states [batch, seq_len, hidden_dim]
  //   - qr: query lora output [batch, seq_len, q_lora_rank]
  //   - workspace: store intermediate results
  //   - context_use_dsa: whether to use DSA for context tokens,
  //                      if not, only need to store K into the KV cache of indexer
  // Outputs:
  //   - topk_indices: top-k indices [batch, seq_len, n_heads, index_topk]. Under DCP (dcp_size_ > 1)
  //     for the decode rows, this ends up holding this rank's local (per-rank-physical) top-K -- the
  //     cross-rank-merged GLOBAL top-K is written into global_topk_positions instead, which is what
  //     PagedSparseMlaAttentionLayer must be fed (see MultiHeadLatentAttention::Forward).
  // DCP-only params (dcp_size_ == 1: all four are unused; pass default-constructed Tensors):
  //   - dcp_raw_topk_indices/dcp_local_topk_scores: transient scratch for the merge (see
  //     DcpCommunicator::MergeDcpTopK); shaped like topk_indices.
  //   - global_topk_positions: output of the merge, GLOBAL LOGICAL positions, identical on every
  //     rank; shaped like topk_indices.
  //   - dcp_communicator: must be non-null when dcp_size_ > 1.
  // Test hook: how many gate rows the last forward handed to the k-pool compress gate. In a mixed batch only the
  // context rows may be scored, so a case can assert this is dp_context_tokens and not the whole batch. Zero when
  // the forward did not take the k-pool branch.
  int64_t LastGateRows() const { return last_gate_rows_; }


  // PCP-only param:
  //   - cp_full_rotary_pos: full-sequence, per-request-relative rotary positions covering exactly
  //     the flash (prefill) rows of `x`. Must be passed whenever the caller hands this module the CP
  //     group's FULL gathered token set rather than this rank's zigzag-local rows, because
  //     FlashAttentionMeta::rotary_embedding_pos is then sized/filled for the LOCAL rows only (see
  //     StandardFlashAttentionMetaBuilder::PrepareFlashRotary's cp_size > 1 branch) -- reading it at
  //     full width both mis-rotates every row and runs past the view's end. nullptr on every non-CP
  //     path, where the meta's own tensor already matches x row-for-row.
  //   - q_indexer_out: scratch for the projected indexer Q, at least [total_tokens, n_heads_,
  //     head_dim_] in x's dtype. When null the Q is written OVER `x` instead (x is dead by that
  //     point), which is only sound while index_n_heads * index_head_dim <= hidden_size --
  //     Tensor::GetView does no bounds checking, so a model violating that silently writes past x's
  //     allocation. Callers whose model does not satisfy it must pass a buffer; DeepSeekV4's
  //     C4Indexer takes the equivalent q_indexer_buffer from its caller unconditionally.
  Status Forward(const Tensor& x, const Tensor& qr, const Tensor& workspace, const bool context_use_dsa,
                 Tensor& topk_indices, ForwardingContext& forwarding_context,
                 const Tensor* latent,
                 Tensor& dcp_raw_topk_indices,
                 Tensor& dcp_local_topk_scores, Tensor& global_topk_positions,
                 std::shared_ptr<DcpCommunicator> dcp_communicator,
                 const Tensor* cp_full_rotary_pos = nullptr,
                 Tensor* q_indexer_out = nullptr);

 private:
  const int layer_idx_;
  bool is_kv_source_ = true;
  // Kunlun passes its routed indexer views through indexer_meta only for V4.1 models; the
  // kpool path (GLM5) still reads the per-field views.
  bool is_v41_model_ = false;

  // Model parameters (actively used)
  size_t n_heads_;            // number of index heads
  size_t head_dim_;           // index head dimension
  size_t index_topk_ = 0;     // top-k value (0 when DSA indexer disabled at construction, never used then)
  uint32_t index_kpool_ = 1;  // k-pool compression
  int64_t last_gate_rows_ = 0;  // rows handed to the k-pool gate by the last forward (see LastGateRows)
  size_t block_size_;         // block size for quantization
  // Decode context parallelism: mirrors MultiHeadLatentAttention::dcp_size_. 1 when disabled.
  int dcp_size_ = 1;

  // Layers
  std::shared_ptr<Linear> wq_b_;                       // Query projection (q_lora_rank -> n_heads * head_dim)
  std::shared_ptr<Linear> wk_;                         // Key projection (dim -> head_dim)
  std::shared_ptr<Linear> weights_proj_;               // Weights projection (dim -> n_heads)
  std::shared_ptr<Linear> index_kpool_compress_gate_;  // Optional k-pool gate projection (hidden_dim -> head_dim)

  // APE weight
  Tensor index_kpool_compress_ape_;

  // Key layer norm parameters
  Tensor k_norm_weight_;
  Tensor k_norm_bias_;
  float k_norm_eps_;

  // Flash and paged indexer layers
  std::unique_ptr<FlashSparseMlaIndexerLayer> flash_sparse_mla_indexer_layer_;
  std::unique_ptr<PagedSparseMlaIndexerLayer> paged_sparse_mla_indexer_layer_;

  // DeepSeek V4.1 fields
  uint32_t v41_compress_ratio_ = 0;
  std::unique_ptr<CompressorLayer> compressor_layer_;
  int hierarchical_mode_ = 0;
};

}  // namespace ksana_llm
