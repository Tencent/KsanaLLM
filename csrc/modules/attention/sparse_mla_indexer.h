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
  //   - x: hidden states [total_tokens, hidden_dim]
  //   - qr: query lora output [total_tokens, q_lora_rank]
  //   - workspace: store intermediate results
  //   - context_use_dsa: whether to use DSA for context tokens,
  //                      if not, only need to store K into the KV cache of indexer
  //   - latent: optional [total_tokens, head_dim]; when given it replaces x
  //     as wk's input (the compressor's published latent on kv-source layers);
  //     when null, wk consumes x instead
  // Outputs:
  //   - topk_indices: top-k indices [total_tokens, topk_cols]
  Status Forward(const Tensor& x, const Tensor& qr, const Tensor& workspace, const bool context_use_dsa,
                 Tensor& topk_indices, ForwardingContext& forwarding_context, const Tensor* latent = nullptr);

 private:
  const int layer_idx_;
  // False on a pure index-source layer: skip wk and the K store, read
  // the shared indexer cache. True everywhere else.
  bool is_kv_source_ = true;

  // Model parameters (actively used)
  size_t n_heads_;            // number of index heads
  size_t head_dim_;           // index head dimension
  uint32_t index_kpool_ = 1;  // k-pool compression
  size_t block_size_;         // block size for quantization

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

  // This layer's V4.1 compress ratio (1 or 2); 0 when not V4.1.
  uint32_t v41_compress_ratio_ = 0;
  std::unique_ptr<CompressorLayer> compressor_layer_;

  // Hierarchical top-k mode: 0 = off, 1 = source (publish the keep mask),
  // 2 = consumer (restrict scores to the published candidate blocks).
  int hierarchical_mode_ = 0;
};

}  // namespace ksana_llm
