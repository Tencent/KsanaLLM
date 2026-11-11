/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/base_layer.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "models/communicator/dcp_communicator.h"
#include "modules/attention/compressor.h"
#include "modules/basic/linear.h"

namespace ksana_llm {

// C4 Indexer module for DeepSeek V4 topk selector with compress-4 key compression.
class C4Indexer {
 public:
  C4Indexer(int layer_idx, const LayerCreationContext& creation_context,
            const ModelCreationConfig& model_creation_config);

  ~C4Indexer() = default;

  // Full forward pass:
  //   1. kv_compressed = compressor_(x)
  //   2. weights = weights_proj_(x)
  //   3. q = wq_b_(qr)
  //   4. topk_indices = indexer(q, kv_compressed, weights)
  // Inputs:
  //   - x: hidden states [total_tokens, hidden_dim]
  //   - qr: query lora output [total_tokens, q_lora_rank]
  //   - workspace: intermediate buffer for compressor and indexer
  // Outputs:
  //   - q_indexer_tensors: qr projected by wq_b [total_tokens, n_heads, head_dim]
  //   - topk_indices: top-k block indices [total_tokens, index_topk]
  // CP-local mode (PCP, both non-null): x/qr stay FULL-sequence for the K side (compressor's compressed
  //   KV must be global), while cp_local_x/cp_local_qr drive the Q side (weights_proj/wq_b/top-k rows)
  //   at THIS rank's zigzag-local token count only. dp_context_tokens (see PrepareCpLocalFlashIndexer)
  //   is the local prefill count in this mode, so the flash branch scores local Q against global K.
  // DCP-only params (dcp_size_ == 1: all four are ignored; pass nullptr):
  //   - dcp_raw_topk_indices: scratch for this rank's LOCAL LOGICAL top-K positions
  //   - dcp_local_topk_scores: corresponding scores for the above
  //   - dcp_global_topk_positions: output of MergeDcpTopK (GLOBAL LOGICAL positions, same on all ranks)
  //   - dcp_communicator: must be non-null when dcp_size_ > 1
  Status Forward(const Tensor& x, const Tensor& qr, const Tensor& workspace, std::vector<Tensor>& q_indexer_tensors,
                 Tensor& topk_indices, ForwardingContext& forwarding_context, Tensor* dcp_raw_topk_indices = nullptr,
                 Tensor* dcp_local_topk_scores = nullptr, Tensor* dcp_global_topk_positions = nullptr,
                 std::shared_ptr<DcpCommunicator> dcp_communicator = nullptr, const Tensor* cp_local_x = nullptr,
                 const Tensor* cp_local_qr = nullptr);

 private:
  const int layer_idx_;

  // Model parameters
  size_t n_heads_;     // number of index heads (dsa_config.index_n_heads)
  size_t head_dim_;    // index head dimension (dsa_config.index_head_dim)
  size_t index_topk_;  // top-k value (dsa_config.index_topk)
  size_t block_size_;  // block size for KV cache

  // Linear layers
  std::unique_ptr<Linear> wq_b_;          // Query projection (q_lora_rank -> n_heads * head_dim)
  std::unique_ptr<Linear> weights_proj_;  // Weights projection (dim -> n_heads)

  // Compressor for key compression (is_in_indexer=true, compress_ratio=4)
  std::unique_ptr<Compressor> compressor_;

  // Flash and paged indexer layers for top-k block selection
  std::unique_ptr<BaseLayer> flash_sparse_mla_indexer_layer_;
  std::unique_ptr<BaseLayer> paged_sparse_mla_indexer_layer_;

  // Decode context parallelism: mirrors DcpCommunicator's dcp_size. 1 when disabled.
  int dcp_size_ = 1;
};

}  // namespace ksana_llm
