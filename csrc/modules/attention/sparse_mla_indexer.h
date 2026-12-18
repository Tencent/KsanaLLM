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
  SparseMlaIndexer(int layer_idx, LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config,
                   std::shared_ptr<LayerWorkspaceManager> query_workspace_mgr = nullptr);

  ~SparseMlaIndexer() = default;

  // Forward pass
  // Inputs:
  //   - x: hidden states [batch, seq_len, hidden_dim]
  //   - qr: query lora output [batch, seq_len, q_lora_rank]
  //   - workspace: store intermediate results
  //   - context_use_dsa: whether to use DSA for context tokens,
  //                      if not, only need to store K into the KV cache of indexer
  // Outputs:
  //   - topk_indices: top-k indices [batch, seq_len, n_heads, index_topk].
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
  //   - projected_input: optional precomputed FP32 weights_proj output. When non-null, x is only
  //     used for shape[0]; its storage may already hold workspace intermediates. Requires
  //     context_use_dsa, index_kpool <= 1, dedicated q_indexer_out, and latent on KV-source layers.
  // query_workspace_mgr supplies shared quantized Q rows/scales. Kunlun passes
  // INT8 qr; CUDA retains the BF16 view and its logical row count for GEMM
  // dispatch, while both Q projections consume the shared FP8 workspace.
  //
  // pcp_local: PCP (cp_size > 1) rank-local run. x/qr and the produced top-k rows then cover only
  // this rank's own prefill rows followed by its decode rows, instead of the CP group's gathered
  // full width, and the indexer reads the CP-localized metadata pair (Q side rank-local, K side --
  // chunks, seq_len offsets, compressed-KV ranges -- still global) from DeepSeekV41's local indexer
  // metas. The K store is unaffected: it always covers every token because the indexer KV pool is
  // replicated, and its input (the compressor's full-width latent) is already full-sequence.
  Status Forward(const Tensor& x, const Tensor& qr, const Tensor& workspace, const bool context_use_dsa,
                 Tensor& topk_indices, ForwardingContext& forwarding_context, const Tensor* latent,
                 const Tensor* cp_full_rotary_pos = nullptr, Tensor* q_indexer_out = nullptr,
                 const Tensor* projected_input = nullptr, bool pcp_local = false);

  struct PreparedForward {
    size_t total_tokens{0};
    size_t dp_decode_tokens{0};
    size_t dp_context_tokens{0};
    bool context_use_dsa{false};
    Tensor k_indexer;
    Tensor weights;
    Tensor gate_score;
    Tensor q_indexer;
    Tensor quant_workspace;
  };

  Status ForwardProjections(const Tensor& x, const Tensor& qr, const Tensor& workspace, const bool context_use_dsa,
                            ForwardingContext& forwarding_context, const Tensor* latent, Tensor* q_indexer_out,
                            const Tensor* projected_input, PreparedForward* out);

  Status ForwardIndexLayers(const PreparedForward& prep, Tensor& topk_indices, ForwardingContext& forwarding_context,
                            const Tensor* cp_full_rotary_pos = nullptr,
                            const LayerExecContext& exec_ctx = LayerExecContext{}, bool pcp_local = false);

#ifdef ENABLE_KUNLUN
  bool SupportsSpInputGather(bool context_use_dsa, size_t dp_context_tokens) const;
  size_t SpInputGatherRowBytes(DataType act_dtype) const;
  Status ForwardSpInputProjections(const Tensor& local_x, size_t local_tokens, size_t total_tokens,
                                   const Tensor& workspace, bool context_use_dsa, ForwardingContext& forwarding_context,
                                   PreparedForward* out);
  Status ForwardSpQueryAndQuant(const Tensor& qr, Tensor* q_indexer_out, PreparedForward* out);

  uint32_t IndexKpool() const { return index_kpool_; }
#endif

  Status ProjectWeights(const Tensor& x, Tensor& weights) { return weights_proj_->Forward(x, weights); }

 private:
#ifdef ENABLE_KUNLUN
  // Only the scoring owner reads these projected decode rows. Keep full-stride
  // output views so the existing paged layer can slice without a query gather.
  Status ProjectScoringQueries(const Tensor& qr, Tensor& output, size_t prefill, size_t decode, bool context_use_dsa,
                               ForwardingContext& context);
  bool pcp_query_sharding_ = false;
#endif
  const int layer_idx_;
  bool is_kv_source_ = true;
  // Kunlun passes its routed indexer views through indexer_meta only for V4.1 models; the
  // kpool path (GLM5) still reads the per-field views.
  bool is_v41_model_ = false;

  // Model parameters (actively used)
  size_t n_heads_;              // number of index heads
  size_t head_dim_;             // index head dimension
  size_t index_topk_ = 0;       // top-k value (0 when DSA indexer disabled at construction, never used then)
  uint32_t index_kpool_ = 1;    // k-pool compression
  int64_t last_gate_rows_ = 0;  // rows handed to the k-pool gate by the last forward
  size_t block_size_;           // block size for quantization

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
