/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "configure/model_structures.h"  // For RoPEScalingFactor
#include "layers/base_layer.h"
#include "layers/kpool_types.h"

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/rotary_embedding/rotary_embedding.h"
#endif

namespace ksana_llm {

struct Dsv4IndexerBatchMeta;

class PagedSparseMlaIndexerLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  struct PagedSparseMlaIndexerParams {
    const Tensor* q;
    const Tensor* k;
    const Tensor* k_norm_weight;
    const Tensor* k_norm_bias;
    float k_norm_eps;
    const Tensor* weights;
    const Tensor* quant_workspace;
    const Tensor* rotary_embedding_pos;
    const Tensor* store_out_loc = nullptr;
    const Tensor* block_table;
    const Tensor* expanded_block_table = nullptr;
    const Tensor* cu_seq_len_start = nullptr;
    const Tensor* cu_seq_len_end;
    const Tensor* layer_kv_cache_ptr;
    const Tensor* schedule_meta;
    int64_t max_compressed_seq_len;  // per-page max(seq_len / compress_ratio), computed in PrepareMaxCompressedSeqLen
    // Scalar formerly encoded in schedule_meta.shape[2]:
    bool sched_meta_initialized;
    const Tensor* gate_score = nullptr;
    const Tensor* index_kpool_compress_ape = nullptr;
    const Tensor* layer_kpool_state_ptr = nullptr;
    // Exactly one is supplied for a nonempty KPOOL bucket: state_indices for
    // one K row per request, write_plan for a uniform multi-token bucket.
    const Tensor* kpool_state_indices = nullptr;
    const Tensor* kpool_state_buffer = nullptr;
    const Tensor* kpool_seq_lens = nullptr;
#ifdef ENABLE_KUNLUN
    const KunlunKpoolDecodeMeta* kunlun_decode_meta = nullptr;
    const std::vector<KunlunKpoolDecodeMeta>* kunlun_verify_meta = nullptr;
#endif
    // True while the caller is capturing a decode graph. Launch geometry is frozen
    // into the capture, so step-dependent narrowing must stay off in that mode.
    bool graph_capturing = false;
    // Host copies already built for this step. When set, decode does not drain
    // the device to read them back.
    const int32_t* kpool_state_indices_host = nullptr;
    size_t kpool_state_indices_host_count = 0;
    const int32_t* kpool_seq_lens_host = nullptr;
    size_t kpool_seq_lens_host_count = 0;
    const int32_t* block_table_host = nullptr;
    size_t block_table_host_count = 0;
    const Tensor* hierarchical_candidate_blocks = nullptr;
    const Tensor* cu_seq_len_blocks = nullptr;
    const KpoolWritePlan* kpool_write_plan = nullptr;
    // Host copy of the write plan; the device copy is only used for its shapes.
    const int32_t* kpool_write_req_host = nullptr;
    size_t kpool_write_req_host_count = 0;
    const int32_t* kpool_write_start_host = nullptr;
    size_t kpool_write_start_host_count = 0;
    const int32_t* kpool_write_loc_host = nullptr;
    size_t kpool_write_loc_host_count = 0;
    // DCP only (dcp_size > 1): companion outputs for the cross-rank indexer top-K merge (see
    // DcpCommunicator::MergeDcpTopK). Non-null only when the caller enabled DCP for this layer.
    // out_raw_topk_indices: [tokens, index_topk] int32. The LOGICAL (pre-page-table) position of
    //   each selected local top-K entry -- the same value `output` holds before page_table folds
    //   it into a physical cache slot. Emitted by TopKLayer::ForwardDispatch's DUAL_OUTPUT mode
    //   whenever a non-null Tensor is passed here.
    // out_local_topk_scores: [tokens, index_topk] float32. The indexer score at each of those
    //   positions, gathered from this call's own local score matrix.
    Tensor* out_raw_topk_indices = nullptr;
    Tensor* out_local_topk_scores = nullptr;
#ifdef ENABLE_KUNLUN
    const Dsv4IndexerBatchMeta* indexer_meta = nullptr;
#endif
  };
  virtual Status Forward(const PagedSparseMlaIndexerParams& params, Tensor* output,
                         const LayerExecContext& exec_ctx = {});

  // Get workspace size needed for this layer
  virtual size_t GetWorkspaceSize() override;

#ifndef ENABLE_KUNLUN
  // Workspace layout.
  struct PagedWorkspace {
    // Region sizes (static; set by GetWorkspaceSize)
    size_t head_bytes = 0;  // topkv2_metadata
    size_t hier_bytes = 0;
    // Per call: views into the caller-provided quant workspace, plus the
    // dynamic logits column count.
    uint8_t* q_fp8_ptr;
    float* q_scale_ptr;
    int64_t dynamic_aligned_max_seq_len;  // RoundUp(max compressed seq len, 256)
    // Persistent: [topkv2_metadata | hierarchical scratch | logits], logits
    // pinned at the end.
    uint8_t* topkv2_metadata_ptr;
    uint8_t* hierarchical_flags_ptr;  // hierarchical consumer only
    float* logits_ptr;                // pinned at the workspace end
  };
#endif

 private:
  template <typename SCALAR_T>
  Status ForwardT(const PagedSparseMlaIndexerParams& p, Tensor* output);

 protected:
  // Model parameters
  int n_heads_;                    // number of index heads
  int head_dim_;                   // index head dimension
  int rope_head_dim_;              // rope head dimension
  int index_topk_;                 // top-k value
  int block_size_;                 // kv block size: number of tokens in one block
  int page_bits_;                  // log2(block_size)
  float n_heads_inv_sqrt_;         // n_heads ** -0.5
  float softmax_scale_;            // head_dim ** -0.5
  int max_batch_size_;             // max batch size
  int max_seq_len_;                // max sequence length
  int layer_index_;                // layer index
  int layer_num_;                  // number of layers on this node
  int max_decode_tokens_per_req_;  // number of tokens per request requiring decode computation
  bool scale_ue8m0_;               // use ue8m0 format for fp8 scales
  bool is_neox_;                   // true: NeoX style rotary, false: GPT-J interleaved style
  size_t compress_ratio_;          // for indexer using compressor
  bool use_kpool_;                 // kpool path, inferred from (index_topk == 2048 && compress_ratio == 4)
#ifdef ENABLE_KUNLUN
  Tensor visible_identity_pages_;  // Immutable token-position mapping, owned by this layer.
#endif
  int64_t block_stride_;  // stride of KV block in cache elements
  // DCP (decode-context-parallelism): 1 when disabled. When > 1, TopKLayer::ForwardDispatch is
  // always called with a non-null out_raw_topk_indices, which triggers its DUAL_OUTPUT mode and
  // produces the per-row logical positions the cross-rank indexer merge needs.
  int dcp_size_ = 1;
  int hierarchical_mode_;              // two-level top-k: 0 = off, 1 = source, 2 = consumer
  uint32_t hierarchical_topk_blocks_;  // level-one top-k over blocks, source only
  uint32_t hierarchical_block_size_;   // compressed positions per block

#ifndef ENABLE_KUNLUN
  PagedWorkspace ws_;
#endif

  std::unique_ptr<BaseLayer> topk_layer_;  // shared topk dispatch logic

#ifdef ENABLE_CUDA
  // RoPE embedding
  std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda> rotary_embedding_cuda_;
#endif
};

}  // namespace ksana_llm
