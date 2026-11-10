/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "layers/attention_layer.h"
#include "layers/gather_first_dim_layer.h"

namespace ksana_llm {

#ifdef ENABLE_KUNLUN
struct KunlunSparseMlaDecodeMeta;
#endif
class DcpCommunicator;

struct PagedSparseMlaAttentionInputs {
  const Tensor* rotary_embedding_pos;
  const Tensor* rotary_embedding_mask;
  const Tensor* q_pe;
  const Tensor* k_pe;
  const Tensor* q_nope;
  const Tensor* q;
  const Tensor* compressed_kv;
  const Tensor* kv_list;
  const Tensor* kv_seq_len;
  const Tensor* cache_offset;
  const Tensor* layer_kv_cache;
  const Tensor* block_table;
  const Tensor* tile_scheduler_metadata;
  const Tensor* num_splits;
  // Under DCP (dcp_size > 1), GLOBAL LOGICAL top-K token positions from the cross-rank indexer
  // merge (DcpCommunicator::MergeDcpTopK); ForwardT filters and localizes them to this rank's own
  // physical cache slots. Otherwise (dcp_size <= 1), already-physical per-rank-local slots, used
  // directly as before.
  const Tensor* indices;
  // Optional host mirrors. When both cover this batch, decode does not copy them back.
  const int32_t* kv_len_host = nullptr;
  size_t kv_len_host_count = 0;
  const int32_t* block_table_host = nullptr;
  size_t block_table_host_count = 0;
#ifdef ENABLE_KUNLUN
  const KunlunSparseMlaDecodeMeta* kunlun_decode_meta = nullptr;
  size_t q_seq_len = 1;
#endif

  // DCP (decode-context-parallelism): 1/0 when disabled. Mirrors PagedMlaAttentionInputs exactly --
  // see PagedSparseMlaAttentionLayer::ForwardT for how these restrict the KV-cache write to just the
  // rows this rank owns this step, while the read always runs over the full batch (kv_seq_len
  // already holds this rank's local dense KV length for every row).
  int dcp_size = 1;
  int dcp_rank = 0;
  const Tensor* dcp_write_row_indices = nullptr;
  const Tensor* dcp_write_cache_offset = nullptr;
  const Tensor* dcp_write_input_length = nullptr;
  // Non-null only when dcp_size > 1. ForwardT gathers this rank's Query across the DCP group, runs
  // one sparse attention pass over the whole group's head set against this rank's own KV shard
  // using this rank's localized subset of `indices`, then calls
  // dcp_communicator->CombineDcpAttention to reduce-scatter back to this rank's own heads.
  DcpCommunicator* dcp_communicator = nullptr;
  // Only read when dcp_size > 1: the tile scheduler metadata for a decode step whose head count is
  // the DCP-expanded one (head_num_per_tp * dcp_size). See MLASharedAttentionMeta::
  // dcp_tile_scheduler_metadata, which already generates this for the DSA (sparse) case too.
  const Tensor* dcp_tile_scheduler_metadata = nullptr;
};

class PagedSparseMlaAttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const PagedSparseMlaAttentionInputs& inputs, Tensor* output);

 private:
#ifdef ENABLE_KUNLUN
  Status RunPagedChain(const PagedSparseMlaAttentionInputs& inputs, Tensor* output, int batch, int tokens_per_seq,
                       int q_tokens);
#endif
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const PagedSparseMlaAttentionInputs& inputs, Tensor* output);

  // DCP (decode-context-parallelism) scratch. Allocated only when dcp_size_ > 1 (see Init).
  //
  // dcp_gather_layer_/dcp_compacted_* compact this rank's owned rows (inputs.dcp_write_row_indices)
  // out of compressed_kv/k_pe before the KV-cache write, so the write only touches those rows while
  // the sparse read still runs over the full batch. Mirrors PagedMlaAttentionLayer exactly.
  std::shared_ptr<GatherFirstDimLayer> dcp_gather_layer_ = nullptr;
  Tensor dcp_compacted_compressed_kv_;
  Tensor dcp_compacted_k_pe_;
  // This rank's Query AllGathered across the DCP group ([max_batch_size, expanded_heads, dim]).
  Tensor dcp_gathered_q_nope_;
  Tensor dcp_gathered_q_pe_;
  // This rank's partial attention output for the DCP-expanded head set, before the cross-rank
  // combine (CombineDcpAttention consumes this as expanded_partial_output).
  Tensor dcp_expanded_output_;
  // Localized (this rank's own physical cache slots) subset of the merged global top-K, compacted
  // to the front of each row, and its per-row valid count -- see InvokeFilterDcpTopKToLocalSlots.
  // Fed to InvokeFlashSparseMlaWithKVCache as indices_ptr/topk_length_ptr.
  Tensor dcp_local_indices_;
  Tensor dcp_topk_length_;
  // One combined byte buffer covering BOTH the q-side scratch (fp8 quant or kMinNumHeads head
  // padding, mirroring the non-DCP path's use of workspace_buffer_ for the same purpose) AND,
  // immediately after, FlashSparseMla's own internal workspace (lse + lse_accum + o_accum) for the
  // expanded-head pass -- see ForwardT, which slices it exactly like the non-DCP path slices
  // workspace_buffer_. Must be its own buffer: sized for expanded_heads, which the shared
  // workspace_buffer_ (sized for the plain num_heads_) does not fit.
  Tensor dcp_sparse_workspace_;
  // Byte offset within dcp_sparse_workspace_ where FlashSparseMla's own internal workspace (the
  // part passed to InvokeFlashSparseMlaWithKVCache as workspace_ptr) starts; the q-side scratch
  // occupies [0, dcp_sparse_q_scratch_bytes_).
  size_t dcp_sparse_q_scratch_bytes_ = 0;
  // runtime_config.parallel_basic_config.dcp_size, captured at Init. 1 when disabled.
  int dcp_size_ = 1;
};

}  // namespace ksana_llm
