/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/attention_layer.h"
#include "layers/dsv4_attention_types.h"
#include "utils/tensor.h"

namespace ksana_llm {

#ifdef ENABLE_KUNLUN
struct Dsv4SwaKunlunState;
#endif

// Paged attention layer for DeepSeek-V4.
// Handles decode phase with SWA (Sliding Window Attention) +
// optional extra (C4/C128 compressed paths) K cache.
class PagedDsv4AttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const Dsv4AttentionInputs& inputs, Tensor* output);

  // DCP (decode context parallelism) + DSpark only: splits Forward's combined "write this split's
  // KV, then immediately attend" into two phases so the caller (Dsv4Mqa::RunDsv4AttentionDSparkGroup)
  // can run every split in a DSpark group's write FIRST, then every split's attend -- DSpark's
  // noncausal contract requires every split position of a request to see the SAME, complete SWA/
  // compressed-KV window, but attending split k right after writing it (as the combined Forward
  // above does) means split k's attend ran before splits k+1..N-1 had written their own KV, an
  // incomplete window for every split but the last (see memory
  // project_cp_pcp_verification_checklist.md §56.0). Causal MTP (kNextN/kMain) splits are
  // unaffected by this and keep using the combined Forward above -- only DSpark groups route
  // through this pair. Mirrors FlashDsv4AttentionLayer::ForwardWriteOnly/ForwardAttendOnly's
  // existing PCP-motivated split.
  //
  // ForwardWriteOnly: inputs.q/inputs.kv/inputs.raw_out_loc/inputs.layer_swa_kv_cache/inputs.
  // rotary_embedding_pos must describe this ONE split's own single token. Writes its KV into the
  // (non-contiguous-SWA-buffer, under DCP always) pool and writes the Q-normed+RoPE'd, head-
  // expanded Q into expanded_q_out (caller-owned; must NOT be workspace_buffer_, since
  // ForwardAttendOnly reuses that for its own scratch). Does not attend; *output is unused.
  Status ForwardWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out);
  // ForwardAttendOnly: expanded_q_in is this split's own expanded Q, already written by a prior
  // ForwardWriteOnly call. Must only be called after every split in the group has completed its
  // own ForwardWriteOnly, so the window read here is the group's complete, final one. inputs must
  // carry this split's own swa_indices/attn_sink/extra_*/dcp_* fields (inputs.q/inputs.kv/inputs.
  // raw_out_loc/inputs.tile_scheduler_metadata/inputs.num_splits are unused -- DCP decode always
  // regenerates its own dedicated schedule, see dcp_tile_scheduler_metadata_'s doc comment).
  // inputs.dcp_communicator must be non-null; this call only implements the DCP attend path.
  // Writes this split's attention output into *output.
  Status ForwardAttendOnly(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in, Tensor* output);

 private:
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const Dsv4AttentionInputs& inputs, Tensor* output);
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardWriteOnlyT(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out);
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardAttendOnlyT(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in, Tensor* output);

  uint32_t page_bits_;              // log2(block_token_num)
  int compressed_block_token_num_;  // block_token_num / compress_ratio

  // DCP (Decode Context Parallelism) scratch buffers. Allocated in Init only when dcp_size_ > 1.
  // V4 uses MQA (pure nope Q, no pe/RoPE), so no dcp_gathered_q_pe_ or dcp_compacted_k_pe_.
  // dcp_local_q_normed_: this rank's OWN post-norm/post-RoPE Q, densely packed at the local head
  // width; shape {batch, num_heads_, head_size}. The fused Q-norm+RoPE kernel writes its result at
  // kMinNumHeads width (fp8_ds_mla expands to 64 heads), so its output row pitch is wider than
  // num_heads_ whenever TP shards the heads below 64. GatherQueryForDcp requires a row-contiguous
  // [tokens, heads_per_rank * dim] source, so the gather source has to be compacted here first;
  // reading the layer's `inputs.q` instead would gather the RAW wq_b output (no RMSNorm, no RoPE)
  // and silently diverge from dcp_size == 1 on the second decode step.
  Tensor dcp_local_q_normed_;
  // dcp_gathered_q_nope_: AllGather result — all DCP ranks' Q nope; shape {batch, expanded_heads, head_size}.
  Tensor dcp_gathered_q_nope_;
  // dcp_expanded_output_: pre-ReduceScatter attention output; shape {batch, expanded_heads, head_size}.
  Tensor dcp_expanded_output_;
  // dcp_local_indices_: InvokeFilterDcpTopKToLocalSlots output — this rank's physical cache slots.
  Tensor dcp_local_indices_;
  // dcp_topk_length_: number of valid extra indices per token after filtering; shape {batch}.
  Tensor dcp_topk_length_;
  // dcp_sparse_workspace_: combined buffer: [0, dcp_sparse_q_scratch_bytes_) is q-side scratch;
  //   the remainder is FlashSparseMla's internal workspace (lse + lse_accum + o_accum).
  Tensor dcp_sparse_workspace_;
  size_t dcp_sparse_q_scratch_bytes_ = 0;
  // 1 when DCP is disabled; set from runtime_config at Init.
  int dcp_size_ = 1;
  // dcp_tile_scheduler_metadata_: DCP-dedicated tile scheduler metadata; shape {num_sm_parts, sched_meta_elems}.
  // Always regenerated (sched_meta_initialized=false passed every call) -- unlike the non-DCP
  // tile_scheduler_metadata tensor (whose shape[2] flag is reset to 0 by the attention-meta builder
  // every decode step, see deepseek_v4_mqa_builder.cpp's c4/c128 tile_scheduler_metadata.shape[2] = 0
  // and mla_attention_meta_builder.cpp's identical pattern), this layer has no per-step builder hook
  // to reset a persisted "initialized" flag. The schedule depends on topk_length, which changes every
  // decode step as the request's KV grows -- caching it across steps (as a previous revision of this
  // layer did via a persistent dcp_sched_initialized_ member, set true after the first call and never
  // reset) silently reused step-1's schedule table for every later step, corrupting which KV blocks
  // the kernel iterates after the first generated token. Always recomputing is the same cost the
  // non-DCP path already pays every step.
  Tensor dcp_tile_scheduler_metadata_;
  // dcp_num_splits_: DCP-dedicated split count tensor; shape {max_batch_size + 1}.
  Tensor dcp_num_splits_;
  // dcp_expanded_attn_sink_: the attention-sink weight widened to the DCP group's head set
  // (num_heads_ * dcp_size entries). The sparse kernel indexes attn_sink by its num_heads_q
  // argument, which under DCP is the EXPANDED head count, so passing the plain per-rank sink
  // weight would read past its end (that OOB read is why DCP decode diverged from the first
  // token). GatherQueryForDcp already lays the expanded heads out rank-major, so this is filled
  // by AllGathering every rank's own sink slice along that same axis.
  Tensor dcp_expanded_attn_sink_;

#ifdef ENABLE_KUNLUN

 protected:
  // Kunlun sliding-window state (shared step buffers and per-layer host geometry). Defined in
  // kernels/kunlun/dsv4_swa_kunlun.h and held by pointer to keep backend details out of this header.
  std::shared_ptr<Dsv4SwaKunlunState> swa_state_;
#endif
};

}  // namespace ksana_llm
