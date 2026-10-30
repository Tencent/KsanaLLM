/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/attention_layer.h"
#include "layers/dsv4_attention_types.h"

namespace ksana_llm {

#ifdef ENABLE_KUNLUN
struct Dsv4SwaKunlunState;
#endif

// Flash attention layer for DeepSeek-V4.
// Handles prefill (context) phase with SWA (Sliding Window Attention) +
// optional extra (C4/C128 compressed paths) K cache.
class FlashDsv4AttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const Dsv4AttentionInputs& inputs, Tensor* output);

  // PCP (prefill context parallelism) only: splits Forward's fused "write new KV + attend" call
  // into two phases sharing the Q-norm+RoPE step's output, so the (cheap, O(n)) write can run over
  // the CP group's whole gathered new-token set while the (expensive, O(n^2)-ish) attend runs only
  // over this rank's own local zigzag rows -- see Dsv4Mqa::Forward's cp_size_ > 1 branch for why
  // that split is necessary (PCP does not shard KV storage, so every rank's own physical SWA/extra
  // pool must end up with every new token's KV, but only this rank's local Q rows need attending).
  //
  // ForwardWriteOnly: inputs.q/inputs.kv/inputs.raw_out_loc must be the CP group's FULL gathered
  // new-token set (every rank's zigzag share, restored to absolute order). Writes their KV into the
  // persistent pool (same as Forward) and writes the Q-normed+RoPE'd, head-expanded Q into
  // expanded_q_out (caller-owned; must NOT be workspace_buffer_, since ForwardAttendOnly reuses that
  // for its own scratch and would otherwise clobber it). Does not run attention; *output is unused.
  Status ForwardWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out);
  // ForwardAttendOnly: expanded_q_in is this rank's own local rows, already selected out of
  // ForwardWriteOnly's full-sequence expanded_q_out (CpCommunicator::ScatterToLocal). inputs.swa_
  // indices/tile_scheduler_metadata/num_splits/attn_sink/extra_* must be local-row-scoped the same
  // way; inputs.q/inputs.kv/inputs.raw_out_loc are unused (no write happens here). Writes this
  // rank's local-row attention output into *output.
  Status ForwardAttendOnly(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in, Tensor* output);

  virtual size_t GetWorkspaceSize() override;

 private:
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const Dsv4AttentionInputs& inputs, Tensor* output);
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardWriteOnlyT(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out);
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardAttendOnlyT(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in, Tensor* output);

  size_t max_token_num_ = 0;
  uint32_t page_bits_;              // log2(block_token_num)
  int compressed_block_token_num_;  // block_token_num / compress_ratio

  // DCP (Decode Context Parallelism) scratch buffers, flash/prefill path. Allocated in Init only
  // when dcp_size_ > 1, sized by max_batch_ (NOT max_token_num_/max_step_token_num -- see
  // ForwardT's chunking loop): a flash call's token_num can exceed max_batch_ (many tokens per
  // request), so DCP attention runs in max_batch_-sized chunks, each chunk reusing these same
  // small buffers, to avoid scaling DCP scratch memory with the much larger max_step_token_num.
  // Field-for-field mirror of PagedDsv4AttentionLayer's DCP members (see its doc comments for the
  // rationale behind each) -- every row here is one independent query position with its own
  // merged top-K candidate set, exactly PagedDsv4AttentionLayer's per-decode-row model, which is
  // why flash's chunking loop reuses decode's batch_size=chunk_size, q_seq_len=1 semantics instead
  // of flash's own batch_size=1, q_seq_len=token_num convention.
  Tensor dcp_local_q_normed_;
  Tensor dcp_gathered_q_nope_;
  Tensor dcp_expanded_output_;
  Tensor dcp_local_indices_;
  Tensor dcp_topk_length_;
  Tensor dcp_sparse_workspace_;
  size_t dcp_sparse_q_scratch_bytes_ = 0;
  int dcp_size_ = 1;
  Tensor dcp_tile_scheduler_metadata_;
  Tensor dcp_num_splits_;
  Tensor dcp_expanded_attn_sink_;
  // dcp_squeezed_lse_: scratch for Step 5's post-squeeze LSE (only used when expanded_heads <
  // kMinNumHeads). Must NOT reuse workspace_buffer_ -- that buffer also backs expanded_q_ptr/
  // expanded_out_ptr (the Q-Norm+RoPE expand step above the DCP branch), which the chunking loop's
  // Step 0 keeps re-reading on every iteration; writing the squeezed LSE into workspace_buffer_'s
  // start (as PagedDsv4AttentionLayer does, safe there since it never loops) silently corrupted
  // expanded_q_ptr for every chunk after the first one that took this branch.
  Tensor dcp_squeezed_lse_;
  // Per-chunk row cap for the DCP loop above; read from Init's parameters[25] (max_batch_size),
  // the same index PagedDsv4AttentionLayer reads it from -- flash_attention_param and
  // paged_attention_param share that prefix (see Dsv4Mqa::Forward).
  size_t dcp_max_batch_ = 0;

#ifdef ENABLE_KUNLUN

 protected:
  // Kunlun sliding-window state (shared step buffers and per-layer host geometry). Defined in
  // kernels/kunlun/dsv4_swa_kunlun.h and held by pointer to keep backend details out of this header.
  std::shared_ptr<Dsv4SwaKunlunState> swa_state_;
#endif
};

}  // namespace ksana_llm
