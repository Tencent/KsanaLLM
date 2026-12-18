/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/attention_layer.h"
#include "layers/dsv4_attention_types.h"
#include "layers/dsv4_attention_workspace.h"

namespace ksana_llm {

#ifdef ENABLE_KUNLUN
struct Dsv4KunlunPcpScratch;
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
#ifndef ENABLE_KUNLUN
  // PCP (cp_size > 1) refinement of ForwardWriteOnly: it inserts the CP group's full gathered KV
  // (the O(n) part every rank must replicate) while only this rank's own rows pay for Q
  // normalization/expansion (the part the full-sequence split pointlessly duplicated).
  //
  // ForwardKVInsertOnly: inserts inputs.kv's KV into the persistent SWA pool over inputs.q's row
  // count, launching the fused kernel's KV warp only (num_heads_q == 0). inputs.q/inputs.raw_out_loc
  // are unused; no Q is read or written, so callers do not need a full-sequence Q or Q scratch.
  Status ForwardKVInsertOnly(const Dsv4AttentionInputs& inputs);
  // ForwardQNormRopeOnly: writes this rank's Q-normed + RoPE'd, head-expanded/quantized Q into
  // expanded_q_out (same layout ForwardWriteOnly produces) and inserts no KV: inputs.q and
  // inputs.rotary_embedding_pos are read, inputs.kv/inputs.raw_out_loc/the SWA cache are unused.
  // Feed the result to ForwardAttendOnly.
  Status ForwardQNormRopeOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out);
#endif
#ifdef ENABLE_KUNLUN
  // Writes the gathered KV to the replicated SWA pool and attends with compact, rank-local Q.
  Status ForwardPcpLocal(const Dsv4AttentionInputs& inputs, Tensor* output, size_t row_offset = 0,
                         bool write_kv = true);
#endif

  size_t GetExpandedQueryHeadCount() const {
#if defined(HAS_SM120) || defined(HAS_SM120A)
    if (is_sm120_sparse_mla_) return num_heads_;
#endif
    return kv_cache_dtype_ == TYPE_FP8_E4M3 ? num_heads_ : 64;
  }

#ifndef ENABLE_KUNLUN
  virtual size_t GetWorkspaceSize() override;
#endif

 private:
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const Dsv4AttentionInputs& inputs, Tensor* output);
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardWriteOnlyT(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out);
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardAttendOnlyT(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in, Tensor* output);
#ifndef ENABLE_KUNLUN
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardKVInsertOnlyT(const Dsv4AttentionInputs& inputs);
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardQNormRopeOnlyT(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out);
#endif

  size_t max_token_num_ = 0;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  bool is_sm120_sparse_mla_ = false;
  Dsv4AttentionCapacity sm120_capacity_;
  size_t sm120_kernel_workspace_bytes_ = 0;
  size_t sm120_q_workspace_bytes_ = 0;
  Status PrepareSm120Indices(const Dsv4AttentionInputs& inputs, size_t tokens, int*& indices, int*& swa_lengths,
                             int*& extra_lengths);
#endif
  uint32_t page_bits_;              // log2(block_token_num)
  int compressed_block_token_num_;  // block_token_num / compress_ratio
  bool has_compressed_cache_ = false;
#ifdef ENABLE_KUNLUN
  // Scratch for callers that supply an expanded Q to ForwardAttendOnly.
  size_t kunlun_pcp_max_rows_ = 0;
  std::shared_ptr<Dsv4KunlunPcpScratch> kunlun_pcp_scratch_;
#endif
};

}  // namespace ksana_llm
