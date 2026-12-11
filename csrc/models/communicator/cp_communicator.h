/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "configure/context.h"
#include "utils/tensor.h"

#ifdef ENABLE_CUDA
#  include "layers/gather_first_dim_layer.h"
#  include "layers/nccl_all_gather_layer.h"
#elif defined(ENABLE_KUNLUN)
#  include "layers/bkcl_all_gather_layer.h"
#  include "layers/copy_layer.h"
#  include "layers/gather_first_dim_layer.h"
#endif

namespace ksana_llm {

// Collectives inside a context-parallel group: the cp_size ranks that share one sequence.
//
// The KV and hidden gathers are the same collective over differently shaped tensors, so both are
// thin wrappers around one implementation. The gather buffer is supplied by the caller and reused
// across steps, which keeps the forwarding path free of allocation.
class CpCommunicator {
 public:
  CpCommunicator(const RuntimeConfig& runtime_config, std::shared_ptr<Context> context);
  ~CpCommunicator();

  // Pre-allocates the scratch buffers AllGatherKv/AllGatherHidden use (the post-collective gather
  // buffer and the pre-collective padding buffer -- see AllGatherImpl). Must be called once, after
  // construction, before the first AllGatherKv call. max_tokens_per_rank bounds a single rank's
  // local zigzag token count for one step; max_feature_dim must cover the widest of the tensors
  // AllGatherKv is called with (e.g. MLA's kv_lora_rank and qk_rope_head_dim, gathered through the
  // same scratch on separate calls).
  void Reserve(int cp_size, size_t max_tokens_per_rank, size_t max_feature_dim);

  // Gathers every CP rank's rank-local KV latent into the full-sequence KV along dim 0, then
  // reorders rows from the all-gather's rank-major layout back to sequence-major absolute order
  // using token_reverse_index (CpCoordinator::PartitionZigzag's cp_reverse_index, uploaded once per
  // step and shared by every layer's CpCommunicator rather than uploaded here).
  //
  // max_rank_tokens is CpCoordinator::PartitionZigzag's per_rank_actual_token value for this step
  // (FlashAttentionMeta::cp_max_rank_tokens) -- the padded-to-largest per-rank row count. A batch
  // mixing requests of different lengths makes local_kv.shape[0] itself diverge across ranks (zigzag
  // splits per-request), but ncclAllGather requires every rank to contribute the same element count;
  // this call pads local_kv up to max_rank_tokens before the collective so the all-gather never
  // deadlocks on mismatched counts.
  Status AllGatherKv(const Tensor& local_kv, Tensor& full_kv, const Tensor& token_reverse_index,
                     size_t max_rank_tokens);
  // Gathers the rank-local PREFILL rows of `local` into the full-sequence order (the same reorder as
  // AllGatherKv) and copies this rank's own DECODE rows -- rows [local_prefill, local.shape[0]) of
  // `local`, which every CP rank carries identically -- verbatim onto the tail of `full`, so the
  // result is laid out exactly like a non-CP tensor whose prefill rows are followed by the decode
  // rows. `full` must therefore have token_reverse_index.shape[0] + decode rows.
  Status AllGatherKvWithLocalTail(const Tensor& local, Tensor& full, const Tensor& token_reverse_index,
                                  size_t max_rank_tokens, size_t local_prefill);
#ifdef ENABLE_KUNLUN
  // Already-reduced CP attention output -> contiguous token shard. Reorder
  // only this shard's prefill rows; copy only its owned replicated decode tail.
  // No full-order hidden materialization and no additional head reduction.
  Status AllGatherKvToTokenShard(const Tensor& local, Tensor& shard, const Tensor& token_reverse_index,
                                 size_t max_rank_tokens, size_t local_prefill, size_t shard_offset, size_t valid_rows);
#endif

  // Gather the rank-local hidden states of every CP rank into the full-sequence hidden, along dim 0.
  // max_rank_tokens: see AllGatherKv.
  Status AllGatherHidden(const Tensor& local_hidden, Tensor& full_hidden, size_t max_rank_tokens);

  // Inverse of the row-selection AllGatherKv/AllGatherHidden restore: pulls this cp_rank's local rows
  // back out of a full-sequence tensor, in local (zigzag) order. Used to make a CP-unaware
  // ModelCommunicator collective (which needs every rank in its tp group to see the same rows) safe
  // to run on the restored full sequence -- see ForwardingContext::GetCpTrunkCommunicator.
  // local_abs_positions is CpCoordinator::PartitionZigzag's local_abs_positions output, uploaded once
  // per step as an int32 device tensor (FlashAttentionMeta::local_abs_positions_dev). Purely a local
  // gather (no collective), so it needs no padding and no max_rank_tokens.
  Status ScatterToLocal(Tensor& full, Tensor& local_out, const Tensor& local_abs_positions);

 private:
  // Pads local up to max_rank_tokens rows (via padded_local_buffer_) when its row count is smaller,
  // then all-gathers. Every rank must call this with the same max_rank_tokens for a given step, or
  // ncclAllGather's equal-element-count requirement is violated and the collective hangs.
  Status AllGatherImpl(const Tensor& local, Tensor& output, size_t max_rank_tokens);

  std::shared_ptr<Context> context_ = nullptr;

#ifdef ENABLE_CUDA
  DataType inter_data_type_ = DataType::TYPE_INVALID;
  std::shared_ptr<NcclAllGatherLayer> nccl_all_gather_layer_ = nullptr;
  std::shared_ptr<GatherFirstDimLayer> gather_first_dim_layer_ = nullptr;
  Tensor raw_gather_buffer_;
  // Reserve's max_tokens_per_rank, kept so AllGatherImpl can assert a step's max_rank_tokens never
  // exceeds the physical capacity padded_local_buffer_/raw_gather_buffer_ were actually allocated
  // with -- AllGatherImpl rewrites padded_local_buffer_'s shape to {max_rank_tokens, ...} without
  // itself checking this, so an undersized Reserve would otherwise corrupt memory silently instead
  // of failing loudly.
  size_t reserved_max_tokens_per_rank_ = 0;
  // Byte capacity Reserve() allocated for each scratch buffer. Their Tensor shapes are restamped every
  // step (padded_local_buffer_ is rewritten to {max_rank_tokens, width}), so the live shape describes
  // the last call rather than the reservation and cannot answer a capacity question.
  size_t reserved_padded_local_bytes_ = 0;
  size_t reserved_gather_bytes_ = 0;
  // Scratch for AllGatherImpl's pre-collective padding: local's rows get copied here (sized up to
  // max_tokens_per_rank, same bound Reserve sized raw_gather_buffer_'s per-rank block with) whenever
  // local.shape[0] < max_rank_tokens, since local itself may not have that many spare rows to read.
  Tensor padded_local_buffer_;
  bool reserved_ = false;
  Event comm_finish_event_;
#elif defined(ENABLE_KUNLUN)
  // Mirrors the CUDA members above exactly; see their comments for the rationale (identical on
  // Kunlun -- only the collective layer type differs). GatherFirstDimLayer is shared across
  // backends (kunlun/gather_first_dim_layer.cpp already implements it via XpuIndexSelect).
  DataType inter_data_type_ = DataType::TYPE_INVALID;
  std::shared_ptr<BkclAllGatherLayer> bkcl_all_gather_layer_ = nullptr;
  std::shared_ptr<GatherFirstDimLayer> gather_first_dim_layer_ = nullptr;
  // Pre-collective padding copy (AllGatherImpl): a copy kernel on Kunlun, see CopyLayer.
  std::shared_ptr<CopyLayer> copy_layer_ = nullptr;
  Tensor raw_gather_buffer_;
  size_t reserved_max_tokens_per_rank_ = 0;
  // Same byte-capacity bookkeeping as the CUDA members above: Reserve() stamps both backends' scratch
  // sizes, and AllGatherImpl restamps the Tensor shapes on every step.
  size_t reserved_padded_local_bytes_ = 0;
  size_t reserved_gather_bytes_ = 0;
  Tensor padded_local_buffer_;
  bool reserved_ = false;
  Event input_ready_event_;
  Event comm_finish_event_;
#endif
};

}  // namespace ksana_llm
