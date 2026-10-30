/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_mqa_builder.h"

#include <fmt/core.h>

#include <algorithm>
#include <atomic>
#include <vector>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "models/deepseek_v4/attention_meta/prepare_dsv4_mqa_meta_dispatch.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

namespace {

// ── Helper: physical-position calculators ────────────────────────────────────

// SWA is NOT round-robin sharded across DCP ranks the way the C4/C128 compressed-KV chunks are:
// every rank independently stores and attends to its OWN complete sliding-window history (no
// cross-rank AllGather/merge exists for SWA, so each rank must be fully self-sufficient). A SWA
// block-id therefore always spans exactly block_token_num tokens, regardless of dcp_size -- unlike
// the primary FA/C4/C128 pool where cache_manager_interface.h's GetRequestStepBlockNumber doc
// comment explains consecutive dcp_size ranks sharing one block-id space. The cache manager
// (DirectCacheManager::AllocateRequestBlocks / PrefixCacheManager's equivalent) compensates for
// this by allocating dcp_size independent physical SWA blocks per dcp-scaled FA block position
// (encoding them as fa_block_id*dcp_size+sub_index), so swa_kv_cache_block_idx_offsets' values are
// already in this un-scaled, per-block_token_num unit -- no dcp_size factor belongs here. Using
// the scaled width here previously made two different tokens alias onto the same physical offset
// and overwrite each other once a request's history exceeded one span (see memory bug record).

// Map a logical token position to its physical slot in the SWA pool.
// Assumes swa_kv_cache_block_idx_offsets are contiguous (offsets[i] == offsets[0] + i).
// Returns -1 when token_pos falls outside the allocated SWA window (kernel skips -1).
inline int GetSwaPoolTokenPos(const std::vector<int>& swa_block_ids, const std::vector<size_t>& swa_block_idx_offsets,
                              int token_pos, int block_token_num) {
  if (token_pos < 0) return -1;
  if (swa_block_idx_offsets.empty()) return -1;
  const int global_block_idx = token_pos / block_token_num;
  const int local_swa_idx = global_block_idx - static_cast<int>(swa_block_idx_offsets[0]);
  if (local_swa_idx < 0 || local_swa_idx >= static_cast<int>(swa_block_ids.size())) return -1;
  return swa_block_ids[local_swa_idx] * block_token_num + (token_pos % block_token_num);
}

// Map a logical token position to its slot in the SWA cache buffer.
// The buffer is laid out per-request as one slot per entry of that request's
// swa_kv_cache_block_idx_offsets (in the same order as those offsets), starting at
// req_buffer_start. This deliberately does NOT compute slot = global_block_idx -
// swa_start_block_idx: swa_kv_cache_block_idx_offsets is NOT guaranteed to be contiguous
// (prefix-cache hits and window trimming can leave gaps), so the contiguous-index arithmetic
// used to map a block index that has no entry at all onto a slot that was never populated --
// reading uninitialized pool bytes and producing the repeated-phrase output degeneration seen
// under DCP with multiple concurrent requests. Callers must pass the offsets vector so the
// position can be resolved by lookup rather than arithmetic; returns -1 when this request has
// no allocated block covering token_pos.
inline int GetSwaBufferTokenPos(const std::vector<size_t>& swa_block_idx_offsets, int token_pos, int block_token_num,
                                int req_buffer_start, int swa_start_block_idx) {
  if (token_pos < 0 || swa_block_idx_offsets.empty()) return -1;
  const int global_block_idx = token_pos / block_token_num;
  const int buffer_local_block = global_block_idx - swa_start_block_idx;
  if (buffer_local_block < 0) return -1;
  // swa_block_idx_offsets can contain gaps (prefix-cache hits and window trimming do not always
  // bind every position inside the window). PrepareSwaCopyLists only populates buffer slots for
  // blocks that DO appear in the offsets, so a gapped block's linear slot holds stale bytes from
  // an unrelated request's pre/post copy. Skip such positions (-1 = "no candidate") instead of
  // attending over garbage: a missing block degrades context slightly, whereas garbage KV
  // degenerates generation into repeating a phrase from the prompt.
  const auto it = std::lower_bound(swa_block_idx_offsets.begin(), swa_block_idx_offsets.end(),
                                   static_cast<size_t>(global_block_idx));
  if (it == swa_block_idx_offsets.end() || static_cast<int>(*it) != global_block_idx) return -1;
  return (req_buffer_start + buffer_local_block) * block_token_num + (token_pos % block_token_num);
}

// ── Helper: one-time SWA / tail base-pointer init ────────────────────────────

// Fallback guard: SWA / tail base pointers are resolved eagerly at executor startup via
// MqaSharedAttentionMeta::ResolveSwaBasePointers, so any forward reaching here with an
// uninitialized table means the eager path was skipped. Fail loudly instead of letting
// KV-write paths that bypass PrepareMqa (e.g. DSpark InjectKV) dereference raw offsets.
template <typename ReqPtrContainer>
void InitSwaBasePointersIfNeeded(MqaSharedAttentionMeta& mqa_shared, const ReqPtrContainer& dp_reqs) {
  if (mqa_shared.layer_kv_cache_ptr_initialized) return;

  KLLM_THROW(
      fmt::format("MqaSharedAttentionMeta SWA/tail base pointers not resolved before first use "
                  "(dp_reqs={}). Expected MqaSharedAttentionMeta::ResolveSwaBasePointers to be "
                  "called at executor startup; unit tests must invoke it explicitly during setup.",
                  dp_reqs.size()));
}

// ── Helper: SWA cache buffer range ───────────────────────────────────────────

// Describes the FA-block range that the SWA cache buffer must cover for one request.
// SWA block-ids are un-scaled (see the comment above GetSwaPoolTokenPos): one block-id always
// spans exactly block_token_num tokens, independent of dcp_size.
//
// slots is the arithmetic size of [swa_start_blk, end_blk] (end_blk - swa_start_blk + 1), i.e. one
// reserved buffer slot per possible block position in that range, NOT a count of how many of
// those positions actually have an entry in swa_kv_cache_block_idx_offsets. A gapped position
// still gets a reserved-but-unwritten slot: GetSwaBufferTokenPos addresses slots by this same
// arithmetic (global_block_idx - swa_start_blk) and returns -1 for a gap rather than reading it,
// so the slot space and the lookup must agree on this un-shrunk sizing -- shrinking slots to the
// populated count here would desync the two and misalign every later-arithmetic offset.
struct SwaCacheBufferRange {
  int swa_start_blk;  // first FA block in the SWA window: max(kv_cached - kSwaSize, 0) / block_token_num
  int kv_cached_blk;  // first FA block containing new (extend) tokens: kv_cached / block_token_num
  int end_blk;        // last FA block in forwarding_tokens: (seq_len - 1) / block_token_num
  int slots;          // end_blk - swa_start_blk + 1 (see above)
};

inline SwaCacheBufferRange ComputeSwaCacheBufferRange(int kv_cached, int seq_len, int block_token_num) {
  constexpr int kSwaSize = static_cast<int>(MqaSharedAttentionMeta::kSwaSize);
  const int span = block_token_num;
  SwaCacheBufferRange r;
  r.swa_start_blk = std::max(kv_cached - kSwaSize, 0) / span;
  r.kv_cached_blk = kv_cached / span;
  r.end_blk = (seq_len - 1) / span;
  r.slots = r.end_blk - r.swa_start_blk + 1;
  return r;
}

// Reserves this meta group's exclusive slice of the shared swa_cache_buffer by reading and
// advancing MqaSharedAttentionMeta::swa_buffer_cursor, and records the slice's starting slot in
// mqa_meta.swa_buffer_region_start. One batch step invokes PrepareMqaFlash once and PrepareMqaPaged
// once per page_meta bucket (decode requests grouped by q_seq_len, or one bucket per MTP token
// under DCP) -- without this reservation each call independently started its own local
// req_buffer_start accumulation at slot 0, so two meta groups active in the same step (a flash
// group plus a paged bucket, or two paged buckets) silently wrote their SWA K/V into the same
// physical buffer bytes, corrupting one request's context with another's. Must run once per
// PrepareMqaFlash/PrepareMqaPaged call, before PrepareSwaCopyLists/PrepareOutLoc/
// PrepareBlockIndicesAndTopkLengths -- each of those recomputes the same per-request slot count
// via ComputeSwaCacheBufferRange and must all start from this identical reserved offset.
template <typename ReqPtrContainer>
void ReserveSwaBufferRegion(MqaAttentionMeta& mqa_meta, MqaSharedAttentionMeta& mqa_shared,
                            const ReqPtrContainer& dp_reqs, int block_token_num) {
  mqa_meta.swa_buffer_region_start = mqa_shared.swa_buffer_cursor;
  int total_slots = 0;
  for (const auto* req : dp_reqs) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const auto range = ComputeSwaCacheBufferRange(req->kv_cached_token_num, seq_len, block_token_num);
    total_slots += range.slots;
  }
  mqa_shared.swa_buffer_cursor += total_slots;
  if (mqa_shared.swa_buffer_cursor > mqa_shared.swa_buffer_num_blocks) {
    KLLM_LOG_ERROR << fmt::format(
        "swa_cache_buffer overflow: cursor={} > capacity={} (this group: start={} slots={}, "
        "n_reqs={})",
        mqa_shared.swa_buffer_cursor, mqa_shared.swa_buffer_num_blocks, mqa_meta.swa_buffer_region_start, total_slots,
        dp_reqs.size());
  }
}

// ── Helper: per-batch prepare subfunctions ───────────────────────────────────

template <typename ReqPtrContainer>
void PrepareOutLoc(MqaAttentionMeta& mqa_meta, MqaSharedAttentionMeta& mqa_shared, const ReqPtrContainer& dp_reqs,
                   const AttentionBuilderConfig& config, int dcp_mtp_token_index = -1) {
  // DCP+MTP/DSpark split meta (dcp_mtp_token_index >= 0): dp_reqs has exactly one request, shared
  // by N calls (k = 0..N-1) for this same decode step -- see MqaSharedAttentionMeta's
  // out_loc_split_cache_ doc comment for why calls k=1..N-1 must reuse call k=0's WIDE (N-row)
  // result instead of recomputing (and re-advancing the shared cursor by) it. mqa_meta's own
  // raw_out_loc_tensor is left as the WIDE view here -- PrepareBlockIndicesAndTopkLengths's kernel
  // call (invoked right after this, from the same PrepareMqaPaged) indexes into it with per-row
  // offsets spanning the full extend range and needs every row, not just this split's own; the
  // narrow-to-one-row step for the LATER attend-time consumer happens at the end of
  // PrepareBlockIndicesAndTopkLengths instead, alongside its own identical narrowing.
  if (dcp_mtp_token_index > 0 && mqa_shared.out_loc_split_cache_req_ == dp_reqs.front()) {
    mqa_meta.raw_out_loc_tensor = mqa_shared.out_loc_split_cache_;
    return;
  }

  const int block_token_num = mqa_shared.block_token_num;
  // Every rank independently writes every token's SWA K/V to its own pool/buffer (see the comment
  // above GetSwaPoolTokenPos): there is no DCP write-side filtering here, for either prefill or
  // decode. An earlier version skipped writing decode tokens not "owned" by this rank
  // (i % dcp_size != dcp_rank) to patch around a different bug (PrepareMqaPaged never setting
  // has_non_contiguous_swa, see memory); once that root cause was fixed, filtering here only
  // left genuine history unwritten on every rank but the one lucky enough to own a given
  // position -- each rank must see its own COMPLETE window, not a 1/dcp_size sample of it.
  int req_buffer_start = mqa_meta.has_non_contiguous_swa ? mqa_meta.swa_buffer_region_start : -1;
  for (const auto* req : dp_reqs) {
    const int extend_len = req->GetInputIdsLength();
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;
    const auto& swa_block_ids = req->swa_kv_cache_blocks;
    const auto& swa_block_idx_offsets = req->swa_kv_cache_block_idx_offsets;
    if (req_buffer_start >= 0) {
      const auto range = ComputeSwaCacheBufferRange(req->kv_cached_token_num, seq_len, block_token_num);
      for (int i = prefix_len; i < seq_len; ++i) {
        mqa_meta.raw_out_loc_host.push_back(
            GetSwaBufferTokenPos(swa_block_idx_offsets, i, block_token_num, req_buffer_start, range.swa_start_blk));
      }
      req_buffer_start += range.slots;
    } else {
      for (int i = prefix_len; i < seq_len; ++i) {
        mqa_meta.raw_out_loc_host.push_back(
            GetSwaPoolTokenPos(swa_block_ids, swa_block_idx_offsets, i, block_token_num));
      }
    }
  }

  mqa_meta.raw_out_loc_tensor =
      mqa_shared.raw_out_loc_tensor.GetView({mqa_meta.raw_out_loc_host.size()}, mqa_shared.raw_out_loc_tensor.shape[0]);
  mqa_shared.raw_out_loc_tensor.shape[0] += mqa_meta.raw_out_loc_tensor.GetElementNumber();
  MemcpyAsync(mqa_meta.raw_out_loc_tensor.GetPtr<void>(), mqa_meta.raw_out_loc_host.data(),
              mqa_meta.raw_out_loc_host.size() * sizeof(int), MEMCPY_HOST_TO_DEVICE,
              config.context->device->GetH2DStream());

  if (dcp_mtp_token_index >= 0) {
    // Cache the full N-row (wide) view for calls k=1..N-1 of this split group.
    mqa_shared.out_loc_split_cache_req_ = dp_reqs.front();
    mqa_shared.out_loc_split_cache_ = mqa_meta.raw_out_loc_tensor;
  }
}

template <typename ReqPtrContainer>
void PrepareBlockIndicesAndTopkLengths(MqaAttentionMeta& mqa_meta, MqaSharedAttentionMeta& mqa_shared,
                                       const ReqPtrContainer& dp_reqs, size_t total_dp_input_ids_len,
                                       const StandardAttentionMeta& standard_meta, const AttentionBuilderConfig& config,
                                       bool is_flash, int dcp_mtp_token_index = -1) {
  const size_t batch_size = dp_reqs.size();

  // DCP+MTP/DSpark split meta, calls k=1..N-1 of this split group (see
  // MqaSharedAttentionMeta::block_indices_split_cache_* 's doc comment): the kernel below already
  // ran once for k=0 and wrote all N rows (indexed by the request's own extend positions, not by
  // which split meta is calling) into the WIDE cached views; every later call just narrows down to
  // its own row k, skipping the kernel call AND the shared-tensor cursor advance entirely (the
  // cursor was already advanced once, by k=0, for all N rows).
  if (dcp_mtp_token_index > 0 && mqa_shared.block_indices_split_cache_req_ == dp_reqs.front()) {
    const size_t row = static_cast<size_t>(dcp_mtp_token_index);
    const size_t effective_swa_size = mqa_shared.block_indices_split_cache_swa_.shape[1];
    const size_t aligned_c128_max = mqa_shared.block_indices_split_cache_c128_.shape[1];
    mqa_meta.raw_out_loc_tensor = mqa_meta.raw_out_loc_tensor.GetView({1}, row);
    mqa_meta.swa_block_indices_tensor =
        mqa_shared.block_indices_split_cache_swa_.GetView({1, effective_swa_size}, row * effective_swa_size);
    mqa_meta.c128_block_indices_tensor =
        mqa_shared.block_indices_split_cache_c128_.GetView({1, aligned_c128_max}, row * aligned_c128_max);
    // c128_topk_lengths_tensor is per-request (batch_size==1 here), not per-split-row: k=0's single
    // row IS the request's one and only topk length, already correct and identical for every split
    // call of this same request -- nothing to re-slice or re-narrow.
    mqa_meta.c128_topk_lengths_tensor = mqa_shared.block_indices_split_cache_topk_lengths_;
    if (mqa_shared.block_indices_split_cache_c128_global_.GetElementNumber() > 0) {
      mqa_meta.c128_global_positions_tensor = mqa_shared.block_indices_split_cache_c128_global_.GetView(
          {1, aligned_c128_max}, row * aligned_c128_max);
    }
    return;
  }

  // tail_stride: number of prefix entries to pre-fill per request (sliding window - 1, same for causal/noncausal).
  constexpr int kTailStride = MqaSharedAttentionMeta::kSwaSize - 1;
  // Every rank writes/reads its own COMPLETE SWA history (see the comment above
  // GetSwaPoolTokenPos) -- no DCP write-side filtering, for either prefill or decode.

  mqa_shared.cu_extend_lens_host.assign(1, 0);
  mqa_shared.cu_prefix_lens_host.assign(1, 0);
  mqa_shared.swa_prefix_tail_block_indices_host.assign(batch_size * MqaSharedAttentionMeta::kSwaSize, -1);

  int max_extend_len = 0;
  int c128_max_seq_len_clamp1 = 1;
  int req_buffer_start = mqa_meta.has_non_contiguous_swa ? mqa_meta.swa_buffer_region_start : -1;
  size_t r = 0;
  for (const auto* req : dp_reqs) {
    const int extend_len = req->GetInputIdsLength();
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int c128_seq_len = seq_len / static_cast<int>(MqaSharedAttentionMeta::kC128Ratio);
    const int prefix_len = seq_len - extend_len;

    if (extend_len > max_extend_len) {
      max_extend_len = extend_len;
    }
    if (c128_seq_len > c128_max_seq_len_clamp1) {
      c128_max_seq_len_clamp1 = c128_seq_len;
    }

    mqa_shared.cu_extend_lens_host.push_back(mqa_shared.cu_extend_lens_host.back() + extend_len);
    mqa_shared.cu_prefix_lens_host.push_back(mqa_shared.cu_prefix_lens_host.back() + prefix_len);

    // Per-req SWA prefix-tail row: kTailStride entries covering [prefix_len - kTailStride, prefix_len).
    const int tail_first_j = prefix_len - kTailStride;
    int* row = mqa_shared.swa_prefix_tail_block_indices_host.data() + r * MqaSharedAttentionMeta::kSwaSize;
    const auto& swa_block_ids = req->swa_kv_cache_blocks;
    const auto& swa_block_idx_offsets = req->swa_kv_cache_block_idx_offsets;
    const bool use_buffer = (req_buffer_start >= 0);
    int swa_start_blk = 0;
    int buffer_slots = 0;
    if (use_buffer) {
      const auto range = ComputeSwaCacheBufferRange(req->kv_cached_token_num, seq_len, mqa_shared.block_token_num);
      swa_start_blk = range.swa_start_blk;
      buffer_slots = range.slots;
    }
    for (int m = 0; m < kTailStride; ++m) {
      const int pos = tail_first_j + m;
      row[m] = use_buffer
                   ? GetSwaBufferTokenPos(swa_block_idx_offsets, pos, mqa_shared.block_token_num, req_buffer_start,
                                          swa_start_blk)
                   : GetSwaPoolTokenPos(swa_block_ids, swa_block_idx_offsets, pos, mqa_shared.block_token_num);
    }
    if (use_buffer) {
      req_buffer_start += buffer_slots;
    }
    ++r;
  }

  MemcpyAsync(mqa_shared.cu_extend_lens_tensor.GetPtr<void>(), mqa_shared.cu_extend_lens_host.data(),
              mqa_shared.cu_extend_lens_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config.context->device->GetH2DStream());
  MemcpyAsync(mqa_shared.cu_prefix_lens_tensor.GetPtr<void>(), mqa_shared.cu_prefix_lens_host.data(),
              mqa_shared.cu_prefix_lens_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config.context->device->GetH2DStream());
  MemcpyAsync(mqa_shared.swa_prefix_tail_block_indices_tensor.GetPtr<void>(),
              mqa_shared.swa_prefix_tail_block_indices_host.data(),
              mqa_shared.swa_prefix_tail_block_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config.context->device->GetH2DStream());

  const bool noncausal = (config.run_mode == RunMode::kDSpark);
  const size_t effective_swa_size =
      noncausal ? RoundUp(MqaSharedAttentionMeta::kSwaSize + config.model_config.dspark->dspark_block_size,
                          MqaSharedAttentionMeta::kTopkBlockSize)
                : MqaSharedAttentionMeta::kSwaSize;
  const int block_table_stride = static_cast<int>(standard_meta.block_table.shape[1]);
  const int aligned_c128_max =
      RoundUp(c128_max_seq_len_clamp1, static_cast<int>(MqaSharedAttentionMeta::kTopkBlockSize));

  // DCP+MTP/DSpark split meta (dcp_mtp_token_index >= 0): attention_meta_creator.cpp splits one
  // multi-token request into N single-token metas, each with total_dp_input_ids_len == 1 -- but
  // req->GetInputIdsLength() above (via extend_len) still reports the ORIGINAL multi-token count
  // (the request object itself isn't split), so cu_extend_lens_host.back() -- the actual row
  // count PrepareDsv4MqaMeta's kernel below will write, one row per extend position -- is the
  // full original width, not 1. Sizing the buffers by the (possibly too-small) caller-supplied
  // total_dp_input_ids_len let the kernel write past the allocated view into whatever the shared
  // backing tensor's next meta/request occupies -- the actual root cause of DCP+DSpark/MTP
  // producing garbage: every one of the N split calls for one block silently corrupted its
  // neighbors' swa_block_indices/c128_block_indices/c128_global_positions.
  const size_t actual_extend_rows = static_cast<size_t>(mqa_shared.cu_extend_lens_host.back());
  const size_t alloc_rows = std::max(total_dp_input_ids_len, actual_extend_rows);

  // Slice per-meta views from the shared backing tensors.
  mqa_meta.swa_block_indices_tensor = mqa_shared.swa_block_indices_tensor.GetView(
      {alloc_rows, effective_swa_size}, mqa_shared.swa_block_indices_tensor.shape[0]);
  mqa_shared.swa_block_indices_tensor.shape[0] += mqa_meta.swa_block_indices_tensor.GetElementNumber();

  mqa_meta.c128_block_indices_tensor = mqa_shared.c128_block_indices_tensor.GetView(
      {alloc_rows, static_cast<size_t>(aligned_c128_max)}, mqa_shared.c128_block_indices_tensor.shape[0]);
  mqa_shared.c128_block_indices_tensor.shape[0] += mqa_meta.c128_block_indices_tensor.GetElementNumber();

  mqa_meta.c128_topk_lengths_tensor =
      mqa_shared.c128_topk_lengths_tensor.GetView({batch_size}, mqa_shared.c128_topk_lengths_tensor.shape[0]);
  mqa_shared.c128_topk_lengths_tensor.shape[0] += mqa_meta.c128_topk_lengths_tensor.GetElementNumber();

  // The c128 global-position output is only allocated (and only written) under DCP.
  int32_t* c128_global_positions_ptr = nullptr;
  const bool dcp_c128 = (config.dcp_size > 1);
  if (dcp_c128) {
    KLLM_CHECK_WITH_INFO(mqa_shared.c128_global_positions_allocated,
                         "c128_global_positions_tensor must be allocated when dcp_size > 1");
    mqa_meta.c128_global_positions_tensor = mqa_shared.c128_global_positions_tensor.GetView(
        {alloc_rows, static_cast<size_t>(aligned_c128_max)}, mqa_shared.c128_global_positions_tensor.shape[0]);
    mqa_shared.c128_global_positions_tensor.shape[0] += mqa_meta.c128_global_positions_tensor.GetElementNumber();
    c128_global_positions_ptr = mqa_meta.c128_global_positions_tensor.GetPtr<int32_t>();
  }

  PrepareDsv4MqaMeta(
      mqa_shared.cu_extend_lens_tensor.GetPtr<const int32_t>(),
      mqa_shared.cu_prefix_lens_tensor.GetPtr<const int32_t>(), standard_meta.block_table.GetPtr<const int32_t>(),
      mqa_meta.raw_out_loc_tensor.GetPtr<const int32_t>(),
      mqa_shared.swa_prefix_tail_block_indices_tensor.GetPtr<const int32_t>(), batch_size, mqa_shared.block_token_num,
      block_table_stride, max_extend_len, mqa_meta.swa_block_indices_tensor.GetPtr<int32_t>(),
      mqa_meta.c128_block_indices_tensor.GetPtr<int32_t>(), mqa_meta.c128_topk_lengths_tensor.GetPtr<int32_t>(),
      c128_global_positions_ptr, effective_swa_size, aligned_c128_max,
      /*fill_topk_with_stride=*/is_flash, noncausal, config.dcp_size, config.context->device->GetH2DStream());

  // Now that the kernel above has captured the wide (alloc_rows-row) pointers it needs to build
  // a noncausal window seeing every sibling position, narrow every per-meta view down to just
  // this split's own row so the LATER attend-time consumer (PagedDsv4AttentionLayer::ForwardT,
  // which has exactly ONE row of Q for this meta) reads the slot/window/chunk-list that actually
  // belongs to token dcp_mtp_token_index -- not row 0, which is some OTHER split meta's token.
  if (dcp_mtp_token_index >= 0) {
    // Cache the WIDE (pre-narrow) views for calls k=1..N-1 of this split group (see
    // block_indices_split_cache_* 's doc comment) -- captured before narrowing below.
    mqa_shared.block_indices_split_cache_req_ = dp_reqs.front();
    mqa_shared.block_indices_split_cache_swa_ = mqa_meta.swa_block_indices_tensor;
    mqa_shared.block_indices_split_cache_c128_ = mqa_meta.c128_block_indices_tensor;
    mqa_shared.block_indices_split_cache_topk_lengths_ = mqa_meta.c128_topk_lengths_tensor;
    mqa_shared.block_indices_split_cache_c128_global_ =
        c128_global_positions_ptr != nullptr ? mqa_meta.c128_global_positions_tensor : Tensor();

    const size_t row = static_cast<size_t>(dcp_mtp_token_index);
    mqa_meta.raw_out_loc_tensor = mqa_meta.raw_out_loc_tensor.GetView({1}, row);
    mqa_meta.swa_block_indices_tensor = mqa_meta.swa_block_indices_tensor.GetView(
        {1, effective_swa_size}, row * effective_swa_size);
    mqa_meta.c128_block_indices_tensor = mqa_meta.c128_block_indices_tensor.GetView(
        {1, static_cast<size_t>(aligned_c128_max)}, row * static_cast<size_t>(aligned_c128_max));
    if (c128_global_positions_ptr != nullptr) {
      mqa_meta.c128_global_positions_tensor = mqa_meta.c128_global_positions_tensor.GetView(
          {1, static_cast<size_t>(aligned_c128_max)}, row * static_cast<size_t>(aligned_c128_max));
    }
  }
}

void AssignTileSchedulerAndNumSplits(MqaAttentionMeta& mqa_meta, MqaSharedAttentionMeta& mqa_shared, size_t q_seq_len,
                                     size_t batch_size, bool is_flash) {
#ifdef ENABLE_CUDA
  const size_t meta_idx = is_flash ? mqa_shared.c4_tile_scheduler_metadatas.size() - 1 : q_seq_len - 1;
  mqa_meta.c4_tile_scheduler_metadata = mqa_shared.c4_tile_scheduler_metadatas[meta_idx];
  mqa_meta.c4_tile_scheduler_metadata.shape[2] = 0;  // mark as uninitialized; kernel fills it
  mqa_meta.c128_tile_scheduler_metadata = mqa_shared.c128_tile_scheduler_metadatas[meta_idx];
  mqa_meta.c128_tile_scheduler_metadata.shape[2] = 0;

  mqa_meta.c4_num_splits =
      mqa_shared.c4_num_splits_tensor.GetView({batch_size + 1}, mqa_shared.c4_num_splits_tensor.shape[0]);
  mqa_shared.c4_num_splits_tensor.shape[0] += mqa_meta.c4_num_splits.GetElementNumber();
  mqa_meta.c128_num_splits =
      mqa_shared.c128_num_splits_tensor.GetView({batch_size + 1}, mqa_shared.c128_num_splits_tensor.shape[0]);
  mqa_shared.c128_num_splits_tensor.shape[0] += mqa_meta.c128_num_splits.GetElementNumber();
#endif
}

// Build pre/post D2D copy address lists for non-contiguous SWA requests.
// Buffer layout: slots cover FA block indices [swa_start_blk, end_blk] contiguously.
//   buffer slot for FA block g = req_buffer_start + (g - swa_start_blk)
// Pre-copy:  swa_block pool → buffer for any block whose start < kv_cached.
//   This includes the boundary block (global_blk == kv_cached_blk) when kv_cached is not
//   block-aligned: it already holds tokens [blk_start, kv_cached) from the pool.
// Post-copy: buffer → swa_block pool for FA blocks in [kv_cached_blk, end_blk].
//   The boundary block receives BOTH pre-copy and post-copy when kv_cached is unaligned.
// Only blocks with an actual physical SWA allocation (in swa_kv_cache_blocks) are copied;
// newly-inserted blocks in [kv_cached_blk, end_blk] are written by the KV insert kernel
// and then post-copied to the pool.
template <typename ReqPtrContainer>
void PrepareSwaCopyLists(MqaAttentionMeta& mqa_meta, MqaSharedAttentionMeta& mqa_shared, const ReqPtrContainer& dp_reqs,
                         const AttentionBuilderConfig& config) {
  const int block_token_num = mqa_shared.block_token_num;
  const size_t swa_block_size = static_cast<size_t>(mqa_shared.swa_block_size);
  // Each buffer slot stores one layer's SWA KV data (per_layer_swa_block_size bytes).
  // Layer offset is applied via BatchMemoryD2D src_offset/dst_offset at Forward time.
  const size_t per_layer = static_cast<size_t>(mqa_shared.per_layer_swa_block_size);
  // global_blk (from req->swa_kv_cache_block_idx_offsets) is un-scaled (see the comment above
  // GetSwaPoolTokenPos): one unit spans exactly block_token_num global tokens, regardless of
  // dcp_size.
  const int span = block_token_num;

  int req_buffer_start = mqa_meta.swa_buffer_region_start;
  for (const auto* req : dp_reqs) {
    const int kv_cached = req->kv_cached_token_num;
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const auto& offsets = req->swa_kv_cache_block_idx_offsets;
    const auto& blocks = req->swa_kv_cache_blocks;
    // Buffer slots span [swa_start_blk, end_blk] arithmetically (see ComputeSwaCacheBufferRange's
    // comment) -- gaps in offsets still reserve a slot, just never get copied into it.
    const auto range = ComputeSwaCacheBufferRange(kv_cached, seq_len, block_token_num);

    const uint8_t* pool_base = static_cast<const uint8_t*>(req->swa_block_base_addr);
    const uint8_t* buf_base = mqa_shared.swa_cache_buffer.GetPtr<uint8_t>();

    // Slot number must match GetSwaBufferTokenPos exactly: req_buffer_start + (global_blk -
    // swa_start_blk), the arithmetic position within [swa_start_blk, end_blk] (see
    // SwaCacheBufferRange's comment) -- not an ordinal count of populated offsets entries.
    for (int i = 0; i < static_cast<int>(blocks.size()); ++i) {
      const int global_blk = static_cast<int>(offsets[i]);
      if (global_blk < range.swa_start_blk || global_blk > range.end_blk) continue;
      const int buffer_slot = req_buffer_start + (global_blk - range.swa_start_blk);
      const uint64_t pool_addr =
          reinterpret_cast<uint64_t>(pool_base + static_cast<size_t>(blocks[i]) * swa_block_size);
      const uint64_t buf_addr = reinterpret_cast<uint64_t>(buf_base + static_cast<size_t>(buffer_slot) * per_layer);

      // Pre-copy any block that already has cached tokens (pool → buffer).
      // Use global_blk * span < kv_cached rather than global_blk < kv_cached_blk
      // so the boundary block (kv_cached unaligned) is also pre-copied: it holds tokens
      // [blk_start, kv_cached) from the previous step and must be restored to the buffer.
      if (global_blk * span < kv_cached) {
        mqa_meta.swa_pre_copy_src_host.push_back(pool_addr);
        mqa_meta.swa_pre_copy_dst_host.push_back(buf_addr);
      }
      // Post-copy any block that will receive new KV data this step (buffer → pool).
      // The boundary block satisfies both conditions and gets pre- AND post-copied.
      if (global_blk >= range.kv_cached_blk) {
        mqa_meta.swa_post_copy_src_host.push_back(buf_addr);
        mqa_meta.swa_post_copy_dst_host.push_back(pool_addr);
      }
    }
    req_buffer_start += range.slots;
  }

  // H2D copy addr lists so that BatchMemoryD2D in Forward can use them directly.
  const size_t pre_n = mqa_meta.swa_pre_copy_src_host.size();
  if (pre_n > 0) {
    mqa_meta.swa_pre_copy_src_tensor = mqa_shared.swa_pre_copy_src_tensor.GetView({pre_n});
    mqa_meta.swa_pre_copy_dst_tensor = mqa_shared.swa_pre_copy_dst_tensor.GetView({pre_n});
    MemcpyAsync(mqa_meta.swa_pre_copy_src_tensor.GetPtr<void>(), mqa_meta.swa_pre_copy_src_host.data(),
                pre_n * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE, config.context->device->GetH2DStream());
    MemcpyAsync(mqa_meta.swa_pre_copy_dst_tensor.GetPtr<void>(), mqa_meta.swa_pre_copy_dst_host.data(),
                pre_n * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE, config.context->device->GetH2DStream());
  }
  const size_t post_n = mqa_meta.swa_post_copy_src_host.size();
  if (post_n > 0) {
    mqa_meta.swa_post_copy_src_tensor = mqa_shared.swa_post_copy_src_tensor.GetView({post_n});
    mqa_meta.swa_post_copy_dst_tensor = mqa_shared.swa_post_copy_dst_tensor.GetView({post_n});
    MemcpyAsync(mqa_meta.swa_post_copy_src_tensor.GetPtr<void>(), mqa_meta.swa_post_copy_src_host.data(),
                post_n * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE, config.context->device->GetH2DStream());
    MemcpyAsync(mqa_meta.swa_post_copy_dst_tensor.GetPtr<void>(), mqa_meta.swa_post_copy_dst_host.data(),
                post_n * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE, config.context->device->GetH2DStream());
  }
}

// Detect whether this batch needs the non-contiguous ("buffer") SWA sharding path, respecting
// RuntimeConfig override flags. Shared by both PrepareMqaFlash and PrepareMqaPaged.
//
// Under DCP (dcp_size > 1), BOTH flash and paged must agree on the same storage: buffer. Decode
// (paged) requests never populate req->swa_kv_cache_blocks / swa_kv_cache_block_idx_offsets at
// all (DCP's SWA layout is compact/buffer-based, scheme A -- see PrepareOutLoc's DCP comment), so
// the "naturally non-contiguous" scan below can never observe anything on the paged path and
// always falls through to false; if flash wrote to the pool while paged read from the buffer,
// decode would read never-written buffer memory regardless of how correct its own indices are
// (verified experimentally: fixing only the paged side made SWA indices resolve to real slots
// again but decode output was still garbage, because prefill's actual KV bytes were never in
// that buffer). So this must be a single dcp_size>1 check shared by both callers, not an
// is_paged-gated one -- prefill and decode have to target the same physical storage.
template <typename ReqPtrContainer>
static bool DetectNonContiguousSwa(const ReqPtrContainer& dp_reqs, const AttentionBuilderConfig& config) {
  // DCP has no working fallback: req->swa_kv_cache_blocks is permanently empty for paged (decode)
  // requests under DCP, so the buffer path isn't an optional perf mode here the way
  // enable_non_contiguous_swa_mode's "rollback" framing assumes for the non-DCP case -- disabling
  // it would make every decode step's SWA window resolve to -1 unconditionally. Checked before
  // the rollback flag on purpose: that flag's "force-disable" is only a meaningful rollback where
  // the pool path is actually a working alternative.
  if (config.dcp_size > 1) {
    return true;
  }
  const auto& rtcfg = config.runtime_config;
  if (!rtcfg.enable_non_contiguous_swa_mode) {
    return false;
  }
  if (rtcfg.force_non_contiguous_swa_mode) {
    return true;
  }
  for (const auto* req : dp_reqs) {
    const auto& offsets = req->swa_kv_cache_block_idx_offsets;
    for (size_t i = 0; i + 1 < offsets.size(); ++i) {
      if (offsets[i + 1] != offsets[i] + 1) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

// ── Public API ───────────────────────────────────────────────────────────────

void PrepareMqaFlash(MqaAttentionMeta& mqa_meta, MqaSharedAttentionMeta& mqa_shared,
                     const FlashAttentionMeta& flash_meta, const AttentionBuilderConfig& config) {
  if (flash_meta.dp_reqs.empty()) return;

  mqa_meta.Reset();

  InitSwaBasePointersIfNeeded(mqa_shared, flash_meta.dp_reqs);

  mqa_meta.has_non_contiguous_swa = DetectNonContiguousSwa(flash_meta.dp_reqs, config);

  if (mqa_meta.has_non_contiguous_swa) {
    ReserveSwaBufferRegion(mqa_meta, mqa_shared, flash_meta.dp_reqs, mqa_shared.block_token_num);
    PrepareSwaCopyLists(mqa_meta, mqa_shared, flash_meta.dp_reqs, config);
  }

  PrepareOutLoc(mqa_meta, mqa_shared, flash_meta.dp_reqs, config);
  // PCP (prefill context parallelism): PrepareOutLoc/PrepareDsv4MqaMeta below both operate at
  // GLOBAL (whole-request) granularity regardless of CP -- PrepareOutLoc's write-locations cover
  // every new token so every rank's redundant write (see Dsv4Mqa::Forward's PCP branch) lands
  // correctly, and PrepareDsv4MqaMeta's cu_extend_lens/cu_prefix_lens are plain per-request totals
  // (req->forwarding_tokens->size() is the GLOBAL sequence length -- CP never splits the Request
  // object itself, only which absolute positions this rank owns; see FlashAttentionMeta::
  // local_abs_positions). So under CP, swa_block_indices/c128_block_indices/c128_topk_lengths must
  // be sized and computed for the GLOBAL token count, not flash_meta.total_dp_input_ids_len (which
  // ModelInput::PrepareCpFlashSlots already narrowed to this rank's local zigzag share) -- Dsv4Mqa::
  // Forward selects this rank's own rows out of them (CpCommunicator::ScatterToLocal) right before
  // the attention-read phase, mirroring how it selects the expanded Q the same way.
  size_t total_dp_input_ids_len_for_indices = flash_meta.total_dp_input_ids_len;
  if (config.cp_size > 1) {
    size_t global_total = 0;
    for (const auto* req : flash_meta.dp_reqs) {
      global_total += req->GetInputIdsLength();
    }
    total_dp_input_ids_len_for_indices = global_total;
  }
  PrepareBlockIndicesAndTopkLengths(mqa_meta, mqa_shared, flash_meta.dp_reqs, total_dp_input_ids_len_for_indices,
                                    static_cast<const StandardAttentionMeta&>(flash_meta), config,
                                    /*is_flash=*/true);

  // Flash uses the extra entry at the back (index == decode_token_num_threshold)
  const size_t flash_batch = flash_meta.dp_reqs.size();
  AssignTileSchedulerAndNumSplits(mqa_meta, mqa_shared, /*q_seq_len=*/0, flash_batch, /*is_flash=*/true);
}

void PrepareMqaPaged(MqaAttentionMeta& mqa_meta, MqaSharedAttentionMeta& mqa_shared,
                     const PagedAttentionMeta& paged_meta, const AttentionBuilderConfig& config) {
  if (paged_meta.dp_reqs.empty()) return;

  mqa_meta.Reset();

  InitSwaBasePointersIfNeeded(mqa_shared, paged_meta.dp_reqs);

  // Paged (decode) requests DO populate req->swa_kv_cache_blocks / swa_kv_cache_block_idx_offsets
  // via the cache manager (DirectCacheManager::AllocateRequestBlocks / UpdateRequestTokens,
  // PrefixCacheManager's equivalents) -- the earlier "pool is always empty under DCP" assumption
  // was wrong. The buffer therefore needs the same pool<->buffer mirroring PrepareMqaFlash does,
  // or it only ever holds whatever this step's KV-insert kernel just wrote: every OTHER position
  // in the sliding window (the actual history) reads back buffer memory that was never
  // initialised/copied from the pool, producing garbage attention output. The crash that
  // originally motivated skipping this call predated the swa_pre_copy_*/swa_post_copy_* buffer
  // allocation fix in deepseek_v4_attention_meta.cpp (those tensors were unconditionally
  // allocated only when enable_non_contiguous_swa_mode, which defaults false); now that
  // allocation also triggers on dcp_size > 1, the same shared tensors PrepareMqaFlash writes into
  // are correctly sized here too.
  mqa_meta.has_non_contiguous_swa = DetectNonContiguousSwa(paged_meta.dp_reqs, config);

  if (mqa_meta.has_non_contiguous_swa) {
    // DCP+MTP/DSpark split meta (paged_meta.dcp_mtp_token_index >= 0): dp_reqs has exactly one
    // request shared by N calls (k = 0..N-1) for this step -- see
    // MqaSharedAttentionMeta::swa_buffer_split_cache_* 's doc comment for why only k=0 may
    // reserve a buffer region and queue the pre/post-copy D2D transfers; k=1..N-1 just reuse
    // k=0's region start so PrepareOutLoc/PrepareBlockIndicesAndTopkLengths's buffer-relative
    // slot math still sees the right offset, without re-reserving or re-queuing.
    const int dcp_mtp_token_index = paged_meta.dcp_mtp_token_index;
    if (dcp_mtp_token_index > 0 && mqa_shared.swa_buffer_split_cache_req_ == paged_meta.dp_reqs.front()) {
      mqa_meta.swa_buffer_region_start = mqa_shared.swa_buffer_split_cache_region_start_;
    } else {
      ReserveSwaBufferRegion(mqa_meta, mqa_shared, paged_meta.dp_reqs, mqa_shared.block_token_num);
      PrepareSwaCopyLists(mqa_meta, mqa_shared, paged_meta.dp_reqs, config);
      if (dcp_mtp_token_index >= 0) {
        mqa_shared.swa_buffer_split_cache_req_ = paged_meta.dp_reqs.front();
        mqa_shared.swa_buffer_split_cache_region_start_ = mqa_meta.swa_buffer_region_start;
      }
    }
  }

  PrepareOutLoc(mqa_meta, mqa_shared, paged_meta.dp_reqs, config, paged_meta.dcp_mtp_token_index);
  PrepareBlockIndicesAndTopkLengths(mqa_meta, mqa_shared, paged_meta.dp_reqs, paged_meta.total_dp_input_ids_len,
                                    static_cast<const StandardAttentionMeta&>(paged_meta), config,
                                    /*is_flash=*/false, paged_meta.dcp_mtp_token_index);

  const size_t paged_batch = paged_meta.dp_reqs.size();
  AssignTileSchedulerAndNumSplits(mqa_meta, mqa_shared, paged_meta.q_seq_len, paged_batch, /*is_flash=*/false);
}

}  // namespace ksana_llm
