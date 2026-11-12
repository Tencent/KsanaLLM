/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_mqa_builder.h"

#include <fmt/core.h>

#include <algorithm>
#include <atomic>
#include <vector>

#include "configure/environment.h"
#include "device/device_utils.h"
#if (defined(HAS_SM120) || defined(HAS_SM120A)) && defined(ENABLE_CUDA)
#  include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"
#endif
#include "models/deepseek_v4/attention_meta/prepare_dsv4_mqa_meta_dispatch.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

namespace {

// ── Helper: physical-position calculators ────────────────────────────────────

// A SWA block-id always spans exactly block_token_num tokens, so swa_kv_cache_block_idx_offsets'
// values are already in this un-scaled, per-block_token_num unit.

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
// One block-id always spans exactly block_token_num tokens.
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
                   const AttentionBuilderConfig& config) {
  const int block_token_num = mqa_shared.block_token_num;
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
}

template <typename ReqPtrContainer>
void PrepareBlockIndicesAndTopkLengths(MqaAttentionMeta& mqa_meta, MqaSharedAttentionMeta& mqa_shared,
                                       const ReqPtrContainer& dp_reqs, size_t total_dp_input_ids_len,
                                       const StandardAttentionMeta& standard_meta, const AttentionBuilderConfig& config,
                                       bool is_flash) {
  const size_t batch_size = dp_reqs.size();

  // tail_stride: number of prefix entries to pre-fill per request (sliding window - 1, same for causal/noncausal).
  constexpr int kTailStride = MqaSharedAttentionMeta::kSwaSize - 1;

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

  // Defensive: size the per-meta views by the actual extend-row count, which the caller's
  // total_dp_input_ids_len should match.
  const size_t actual_extend_rows = static_cast<size_t>(mqa_shared.cu_extend_lens_host.back());
  const size_t alloc_rows = std::max(total_dp_input_ids_len, actual_extend_rows);

  // Slice per-meta views from the shared backing tensors.
  const size_t swa_offset = mqa_shared.swa_block_indices_tensor.shape[0];
  mqa_meta.swa_block_indices_tensor =
      mqa_shared.swa_block_indices_tensor.GetView({alloc_rows, effective_swa_size}, swa_offset);
  mqa_shared.swa_block_indices_tensor.shape[0] += mqa_meta.swa_block_indices_tensor.GetElementNumber();

  mqa_meta.c128_block_indices_tensor = mqa_shared.c128_block_indices_tensor.GetView(
      {alloc_rows, static_cast<size_t>(aligned_c128_max)}, mqa_shared.c128_block_indices_tensor.shape[0]);
  mqa_shared.c128_block_indices_tensor.shape[0] += mqa_meta.c128_block_indices_tensor.GetElementNumber();

  mqa_meta.c128_topk_lengths_tensor =
      mqa_shared.c128_topk_lengths_tensor.GetView({batch_size}, mqa_shared.c128_topk_lengths_tensor.shape[0]);
  mqa_shared.c128_topk_lengths_tensor.shape[0] += mqa_meta.c128_topk_lengths_tensor.GetElementNumber();

  PrepareDsv4MqaMeta(
      mqa_shared.cu_extend_lens_tensor.GetPtr<const int32_t>(),
      mqa_shared.cu_prefix_lens_tensor.GetPtr<const int32_t>(), standard_meta.block_table.GetPtr<const int32_t>(),
      mqa_meta.raw_out_loc_tensor.GetPtr<const int32_t>(),
      mqa_shared.swa_prefix_tail_block_indices_tensor.GetPtr<const int32_t>(), batch_size, mqa_shared.block_token_num,
      block_table_stride, max_extend_len, mqa_meta.swa_block_indices_tensor.GetPtr<int32_t>(),
      mqa_meta.c128_block_indices_tensor.GetPtr<int32_t>(), mqa_meta.c128_topk_lengths_tensor.GetPtr<int32_t>(),
      nullptr, effective_swa_size, aligned_c128_max,
      /*fill_topk_with_stride=*/is_flash, noncausal, config.context->device->GetH2DStream());
#if (defined(HAS_SM120) || defined(HAS_SM120A)) && defined(ENABLE_CUDA)
  if (mqa_shared.reuse_sm120_swa_metadata) {
    const auto& shape = mqa_meta.swa_block_indices_tensor.shape;
    const size_t rows = shape[0];
    const size_t width = shape[1];
    // Each verify group owns all its query rows after DCP split metas were removed.
    KLLM_CHECK_WITH_INFO(swa_offset + rows * width <= mqa_shared.sm120_swa_indices_tensor.GetElementNumber(),
                         "SM120 SWA index views exceed shared storage");
    mqa_meta.sm120_swa_indices_tensor = mqa_shared.sm120_swa_indices_tensor.GetView(shape, swa_offset);
    const size_t row_offset = mqa_shared.raw_out_loc_tensor.shape[0] - mqa_meta.raw_out_loc_tensor.GetElementNumber();
    KLLM_CHECK_WITH_INFO(row_offset + rows <= mqa_shared.sm120_swa_lengths_tensor.GetElementNumber(),
                         "SM120 SWA length views exceed shared storage");
    mqa_meta.sm120_swa_lengths_tensor = mqa_shared.sm120_swa_lengths_tensor.GetView({rows}, row_offset);
    auto& stream = config.context->device->GetH2DStream();
    MemcpyAsync(mqa_meta.sm120_swa_indices_tensor.GetPtr<void>(), mqa_meta.swa_block_indices_tensor.GetPtr<void>(),
                rows * width * sizeof(int32_t), MEMCPY_DEVICE_TO_DEVICE, stream);
    llm_kernels::nvidia::ConvertSwaIndicesToPrefixValid(
        mqa_meta.sm120_swa_indices_tensor.GetPtr<int32_t>(), static_cast<int>(rows), static_cast<int>(width),
        mqa_meta.sm120_swa_lengths_tensor.GetPtr<int32_t>(), stream.Get());
  }
#endif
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
  // global_blk (from req->swa_kv_cache_block_idx_offsets) is un-scaled: one unit spans exactly
  // block_token_num global tokens.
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
template <typename ReqPtrContainer>
static bool DetectNonContiguousSwa(const ReqPtrContainer& dp_reqs, const AttentionBuilderConfig& config) {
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

  mqa_meta.has_non_contiguous_swa = DetectNonContiguousSwa(paged_meta.dp_reqs, config);

  if (mqa_meta.has_non_contiguous_swa) {
    ReserveSwaBufferRegion(mqa_meta, mqa_shared, paged_meta.dp_reqs, mqa_shared.block_token_num);
    PrepareSwaCopyLists(mqa_meta, mqa_shared, paged_meta.dp_reqs, config);
  }

  PrepareOutLoc(mqa_meta, mqa_shared, paged_meta.dp_reqs, config);
  PrepareBlockIndicesAndTopkLengths(mqa_meta, mqa_shared, paged_meta.dp_reqs, paged_meta.total_dp_input_ids_len,
                                    static_cast<const StandardAttentionMeta&>(paged_meta), config,
                                    /*is_flash=*/false);

  const size_t paged_batch = paged_meta.dp_reqs.size();
  AssignTileSchedulerAndNumSplits(mqa_meta, mqa_shared, paged_meta.q_seq_len, paged_batch, /*is_flash=*/false);
}

}  // namespace ksana_llm
