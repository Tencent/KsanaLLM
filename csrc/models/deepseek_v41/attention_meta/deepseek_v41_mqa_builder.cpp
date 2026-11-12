/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.h"

#include <algorithm>

#include "device/device_utils.h"
#if (defined(HAS_SM120) || defined(HAS_SM120A)) && defined(ENABLE_CUDA)
#  include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"
#endif
#include "models/deepseek_v4/attention_meta/prepare_dsv4_mqa_meta_dispatch.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

namespace {

template <typename ReqPtrContainer>
void PrepareV41OutLoc(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                      const ReqPtrContainer& dp_reqs, const AttentionBuilderConfig& config) {
  // V41SwaPoolTokenPos maps a token to its SWA row by offsets[0] + i, which only holds while the SWA
  // offsets are contiguous. Non-contiguous SWA mode breaks that assumption and would silently map
  // tokens to the wrong rows, so reject it at this common entry (flash and paged both land here)
  // instead of only on the flash path.
  KLLM_CHECK_WITH_INFO(!config.runtime_config.enable_non_contiguous_swa_mode,
                       "MqaV41SharedAttentionMeta does not support non-contiguous SWA mode yet");

  const int block_token_num = mqa_shared.block_token_num;
  for (const auto* req : dp_reqs) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - req->GetInputIdsLength();
    const auto& swa_block_ids = req->swa_kv_cache_blocks;
    const auto& swa_block_idx_offsets = req->swa_kv_cache_block_idx_offsets;
    for (int i = prefix_len; i < seq_len; ++i) {
      mqa_meta.raw_out_loc_host.push_back(V41SwaPoolTokenPos(swa_block_ids, swa_block_idx_offsets, i, block_token_num));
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
void PrepareV41BlockIndices(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                            const ReqPtrContainer& dp_reqs, size_t total_dp_input_ids_len,
                            const StandardAttentionMeta& standard_meta, const AttentionBuilderConfig& config,
                            bool is_flash) {
  const size_t batch_size = dp_reqs.size();
  // DSpark retains a full prefix window, followed by every token in its draft block.
  const int tail_stride = static_cast<int>(MqaV41SharedAttentionMeta::kSwaSize) - !mqa_meta.noncausal;

  mqa_shared.cu_extend_lens_host.assign(1, 0);
  mqa_shared.cu_prefix_lens_host.assign(1, 0);
  mqa_shared.swa_prefix_tail_block_indices_host.assign(batch_size * MqaV41SharedAttentionMeta::kSwaSize, -1);

  int max_extend_len = 0;
  size_t r = 0;
  for (const auto* req : dp_reqs) {
    const int extend_len = req->GetInputIdsLength();
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;

    if (extend_len > max_extend_len) {
      max_extend_len = extend_len;
    }

    mqa_shared.cu_extend_lens_host.push_back(mqa_shared.cu_extend_lens_host.back() + extend_len);
    mqa_shared.cu_prefix_lens_host.push_back(mqa_shared.cu_prefix_lens_host.back() + prefix_len);

    // Per-request SWA prefix-tail rows covering [prefix_len - tail_stride, prefix_len).
    const int tail_first_j = prefix_len - tail_stride;
    int* row = mqa_shared.swa_prefix_tail_block_indices_host.data() + r * MqaV41SharedAttentionMeta::kSwaSize;
    const auto& swa_block_ids = req->swa_kv_cache_blocks;
    const auto& swa_block_idx_offsets = req->swa_kv_cache_block_idx_offsets;
    for (int m = 0; m < tail_stride; ++m) {
      row[m] = V41SwaPoolTokenPos(swa_block_ids, swa_block_idx_offsets, tail_first_j + m, mqa_shared.block_token_num);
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

  const int block_table_stride = static_cast<int>(standard_meta.block_table.shape[1]);

  // PrepareDsv4MqaMeta writes one row per extend position, so cu_extend_lens.back() is the real row
  // count. Under CP the caller passes this rank's local count, which is smaller; sizing by it alone
  // lets the kernel write past the view into the shared tensor's neighbors (mirrors V4's alloc_rows).
  const size_t actual_extend_rows = static_cast<size_t>(mqa_shared.cu_extend_lens_host.back());
  const size_t alloc_rows = std::max(total_dp_input_ids_len, actual_extend_rows);

  // Slice per-meta views from the shared backing tensors.
  mqa_meta.swa_block_indices_tensor = mqa_shared.swa_block_indices_tensor.GetView(
      {alloc_rows, MqaV41SharedAttentionMeta::kSwaSize}, mqa_shared.swa_block_indices_tensor.shape[0]);
  mqa_shared.swa_block_indices_tensor.shape[0] += mqa_meta.swa_block_indices_tensor.GetElementNumber();

  // SWA-only mode: the kernel fills only swa_block_indices.
  PrepareDsv4MqaMeta(
      mqa_shared.cu_extend_lens_tensor.GetPtr<const int32_t>(),
      mqa_shared.cu_prefix_lens_tensor.GetPtr<const int32_t>(), standard_meta.block_table.GetPtr<const int32_t>(),
      mqa_meta.raw_out_loc_tensor.GetPtr<const int32_t>(),
      mqa_shared.swa_prefix_tail_block_indices_tensor.GetPtr<const int32_t>(), batch_size, mqa_shared.block_token_num,
      block_table_stride, max_extend_len, mqa_meta.swa_block_indices_tensor.GetPtr<int32_t>(),
      /*c128_block_indices=*/nullptr, /*c128_topk_lengths=*/nullptr, /*c128_global_positions=*/nullptr,
      static_cast<int>(MqaV41SharedAttentionMeta::kSwaSize),
      /*c128_block_indices_stride=*/0,
      /*fill_topk_with_stride=*/is_flash, /*noncausal=*/false,
      config.context->device->GetH2DStream());
#if (defined(HAS_SM120) || defined(HAS_SM120A)) && defined(ENABLE_CUDA)
  if (mqa_shared.reuse_sm120_swa_metadata) {
    const auto& shape = mqa_meta.swa_block_indices_tensor.shape;
    const size_t rows = shape[0];
    const size_t width = shape[1];
    // The source cursor is in int32 elements, not rows. It covers all groups.
    const size_t offset = mqa_shared.swa_block_indices_tensor.shape[0] - rows * width;
    KLLM_CHECK_WITH_INFO(offset + rows * width <= mqa_shared.sm120_swa_indices_tensor.GetElementNumber(),
                         "SM120 SWA index views exceed shared storage");
    mqa_meta.sm120_swa_indices_tensor = mqa_shared.sm120_swa_indices_tensor.GetView(shape, offset);
    const size_t row_offset = mqa_shared.raw_out_loc_tensor.shape[0] - rows;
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

void AssignV41TileSchedulerAndNumSplits(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                                        size_t q_seq_len, size_t batch_size, bool is_flash) {
#ifdef ENABLE_CUDA
  const size_t meta_idx = is_flash ? mqa_shared.c1_tile_scheduler_metadatas.size() - 1 : q_seq_len - 1;
  mqa_meta.c1_tile_scheduler_metadata = mqa_shared.c1_tile_scheduler_metadatas[meta_idx];
  mqa_meta.c1_tile_scheduler_metadata.shape[2] = 0;  // mark as uninitialized; kernel fills it
  mqa_meta.c2_tile_scheduler_metadata = mqa_shared.c2_tile_scheduler_metadatas[meta_idx];
  mqa_meta.c2_tile_scheduler_metadata.shape[2] = 0;

  mqa_meta.c1_num_splits =
      mqa_shared.c1_num_splits_tensor.GetView({batch_size + 1}, mqa_shared.c1_num_splits_tensor.shape[0]);
  mqa_shared.c1_num_splits_tensor.shape[0] += mqa_meta.c1_num_splits.GetElementNumber();
  mqa_meta.c2_num_splits =
      mqa_shared.c2_num_splits_tensor.GetView({batch_size + 1}, mqa_shared.c2_num_splits_tensor.shape[0]);
  mqa_shared.c2_num_splits_tensor.shape[0] += mqa_meta.c2_num_splits.GetElementNumber();
#endif
}

}  // namespace

// ── Public API ───────────────────────────────────────────────────────────────

Status BuildMqaV41TailHost(const std::vector<ForwardRequest*>& reqs, const LateLayerTailLayout& layout,
                         int block_token_num, std::vector<int32_t>& raw_out_loc,
                         std::vector<int32_t>& swa_indices) {
  raw_out_loc.clear();
  swa_indices.clear();
  if (block_token_num <= 0 || reqs.size() != layout.tail_lens.size() || reqs.size() != layout.swa_floors.size()) {
    return Status(RET_INVALID_ARGUMENT, "Invalid V4.1 tail SWA layout");
  }
  constexpr int window = static_cast<int>(MqaV41SharedAttentionMeta::kSwaSize);
  for (size_t r = 0; r < reqs.size(); ++r) {
    const auto* req = reqs[r];
    if (req == nullptr || !req->forwarding_tokens || layout.tail_lens[r] < 0 || layout.tail_lens[r] > window ||
        layout.swa_floors[r] < 0 ||
        static_cast<size_t>(layout.swa_floors[r]) + layout.tail_lens[r] != req->forwarding_tokens->size()) {
      raw_out_loc.clear();
      swa_indices.clear();
      return Status(RET_INVALID_ARGUMENT, "Tail SWA floor does not match the request's absolute tail positions");
    }
    const auto& blocks = req->swa_kv_cache_blocks;
    const auto& offsets = req->swa_kv_cache_block_idx_offsets;
    if (blocks.size() != offsets.size()) {
      raw_out_loc.clear();
      swa_indices.clear();
      return Status(RET_INVALID_ARGUMENT, "Tail SWA block ids and offsets must have equal lengths");
    }
    for (size_t b = 1; b < offsets.size(); ++b) {
      if (offsets[b] != offsets[b - 1] + 1) {
        raw_out_loc.clear();
        swa_indices.clear();
        return Status(RET_INVALID_ARGUMENT, "Tail SWA requires contiguous block offsets");
      }
    }
    for (int t = 0; t < layout.tail_lens[r]; ++t) {
      const int pos = layout.swa_floors[r] + t;
      const int write_slot = V41SwaPoolTokenPos(blocks, offsets, pos, block_token_num);
      if (write_slot < 0) {
        raw_out_loc.clear();
        swa_indices.clear();
        return Status(RET_INVALID_ARGUMENT, "Tail SWA query has no writable physical cache slot");
      }
      raw_out_loc.push_back(write_slot);
      for (int column = 0; column < window; ++column) {
        const int kv_pos = pos - (window - 1) + column;
        swa_indices.push_back(V41SwaPoolTokenPosWithFloor(blocks, offsets, kv_pos, block_token_num,
                                                         layout.swa_floors[r]));
      }
    }
  }
  if (raw_out_loc.size() != layout.total_tail_tokens) {
    raw_out_loc.clear();
    swa_indices.clear();
    return Status(RET_INVALID_ARGUMENT, "Tail SWA row count does not match the tail layout");
  }
  return Status();
}

void PrepareMqaV41Flash(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                        const FlashAttentionMeta& flash_meta, const AttentionBuilderConfig& config) {
  if (flash_meta.dp_reqs.empty()) return;

  mqa_meta.Reset();

  PrepareV41OutLoc(mqa_meta, mqa_shared, flash_meta.dp_reqs, config);
  // Under CP, flash_meta.total_dp_input_ids_len is this rank's zigzag-local count (narrowed by
  // ModelInput::PrepareCpFlashSlots), but the SWA indices are computed for the whole gathered
  // sequence and ScatterToLocal selects this rank's rows later (see Dsv41Mqa::RunDsv4AttentionCP).
  // Size them by the global count, mirroring DeepSeekV4's PrepareMqaFlash.
  size_t total_dp_input_ids_len_for_indices = flash_meta.total_dp_input_ids_len;
  if (config.cp_size > 1) {
    size_t global_total = 0;
    for (const auto* req : flash_meta.dp_reqs) {
      global_total += req->GetInputIdsLength();
    }
    total_dp_input_ids_len_for_indices = global_total;
  }
  PrepareV41BlockIndices(mqa_meta, mqa_shared, flash_meta.dp_reqs, total_dp_input_ids_len_for_indices,
                         static_cast<const StandardAttentionMeta&>(flash_meta), config,
                         /*is_flash=*/true);

  // Flash uses the extra entry at the back (index == decode_token_num_threshold)
  const size_t flash_batch = flash_meta.dp_reqs.size();
  AssignV41TileSchedulerAndNumSplits(mqa_meta, mqa_shared, /*q_seq_len=*/0, flash_batch, /*is_flash=*/true);
}

void PrepareMqaV41Paged(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                        const PagedAttentionMeta& paged_meta, const AttentionBuilderConfig& config) {
  if (paged_meta.dp_reqs.empty()) return;

  mqa_meta.Reset();

  PrepareV41OutLoc(mqa_meta, mqa_shared, paged_meta.dp_reqs, config);
  PrepareV41BlockIndices(mqa_meta, mqa_shared, paged_meta.dp_reqs, paged_meta.total_dp_input_ids_len,
                         static_cast<const StandardAttentionMeta&>(paged_meta), config,
                         /*is_flash=*/false);

  const size_t paged_batch = paged_meta.dp_reqs.size();
  AssignV41TileSchedulerAndNumSplits(mqa_meta, mqa_shared, paged_meta.q_seq_len, paged_batch, /*is_flash=*/false);
}

}  // namespace ksana_llm
