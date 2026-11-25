/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cstddef>
#include <vector>

#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

namespace ksana_llm {

// Maps a logical token position to its physical slot in the SWA pool.
// Assumes swa_kv_cache_block_idx_offsets are contiguous (offsets[i] == offsets[0] + i).
// Returns -1 when token_pos falls outside the allocated SWA window; that is also how the
// encoder-replay floor is expressed — the request only binds SWA blocks from the replay start
// onwards, so every position below it resolves to -1 and the kernels skip those slots.
// Shared by the V4.1 MQA meta builders and unit tests.
inline int V41SwaPoolTokenPos(const std::vector<int>& swa_block_ids, const std::vector<size_t>& swa_block_idx_offsets,
                              int token_pos, int block_token_num) {
  if (token_pos < 0) return -1;
  if (swa_block_idx_offsets.empty()) return -1;
  const int global_block_idx = token_pos / block_token_num;
  const int local_swa_idx = global_block_idx - static_cast<int>(swa_block_idx_offsets[0]);
  if (local_swa_idx < 0 || local_swa_idx >= static_cast<int>(swa_block_ids.size())) return -1;
  return swa_block_ids[local_swa_idx] * block_token_num + (token_pos % block_token_num);
}

// A bound SWA page can contain tokens that a late layer never computed; mask them
// by absolute position rather than relying on page presence alone.
inline int V41SwaPoolTokenPosWithFloor(const std::vector<int>& swa_block_ids,
                                       const std::vector<size_t>& swa_block_idx_offsets, int token_pos,
                                       int block_token_num, int swa_floor) {
  return token_pos < swa_floor ? -1
                               : V41SwaPoolTokenPos(swa_block_ids, swa_block_idx_offsets, token_pos, block_token_num);
}

#ifdef ENABLE_CUDA
// NVIDIA CPU payload for tail queries; every SWA row is floored in absolute token coordinates.
Status BuildMqaV41TailHost(const std::vector<ForwardRequest*>& reqs, const LateLayerTailLayout& layout,
                         int block_token_num, std::vector<int32_t>& raw_out_loc,
                         std::vector<int32_t>& swa_indices);
#endif

// Prepares per-batch V4.1 MQA metadata for the flash (prefill) path.
void PrepareMqaV41Flash(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                        const FlashAttentionMeta& flash_meta, const AttentionBuilderConfig& config);

// Prepares per-batch V4.1 MQA metadata for the paged (decode) path.
void PrepareMqaV41Paged(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                        const PagedAttentionMeta& paged_meta, const AttentionBuilderConfig& config);

}  // namespace ksana_llm
