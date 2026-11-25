/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <vector>

#include "runtime/forward_request.h"
#include "utils/status.h"

namespace ksana_llm {

// Row layout of the "late layer tail" used by decoder SWA bounded replay.
//
// The layers after the last KV source (21..39 in this checkpoint) write only their own
// sliding-window KV for the tail; some still compute indexer top-k over the source's full
// compressed history. Uncomputed prompt rows must not be exposed to full-output readers.
// Reference: sglang `late_layer_tail_layout` returns packed extend row indices and the
// per-request absolute query start `seq_len - tail_len`.
struct LateLayerTailLayout {
  // Row indices into the full extend layout (requests packed back to back, same order as the
  // prefill batch). The late layers run on exactly these rows.
  std::vector<int64_t> token_indices;
  // Per-request token count of the tail, aligned with the input request order.
  std::vector<int32_t> tail_lens;
  // Per-request absolute first query position: forwarding_tokens.size() - tail_len.
  std::vector<int32_t> query_starts;
  // Total number of tail rows == token_indices.size().
  size_t total_tail_tokens = 0;
  // Total new-token count of `reqs`: the width of the packed extend layout `token_indices` indexes
  // into. Summed from the requests, so it is the GLOBAL count even under PCP, where
  // FlashAttentionMeta::total_dp_input_ids_len has been narrowed to one rank's zigzag-local share.
  size_t total_extend_tokens = 0;

  // Fully retained queries can still read the SWA history written by earlier steps.
  int32_t SwaFloor(size_t index, const ForwardRequest& request) const {
    return request.GetInputIdsLength() > static_cast<size_t>(tail_lens[index]) ? query_starts[index] : 0;
  }

  void Clear() {
    token_indices.clear();
    tail_lens.clear();
    query_starts.clear();
    total_tail_tokens = 0;
    total_extend_tokens = 0;
  }
};

// Fills `layout` with the last `window` rows of every request in `reqs`.
//
// `window` is the model's sliding window (128 for DeepSeek-V4.1). Requests shorter than the
// window keep all of their rows, so the result is an exact prefill when the prompt fits in
// the window and a truncated one otherwise. Rows are emitted in request order, which matches
// the packed extend layout the encoder produces.
template <typename Request = ForwardRequest>
Status BuildLateLayerTailLayout(const std::vector<Request>& reqs, size_t window, LateLayerTailLayout& layout);

// Compact Q chunks retain their original source chunk's KV coordinate system.
struct LateLayerTailChunks {
  std::vector<int32_t> token_starts;
  std::vector<size_t> source_chunks;
};
Status BuildLateLayerTailChunks(const LateLayerTailLayout& layout, const std::vector<int32_t>& full_token_starts,
                                LateLayerTailChunks& chunks);

}  // namespace ksana_llm
