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
// per-row absolute SWA floor `seq_len - tail_len`.
struct LateLayerTailLayout {
  // Row indices into the full extend layout (requests packed back to back, same order as the
  // prefill batch). The late layers run on exactly these rows.
  std::vector<int64_t> token_indices;
  // Per-request token count of the tail, aligned with the input request order.
  std::vector<int32_t> tail_lens;
  // Per-request first tail row within this step's extend: extend_len - tail_len.
  std::vector<int32_t> tail_starts;
  // Per-request absolute SWA floor: forwarding_tokens.size() - tail_len. Do not use
  // tail_starts as the floor when an earlier prefix was cached or skipped.
  std::vector<int32_t> swa_floors;
  // Total number of tail rows == token_indices.size().
  size_t total_tail_tokens = 0;

  bool Empty() const { return token_indices.empty(); }
  void Clear() {
    token_indices.clear();
    tail_lens.clear();
    tail_starts.clear();
    swa_floors.clear();
    total_tail_tokens = 0;
  }
};

// Fills `layout` with the last `window` rows of every request in `reqs`.
//
// `window` is the model's sliding window (128 for DeepSeek-V4.1). Requests shorter than the
// window keep all of their rows, so the result is an exact prefill when the prompt fits in
// the window and a truncated one otherwise. Rows are emitted in request order, which matches
// the packed extend layout the encoder produces.
Status BuildLateLayerTailLayout(const std::vector<ForwardRequest>& reqs, size_t window,
                                LateLayerTailLayout& layout);
Status BuildLateLayerTailLayout(const std::vector<const ForwardRequest*>& reqs, size_t window,
                                LateLayerTailLayout& layout);
Status BuildLateLayerTailLayout(const std::vector<ForwardRequest*>& reqs, size_t window,
                                LateLayerTailLayout& layout);
Status ValidateLateLayerTailReaders(const std::vector<const ForwardRequest*>& reqs,
                                    const LateLayerTailLayout& layout);
Status ValidateLateLayerTailReaders(const std::vector<ForwardRequest*>& reqs, const LateLayerTailLayout& layout);

struct LateLayerMixedLayout {
  std::vector<int64_t> token_indices;
  size_t full_flash_tokens = 0;
  size_t tail_flash_tokens = 0;
  size_t decode_tokens = 0;
};
Status BuildLateLayerMixedLayout(const LateLayerTailLayout& flash_tail, size_t full_flash_tokens,
                                size_t decode_tokens, LateLayerMixedLayout& mixed);

// Compact Q chunks retain their original source chunk's KV coordinate system.
struct LateLayerTailChunks {
  std::vector<int32_t> token_starts;
  std::vector<size_t> source_chunks;
};
Status BuildLateLayerTailChunks(const LateLayerTailLayout& layout, const std::vector<int32_t>& full_token_starts,
                               LateLayerTailChunks& chunks);

}  // namespace ksana_llm
