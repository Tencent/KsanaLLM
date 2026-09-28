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
// RESERVED INTERFACE, NOT WIRED YET. Nothing calls BuildLateLayerTailLayout(): the feature's
// runtime flag is rejected at config-parse time until DeepSeek-V4.1's MQA path lands, because
// the tail has to narrow the whole prefill prepare chain (rotary / MLA / DSA / MQA / C4
// indexer) rather than just the window the MQA step derives. This header exists so the
// row-layout contract, which is the part that is independent of the attention internals, is
// settled and unit-testable before that work starts.
//
// The layers from `late_layer_start` on (21..39 for this checkpoint) never compress KV and
// never own an indexer; during prefill they only "owe" their own sliding-window KV, and
// decode never looks further back than `sliding_window` tokens. Their prefill therefore only
// needs each request's last `sliding_window` tokens.
//
// Reference: sglang `late_layer_tail_layout`
// (python/sglang/srt/model_executor/.../dsv4_attn_metadata_kernels.py:437-466), which returns
// `(token_indices, tail_lens_cpu, floor)` with `floor = seq_len - tail_len`.
struct LateLayerTailLayout {
  // Row indices into the full extend layout (requests packed back to back, same order as the
  // prefill batch). The late layers run on exactly these rows.
  std::vector<int64_t> token_indices;
  // Per-request token count of the tail, aligned with the input request order.
  std::vector<int32_t> tail_lens;
  // Per-request first row of the tail within that request, i.e. the SWA window lower bound
  // (`seq_len - tail_len`). Passed to the SWA page-index build so the replayed window starts
  // at the tail instead of at row 0 — the window KV before the tail was never written by the
  // late layers.
  std::vector<int32_t> tail_starts;
  // Total number of tail rows == token_indices.size().
  size_t total_tail_tokens = 0;

  bool Empty() const { return token_indices.empty(); }
  void Clear() {
    token_indices.clear();
    tail_lens.clear();
    tail_starts.clear();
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

}  // namespace ksana_llm
