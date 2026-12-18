/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"

#include <algorithm>
#include <limits>
#include <type_traits>

#include "utils/logger.h"

namespace ksana_llm {

template <typename Request>
Status BuildLateLayerTailLayout(const std::vector<Request>& reqs, size_t window, LateLayerTailLayout& layout) {
  layout.Clear();
  if (window == 0) {
    return Status(RET_INVALID_ARGUMENT, "BuildLateLayerTailLayout requires a non-zero sliding window");
  }

  int64_t base = 0;
  for (const auto& item : reqs) {
    const ForwardRequest* req;
    if constexpr (std::is_pointer_v<Request>) {
      req = item;
    } else {
      req = &item;
    }
    if (req == nullptr || !req->forwarding_tokens) {
      layout.Clear();
      return Status(RET_INVALID_ARGUMENT, "BuildLateLayerTailLayout requires forwarding_tokens for every request");
    }
    const size_t seq_len = req->forwarding_tokens->size();
    const size_t extend_len = req->GetInputIdsLength();
    const size_t tail_len = std::min(extend_len, window);
    const size_t tail_start = extend_len - tail_len;
    const size_t query_start = seq_len - tail_len;
    layout.tail_lens.push_back(static_cast<int32_t>(tail_len));
    layout.query_starts.push_back(static_cast<int32_t>(query_start));
    for (int64_t row = base + static_cast<int64_t>(tail_start); row < base + static_cast<int64_t>(extend_len); ++row) {
      layout.token_indices.push_back(row);
    }
    base += static_cast<int64_t>(extend_len);
  }
  layout.total_tail_tokens = layout.token_indices.size();
  layout.total_extend_tokens = static_cast<size_t>(base);

  KLLM_LOG_DEBUG << "deepseek_v41 late-layer tail: " << reqs.size() << " request(s), window=" << window
                 << ", tail tokens=" << layout.total_tail_tokens;
  return Status();
}

template Status BuildLateLayerTailLayout(const std::vector<ForwardRequest>&, size_t, LateLayerTailLayout&);
template Status BuildLateLayerTailLayout(const std::vector<ForwardRequest*>&, size_t, LateLayerTailLayout&);
template Status BuildLateLayerTailLayout(const std::vector<const ForwardRequest*>&, size_t, LateLayerTailLayout&);

Status BuildLateLayerTailChunks(const LateLayerTailLayout& layout, const std::vector<int32_t>& full_token_starts,
                                LateLayerTailChunks& chunks) {
  chunks.token_starts.assign(1, 0);
  chunks.source_chunks.clear();
  if (full_token_starts.empty() || full_token_starts.front() != 0 ||
      !std::is_sorted(full_token_starts.begin(), full_token_starts.end()) ||
      layout.total_tail_tokens != layout.token_indices.size() ||
      layout.total_tail_tokens > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return Status(RET_INVALID_ARGUMENT, "Invalid late-layer tail chunk boundaries");
  }
  int64_t previous = -1;
  for (int64_t row : layout.token_indices) {
    if (row <= previous || row < 0 || row >= full_token_starts.back()) {
      return Status(RET_INVALID_ARGUMENT, "Tail rows must be unique, sorted and inside the full query layout");
    }
    previous = row;
  }
  size_t selected = 0;
  for (size_t c = 0; c + 1 < full_token_starts.size(); ++c) {
    const size_t begin = selected;
    while (selected < layout.token_indices.size() && layout.token_indices[selected] < full_token_starts[c + 1]) {
      ++selected;
    }
    if (selected != begin) {
      chunks.source_chunks.push_back(c);
      chunks.token_starts.push_back(static_cast<int32_t>(selected));
    }
  }
  return Status();
}

}  // namespace ksana_llm
