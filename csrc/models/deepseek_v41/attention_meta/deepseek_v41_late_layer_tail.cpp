/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"

#include "utils/logger.h"

namespace ksana_llm {

Status BuildLateLayerTailLayout(const std::vector<ForwardRequest>& reqs, size_t window,
                                LateLayerTailLayout& layout) {
  layout.Clear();
  if (window == 0) {
    return Status(RET_INVALID_ARGUMENT, "BuildLateLayerTailLayout requires a non-zero sliding window");
  }

  int64_t base = 0;
  for (const ForwardRequest& req : reqs) {
    const int64_t extend_len = static_cast<int64_t>(req.GetInputIdsLength());
    const int64_t tail_len = extend_len < static_cast<int64_t>(window) ? extend_len : static_cast<int64_t>(window);
    const int64_t tail_start = extend_len - tail_len;

    layout.tail_lens.push_back(static_cast<int32_t>(tail_len));
    layout.tail_starts.push_back(static_cast<int32_t>(tail_start));
    for (int64_t row = base + tail_start; row < base + extend_len; ++row) {
      layout.token_indices.push_back(row);
    }
    base += extend_len;
  }
  layout.total_tail_tokens = layout.token_indices.size();

  KLLM_LOG_DEBUG << "deepseek_v41 late-layer tail: " << reqs.size() << " request(s), window=" << window
                 << ", tail tokens=" << layout.total_tail_tokens;
  return Status();
}

}  // namespace ksana_llm
