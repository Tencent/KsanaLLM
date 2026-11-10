/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>

#include "utils/request.h"

namespace ksana_llm {

// Startup captures LayerForward, so one final-logits row per synthetic
// sequence is sufficient even when its input covers a larger token bucket.
inline TargetDescribe MakeGraphStartupCaptureRequestTarget() {
  TargetDescribe target;
  target.cutoff_layer.clear();
  target.slice_pos = {{0, 0}};
  target.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  return target;
}

// Graph capture covers transformer LayerForward only. A final-logits target is
// therefore safe when it cannot alter layer count/control flow; LM head,
// reduction, and D2H response handling remain outside the graph.
inline bool IsGraphCompatibleRequestTarget(
    const std::shared_ptr<const std::unordered_map<std::string, TargetDescribe>>& request_target) {
  if (request_target == nullptr || request_target->empty()) return true;
  if (request_target->size() != 1) return false;

  const auto logits_it = request_target->find("logits");
  if (logits_it == request_target->end()) return false;
  const TargetDescribe& target = logits_it->second;
  if (!target.cutoff_layer.empty() || !target.token_id.empty() || target.slice_pos.empty() ||
      target.input_top_logprobs_num != 0) {
    return false;
  }
  return target.token_reduce_mode == TokenReduceMode::GATHER_ALL ||
         target.token_reduce_mode == TokenReduceMode::GATHER_TOKEN_ID;
}

}  // namespace ksana_llm
