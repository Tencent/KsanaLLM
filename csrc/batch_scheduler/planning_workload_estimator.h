/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <memory>

#include "runtime/infer_request.h"

namespace ksana_llm {

// How many cached tokens may enter the radix tree when KDA snapshots are on.
// A snapshot is the state at a step that ends on a block boundary, and the prefill
// step is cut back to that boundary (see ContinuousBatchingStrategy), so the last
// block boundary of the request is the last position that has a state. split_fuse
// only decides the launch shape; it must not decide the cache granularity.
inline size_t LinearAttnShareableTokens(size_t kv_cached, size_t block_token_num, bool snapshot_enabled) {
  if (!snapshot_enabled || block_token_num == 0) {
    return kv_cached;
  }
  return (kv_cached / block_token_num) * block_token_num;
}

// Estimate planning workload for the inflight task and set planning workload from remaining workload.
// max_draft_token_num: the maximum number of draft tokens, derived from SpecSchedulingInfo::workload_multiplier.
inline void EstimateRequestPlanningWorkload(const std::shared_ptr<InferRequest>& req, size_t max_draft_token_num) {
  if (req->HasInflightTask()) {
    if (req->IsSplitPrefillStep()) {
      req->SetInflightTaskGenResultEstimation(0, 0);
    } else {
      req->SetInflightTaskGenResultEstimation(kStepGenerateTokenNum, max_draft_token_num);
    }
  }
  req->SetPlanningWorkload(req->GetRemainingWorkload());
}

}  // namespace ksana_llm
