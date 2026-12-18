/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "runtime/cost_table.h"

namespace ksana_llm {

class ExecutorInferRequest;
class Tensor;

class DraftPruner {
 public:
  // Maximize (B + sum(admitted survival probabilities)) / measured step time.
  // Equal scores favor earlier positions, then earlier requests; all results
  // are prefixes. An incomplete cost curve leaves drafts unchanged.
  // The caller supplies batch_size * draft_num scores.
  static std::vector<size_t> ComputeKeptPrefixes(size_t batch_size, size_t draft_num, const std::vector<float>& scores,
                                                 const CostTable& costs);

  // Match the uniform verification shapes measured by the startup cost profiler.
  static std::vector<size_t> ComputeUniformKeptPrefixes(size_t batch_size, size_t draft_num,
                                                       const std::vector<float>& scores, const CostTable& costs);

  static void PruneDraftsOnly(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs, const Tensor& scores,
                              const CostTable& costs);
};

}  // namespace ksana_llm
