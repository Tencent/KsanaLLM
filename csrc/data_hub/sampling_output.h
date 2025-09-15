/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "data_hub/schedule_output.h"
#include "runtime/sampling_request.h"

namespace ksana_llm {

class SamplingOutput {
 public:
  // The default batch_id, should remote later.
  int multi_batch_id = 0;

  // The schedule output.
  std::shared_ptr<ScheduleOutput> schedule_output;

  // The sampling request.
  std::vector<SamplingRequest> sampling_reqs;

  // The sampling result.
  std::unordered_map<int64_t, std::vector<int>> sampling_result;
};

}  // namespace ksana_llm
