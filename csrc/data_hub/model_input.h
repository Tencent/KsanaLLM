/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <unordered_map>

#include "data_hub/schedule_output.h"
#include "runtime/model_instance.h"

namespace ksana_llm {

class NewModelInput {
 public:
  // The default batch_id, should remote later.
  int multi_batch_id = 0;

  // The schedule output.
  std::shared_ptr<ScheduleOutput> schedule_output;

  std::unordered_map<InferStage, std::vector<ForwardRequest>> grouped_reqs;

 private:
};

}  // namespace ksana_llm
