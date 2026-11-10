/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <string>

#include "configure/schedule_config_parser.h"
#include "models/base/base_model_config.h"
#include "utils/status.h"

namespace ksana_llm {

struct DcuGraphEligibility {
  bool requested = false;
  bool enabled = false;
  std::string reason;
};

// Graph eligibility does not change general model dispatch or layer support.
// Both the model adapter and startup use this same cache-free PIECEWISE contract.
bool UsesCacheFreePrefillAttention(const RuntimeConfig& runtime);
Status ValidateDcuGraphConfig(const RuntimeConfig& runtime);
DcuGraphEligibility ResolveDcuGraphEligibility(const BaseModelConfig& model, const RuntimeConfig& runtime,
                                               bool standalone);

}  // namespace ksana_llm
