/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <string>

#include "configure/schedule_config_parser.h"
#include "models/base/base_model_config.h"
#include "utils/status.h"

namespace ksana_llm {

struct AttentionBuilderConfig;
void ConfigureDcuAttentionBuilder(AttentionBuilderConfig& config);
// Preserve the upstream per-request budget while covering FULL decode graph buckets.
size_t GetDcuBlockTableCapacity(const BaseModelConfig& model, const RuntimeConfig& runtime, bool standalone);

struct DcuGraphEligibility {
  bool requested = false;
  bool enabled = false;
  std::string reason;
};

// Cache-free predicate for the legacy GPT-MoE startup PIECEWISE path.
bool UsesCacheFreePrefillAttention(const RuntimeConfig& runtime);
// Model admission runs for eager and graph execution before model buffers are initialized.
Status ValidateDcuModelConfig(const BaseModelConfig& model, const RuntimeConfig& runtime, bool standalone);
Status ValidateDcuGraphConfig(const RuntimeConfig& runtime);
DcuGraphEligibility ResolveDcuGraphEligibility(const BaseModelConfig& model, const RuntimeConfig& runtime,
                                               bool standalone);

}  // namespace ksana_llm
