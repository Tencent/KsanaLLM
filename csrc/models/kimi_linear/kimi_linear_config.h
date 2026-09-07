/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <vector>

#include "models/deepseek_v3/deepseek_v3_config.h"

namespace ksana_llm {

struct KimiLinearConfig : public DeepSeekV3Config {
  ~KimiLinearConfig() override = default;

  KimiLinearAttnConfig kimi_linear_config;
};

void ParseKimiLinearAttributes(const nlohmann::json& config_json, KimiLinearConfig& model_config);

}  // namespace ksana_llm
