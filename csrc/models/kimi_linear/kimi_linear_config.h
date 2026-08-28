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

void ParseKimiLinearAttributes(const nlohmann::json& config_json, ModelConfig& model_config);
void ParseKimiLinearAttributes(const nlohmann::json& config_json, KimiLinearConfig& model_config);

// Scheduler ModelConfig path. Same backbone parse as KimiLinearConfigParser.
inline void PrepareKimiLinearAttributes(const nlohmann::json& config_json, ModelConfig& model_config) {
  // Kimi uses the common field names for its dense and token attributes. The
  // DeepSeek helper reads different MoE keys, so using it here would silently
  // create a second, conflicting interpretation before Kimi overwrites it.
  PrepareCommonModelAttributes(config_json, model_config);
  ParseKimiLinearAttributes(config_json, model_config);
  model_config.type = "kimi_linear";
}

}  // namespace ksana_llm
