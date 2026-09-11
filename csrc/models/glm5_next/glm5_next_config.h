/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/kimi_linear/kimi_linear_config.h"

namespace ksana_llm {

// GLM-5-next text backbone: DeepSeek-style MoE + pure-nope MLA + hybrid
// KDA / DSA-kPool layers + hyper-connections (mHC).
// The KDA geometry reuses KimiLinearAttnConfig;
// the MLA/MoE/DSA fields come from DeepSeekV3Config through KimiLinearConfig.
struct Glm5NextConfig : public KimiLinearConfig {
  ~Glm5NextConfig() override = default;

  MhcConfig mhc_config;
};

void ParseGlm5NextAttributes(const nlohmann::json& config_json, Glm5NextConfig& model_config);

}  // namespace ksana_llm
