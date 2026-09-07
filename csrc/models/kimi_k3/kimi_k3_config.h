/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <vector>

#include "models/base/base_model_config.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "models/kimi_linear/kimi_linear_config.h"
#include "nlohmann/json.hpp"
#include "utils/logger.h"

namespace ksana_llm {

struct KimiK3Config : public KimiLinearConfig {
  ~KimiK3Config() override = default;

  float activation_situ_beta = 0.0f;
  float activation_situ_linear_beta = 0.0f;
  AttnResConfig attn_res_config;
};

}  // namespace ksana_llm
