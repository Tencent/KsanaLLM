/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "device/device_types.h"
#include "models/base/base_model_config.h"
#include "nlohmann/json.hpp"

namespace ksana_llm {

// Model config for gpt_moe architecture.
struct GptMoeConfig : public BaseModelConfig {
  GptMoeConfig() {
    tie_word_embeddings = true;    // GptMoe ties input/output embeddings.
    activation_function = "gelu";  // GptMoe uses GELU activation.
  }
  virtual ~GptMoeConfig() = default;

  MoeConfig moe_config;
  QuantConfig quant_config;
};

}  // namespace ksana_llm
