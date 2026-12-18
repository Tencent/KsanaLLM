/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include "device/device_types.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

// Model config for mixtral architecture.
struct MixtralConfig : public BaseModelConfig {
  MixtralConfig() {
    activation_function = "silu";  // Mixtral uses SiLU activation.
  }
  virtual ~MixtralConfig() {}

  // The max number of (input + output tokens)
  size_t max_token_num;

  size_t max_step_token_num;

  size_t tensor_para_size;

  uint32_t end_id;
  int max_batch_size;
  size_t block_token_num;

  QuantConfig quant_config;

  // Determines if the model is a moe model.
  bool has_shared_experts = false;
  MoeConfig moe_config;

  float initializer_range = 0.02f;  // Currently not used for inference
};

}  // namespace ksana_llm
