/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <vector>

#include "configure/environment.h"
#include "device/device_types.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

// Model config for qwen-dense architecture.
struct QwenConfig : public BaseModelConfig {
  virtual ~QwenConfig() {}

  // The max number of (input + output tokens)
  size_t max_token_num = 0;

  size_t max_step_token_num = 0;

  size_t tensor_para_size = 0;

  uint32_t end_id = 0;
  int max_batch_size = 0;
  size_t block_token_num = 0;

  QuantConfig quant_config;

  // Determines if the model is a moe model.
  bool has_shared_experts = false;
  MoeConfig moe_config;
};

}  // namespace ksana_llm
