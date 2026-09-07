/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include "device/device_types.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

// Model config for qwen2-moe architecture.
struct NewQwen2MoeConfig : public BaseModelConfig {
  virtual ~NewQwen2MoeConfig() {}

  // The max number of (input + output tokens)
  size_t max_token_num;

  size_t max_step_token_num;

  size_t tensor_para_size;

  uint32_t end_id;
  int max_batch_size;
  size_t block_token_num;

  // Determines if the model is a visual llm model.

  QuantConfig quant_config;

  // Determines if the model is a moe model.
  bool has_shared_experts = true;
  MoeConfig moe_config;

  // Shared expert configuration
  uint32_t shared_expert_intermediate_size;
};

}  // namespace ksana_llm