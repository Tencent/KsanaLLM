/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include "device/device_types.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

// Model config for hunyuan-turbo architecture.
struct HunyuanTurboConfig : public BaseModelConfig {
  HunyuanTurboConfig() {
    activation_function = "silu";  // HunyuanTurbo uses SiLU activation.
  }
  virtual ~HunyuanTurboConfig() {}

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

  // Shared expert configuration
  uint32_t shared_expert_intermediate_size = 0;

  bool load_bias = true;  // Check if load all weights bias.
  bool use_cla = false;
  bool mlp_bias = false;  // Check if use bias in mlp layer.
};

}  // namespace ksana_llm
