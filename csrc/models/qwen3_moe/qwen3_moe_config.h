/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include "device/device_types.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

// Model config for qwen3-moe architecture.
struct Qwen3MoeConfig : public BaseModelConfig {
  virtual ~Qwen3MoeConfig() {}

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
  bool has_shared_experts = false;
  MoeConfig moe_config;

  // EAGLE3 draft shipped under <model_dir>/draft_model; discovery runs unconditionally so
  // `eagle3_step_num > 0` can bind `eagle3`, and the schedule parser resolves target-dependent geometry.
  Eagle3DraftConfig eagle3_config;

  Eagle3DraftConfig* MutableEagle3DraftConfig() override { return &eagle3_config; }
};

}  // namespace ksana_llm