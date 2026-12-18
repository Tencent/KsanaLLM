/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <vector>

#include "configure/environment.h"
#include "device/device_types.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

// Model config for ChatGLM architecture.
struct ChatglmModelConfig : public BaseModelConfig {
  virtual ~ChatglmModelConfig() {}

  // The max number of (input + output tokens)
  size_t max_token_num;

  size_t max_step_token_num;

  size_t tensor_para_size;
  int max_batch_size;
  size_t block_token_num;

  // Determines if the model is a visual llm model.

  QuantConfig quant_config;
};

}  // namespace ksana_llm
