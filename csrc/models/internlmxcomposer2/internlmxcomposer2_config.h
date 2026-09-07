/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "configure/environment.h"
#include "device/device_types.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

struct InternlmxComposer2Config : public BaseModelConfig {
  InternlmxComposer2Config() {
    is_visual = true;  // InternlmxComposer2 is a visual model.
  }
  virtual ~InternlmxComposer2Config() {}

  size_t max_token_num;

  size_t max_step_token_num;

  size_t tensor_para_size;

  uint32_t end_id;
  int max_batch_size;
  size_t block_token_num;

  QuantConfig quant_config;

  bool use_interleaved_qkv = true;

  bool has_plora = true;
};

}  // namespace ksana_llm
