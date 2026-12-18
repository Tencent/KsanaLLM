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

struct Internlm2Config : public BaseModelConfig {
  Internlm2Config() {
    // InternLM2 uses SiLU, overriding the BaseModelConfig default "swiglu".
    activation_function = "silu";
  }
  virtual ~Internlm2Config() {}

  size_t max_token_num;

  size_t max_step_token_num;

  size_t tensor_para_size;

  uint32_t end_id;
  int max_batch_size;
  size_t block_token_num;

  QuantConfig quant_config;

  bool use_interleaved_qkv = true;
};

}  // namespace ksana_llm
