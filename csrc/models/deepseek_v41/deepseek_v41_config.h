/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/deepseek_v4/deepseek_v4_config.h"

namespace ksana_llm {

struct DeepSeekV41Config : public DeepSeekV4Config {
  virtual ~DeepSeekV41Config() {}

  EngramConfig engram_config;
  Dsv41AttnConfig dsv41_attn_config;
  int32_t image_token_id{-1};
  bool vision_enabled{false};
};

}  // namespace ksana_llm
