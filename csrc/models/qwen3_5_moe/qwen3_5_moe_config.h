/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <vector>

#include "device/device_types.h"
#include "models/base/base_model_config.h"
#include "models/qwen3_5/qwen3_5_config.h"

namespace ksana_llm {

// Qwen3.5-MoE/3.6-MoE 配置：继承 Qwen3_5Config 的 GDN/FA 主干，追加 MoE FFN 参数。
struct Qwen3_5MoeConfig : public Qwen3_5Config {
  virtual ~Qwen3_5MoeConfig() {}

  // MoE value member (moe_config) is inherited from QwenConfig; re-declaring it here
  // would shadow QwenConfig::moe_config and split the value the parser writes from the
  // value the weight loader reads (via dynamic_pointer_cast<Qwen3_5Config>).
};

}  // namespace ksana_llm
