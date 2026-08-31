/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <vector>

#include "configure/model_config.h"
#include "device/device_types.h"
#include "models/base/base_model_config.h"
#include "models/qwen3_5/qwen3_5_config.h"

namespace ksana_llm {

// Qwen3.5-MoE/3.6-MoE 配置：继承 Qwen3_5Config 的 GDN/FA 主干，追加 MoE FFN 参数。
struct Qwen3_5MoeConfig : public Qwen3_5Config {
  virtual ~Qwen3_5MoeConfig() {}

  // MoE 覆盖项（解析期设置；is_moe/has_shared_experts 由 PrepareQwen3_5MoeAttributes 置位）。
};

}  // namespace ksana_llm
