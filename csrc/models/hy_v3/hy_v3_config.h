/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include "device/device_types.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

// Model config for HunYuan V3 (hy_v3 / HYV3ForCausalLM).
//
// hy_v3 is architecturally a superset of Qwen3-MoE's attention (standard GQA
// with pre-RoPE QK-Norm, no QKV bias) combined with DeepSeek-V3 style MoE gating
// (sigmoid scoring + aux-loss-free expert bias + a single shared expert + a
// first_k_dense prefix). It uses standard GQA attention, NOT MLA, so this config
// inherits directly from BaseModelConfig (like Qwen3MoeConfig / Glm4MoeConfig).
struct HyV3Config : public BaseModelConfig {
  virtual ~HyV3Config() {}

  // Quantization value member (bound to BaseModelConfig::quant).
  QuantConfig quant_config;

  // MoE value member (bound to BaseModelConfig::moe).
  MoeConfig moe_config;

  // hy_v3 is always a MoE model with a single shared expert.
  bool has_shared_experts = true;

  // Shared expert intermediate size = num_shared_experts * expert_hidden_dim.
  uint32_t shared_expert_intermediate_size = 0;
};

}  // namespace ksana_llm
