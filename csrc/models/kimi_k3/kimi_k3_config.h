/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/model_config.h"
#include "models/kimi_linear/kimi_linear_config.h"
#include "nlohmann/json.hpp"
#include "utils/logger.h"

namespace ksana_llm {

inline void ParseKimiK3ExtraAttributes(const nlohmann::json& config_json, ModelConfig& model_config) {
  model_config.situ_beta = config_json.value("activation_situ_beta", 4.0f);
  model_config.situ_linear_beta = config_json.value("activation_situ_linear_beta", 25.0f);
  model_config.moe_config.routed_expert_hidden_size = config_json.value("routed_expert_hidden_size", 3584);
  model_config.moe_config.latent_moe_use_norm = config_json.value("latent_moe_use_norm", true);
  model_config.attn_res_config.attn_res_block_size = config_json.value("attn_res_block_size", 0u);
  KLLM_CHECK_WITH_INFO(model_config.kimi_linear_config.head_dim == model_config.mla_config.v_head_dim,
                       "linear_attn_config.head_dim must equal v_head_dim");
}

// Parse Kimi-K3 LLM backbone attributes. `config_json` must already be the
// text_config sub-object (model_type "kimi_linear").
inline void PrepareKimiK3Attributes(const nlohmann::json& config_json, ModelConfig& model_config) {
  PrepareCommonModelAttributes(config_json, model_config);
  ParseKimiLinearAttributes(config_json, model_config);
  ParseKimiK3ExtraAttributes(config_json, model_config);
  model_config.type = "kimi_k3";
}

struct KimiK3Config : public KimiLinearConfig {
  ~KimiK3Config() override = default;

  float activation_situ_beta = 0.0f;
  float activation_situ_linear_beta = 0.0f;
  AttnResConfig attn_res_config;
};

}  // namespace ksana_llm
