/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/common/common_config.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/logger.h"
#include "nlohmann/json.hpp"

namespace ksana_llm {

// The moe experts norm mode.
enum class MoeScaleNormMode { NO_NORM = 0, RE_NORM = 1 };

inline void PrepareQwenMoeAttributes(const nlohmann::json &config_json, ModelConfig &model_config) {
  PrepareCommonModelAttributes(config_json, model_config);
  model_config.moe_config.num_experts = config_json.value("num_experts", 1);
  if (model_config.moe_config.num_experts > 1) {
    model_config.is_moe = true;
    model_config.moe_config.moe_inter_size =
        config_json.value("moe_intermediate_size", model_config.moe_config.moe_inter_size);
    if (config_json.contains("shared_expert_intermediate_size")) {
      model_config.has_shared_experts = true;
      model_config.moe_config.shared_expert_inter_size = config_json.value("shared_expert_intermediate_size", 20480);
    }
    model_config.moe_config.experts_topk = config_json.value("num_experts_per_tok", 2);
    model_config.moe_config.norm_topk_prob = config_json.value("norm_topk_prob", false);
    KLLM_LOG_INFO << fmt::format("Using moe model, num_experts: {}, num_shared_experts: {}, experts_topk: {}",
                                 model_config.moe_config.num_experts, model_config.moe_config.num_shared_experts,
                                 model_config.moe_config.experts_topk);
  }
}

inline void PrepareMixtralAttributes(const nlohmann::json &config_json, ModelConfig &model_config) {
  PrepareCommonModelAttributes(config_json, model_config);
  model_config.moe_config.num_experts = config_json.value("num_local_experts", 1);
  if (model_config.moe_config.num_experts > 1) {
    model_config.is_moe = true;
    model_config.has_shared_experts = false;
    model_config.moe_config.moe_inter_size = model_config.inter_size;  //  for mixtral model
    model_config.moe_config.experts_topk = config_json.value("num_experts_per_tok", 2);
    KLLM_LOG_INFO << fmt::format("Using moe model, num_experts: {}, experts_topk: {}",
                                 model_config.moe_config.num_experts, model_config.moe_config.experts_topk);
  }
}

inline void PrepareHunyuanLargeAttributes(const nlohmann::json &config_json, ModelConfig &model_config) {
  PrepareCommonModelAttributes(config_json, model_config);
  model_config.moe_config.num_experts = config_json.value("num_experts", 1);
  if (model_config.moe_config.num_experts > 1) {
    model_config.is_moe = true;
    model_config.moe_config.moe_inter_size = model_config.inter_size;
    model_config.moe_config.experts_topk = config_json.value("moe_topk", 1);
  }
  model_config.moe_config.num_shared_experts = config_json.value("num_shared_expert", 0);
  if (model_config.moe_config.num_shared_experts > 0) {
    model_config.has_shared_experts = true;
    model_config.moe_config.shared_expert_inter_size = model_config.inter_size;
  }
  model_config.cla_share_factor = config_json.value("cla_share_factor", 0);
  if (model_config.is_moe && model_config.cla_share_factor != 0)
    model_config.load_bias =
        false;  // The current Hunyuan-large model has saved the bias weights, but does not utilize any bias weights
                // during inference. We will continue to monitor this aspect in the future.
  model_config.use_qk_norm = config_json.value("use_qk_norm", true);
  KLLM_LOG_INFO << fmt::format(
      "Using moe model, num_experts: {}, num_shared_experts: {}, experts_topk: {}, cla_share_factor: {}, use_qk_norm: "
      "{}, load_bias: {}",
      model_config.moe_config.num_experts, model_config.moe_config.num_shared_experts,
      model_config.moe_config.experts_topk, model_config.cla_share_factor, model_config.use_qk_norm,
      model_config.load_bias);
}

}  // namespace ksana_llm