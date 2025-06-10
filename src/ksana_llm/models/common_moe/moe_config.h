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
  model_config.use_cla = config_json.value("use_cla", false);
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

template <typename T>
inline T extractPossiblyRepeatedArray(const nlohmann::json &config_json, const std::string &key, T default_value) {
  // This function extracts a value from a JSON object, which may be an array or a single value.
  if (!config_json.contains(key)) {
    return default_value;
  }
  if (config_json[key].is_array()) {
    auto values = config_json[key].get<std::vector<T>>();
    if (values.empty()) {
      return default_value;
    }
    bool all_same = std::adjacent_find(values.begin(), values.end(), std::not_equal_to<>()) == values.end();
    if (!all_same) {
      // TODO(ethanyczeng): if values are not same, we need to do other operation.
      KLLM_LOG_WARNING << "Found different values in " << key << ", using first value: " << values[0];
    }
    return values[0];
  }
  return config_json.value(key, default_value);
}

inline void PrepareHunyuanTurboAttributes(const nlohmann::json &config_json, ModelConfig &model_config) {
  // TODO(ethanyczeng): 还需要根据HunYuanTurbo中的模型结构进行进一步的适配
  PrepareCommonModelAttributes(config_json, model_config);
  model_config.moe_config.num_experts = config_json.value("num_experts", 1);
  // Handle possibly array-based values with single value check
  model_config.moe_config.experts_topk = extractPossiblyRepeatedArray(config_json, "moe_topk", 0);
  model_config.moe_config.num_shared_experts = extractPossiblyRepeatedArray(config_json, "num_shared_expert", 0);

  // For arrays that might contain different values but you still need just one representative value
  int moe_inter_size = extractPossiblyRepeatedArray(config_json, "moe_intermediate_size", model_config.inter_size);
  model_config.moe_config.moe_inter_size = moe_inter_size;

  if (model_config.moe_config.num_experts > 1 && config_json["moe_topk"].is_number()) {
    model_config.is_moe = true;
    model_config.moe_config.moe_inter_size = model_config.inter_size;
    model_config.moe_config.experts_topk = config_json.value("moe_topk", 1);
  } else if (model_config.moe_config.num_experts == 1) {
    model_config.is_moe = false;
  }
  // model_config.moe_config.num_shared_experts = config_json.value("num_shared_expert", 0);
  KLLM_LOG_DEBUG << fmt::format("num_shared_expert: {}", model_config.moe_config.num_shared_experts);
  if (model_config.moe_config.num_shared_experts > 0 && config_json["num_shared_expert"].is_number()) {
    model_config.has_shared_experts = true;
    model_config.moe_config.shared_expert_inter_size = model_config.inter_size;
  }
  model_config.cla_share_factor = config_json.value("cla_share_factor", 0);
  if (model_config.is_moe && model_config.cla_share_factor != 0)
    model_config.load_bias =
        false;  // The current Hunyuan-large model has saved the bias weights, but does not utilize any bias weights
                // during inference. We will continue to monitor this aspect in the future.
  model_config.use_qk_norm = config_json.value("use_qk_norm", true);
  model_config.mlp_bias = config_json.value("mlp_bias", false);
  model_config.use_cla = config_json.value("use_cla", false);
  KLLM_LOG_INFO << fmt::format("using moe model, num_experts: {}", model_config.moe_config.num_experts);
}

}  // namespace ksana_llm