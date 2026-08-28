/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_linear/kimi_linear_config.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "utils/logger.h"

namespace ksana_llm {
namespace {

template <typename T>
T ValueOrDefault(const nlohmann::json& object, const char* key, T default_value) {
  const auto it = object.find(key);
  if (it == object.end() || it->is_null()) {
    return default_value;
  }
  return it->get<T>();
}

void ValidateStateDtype(const nlohmann::json& linear_config) {
  const std::string dtype = ValueOrDefault<std::string>(linear_config, "recurrent_state_dtype", "float32");
  if (dtype == "float32") {
    return;
  }
  KLLM_THROW(fmt::format("Kimi-Linear currently reuses the yfnjin FP32 KDA state layout; unsupported "
                         "recurrent_state_dtype: {}",
                         dtype));
}

template <typename Config>
void ParseKimiLinearBackbone(const nlohmann::json& config_json, Config& config) {
  config.head_num = config_json.at("num_attention_heads").get<uint32_t>();
  config.num_key_value_heads = config_json.at("num_key_value_heads").get<uint32_t>();
  config.hidden_units = config_json.at("hidden_size").get<uint32_t>();
  config.inter_size = config_json.at("intermediate_size").get<uint32_t>();
  config.num_layer = config_json.at("num_hidden_layers").get<uint32_t>();
  config.num_nextn_predict_layers = config_json.value("num_nextn_predict_layers", 0u);
  config.vocab_size = config_json.at("vocab_size").get<uint32_t>();
  config.layernorm_eps = config_json.value("rms_norm_eps", 1e-5f);
  config.activation_function = config_json.value("hidden_act", "silu");

  const uint32_t first_k_dense_replace = config_json.at("first_k_dense_replace").get<uint32_t>();
  const uint32_t moe_layer_freq = config_json.value("moe_layer_freq", 1u);
  KLLM_CHECK_WITH_INFO(moe_layer_freq > 0, "Kimi-Linear moe_layer_freq must be positive");
  const uint32_t num_experts = config_json.at("num_experts").get<uint32_t>();
  const uint32_t num_shared_experts = config_json.at("num_shared_experts").get<uint32_t>();
  const uint32_t moe_intermediate_size = config_json.at("moe_intermediate_size").get<uint32_t>();
  std::vector<size_t> moe_layers;
  if (num_experts > 1) {
    for (size_t layer_idx = first_k_dense_replace; layer_idx < config.num_layer; ++layer_idx) {
      if (layer_idx % moe_layer_freq == 0) {
        moe_layers.push_back(layer_idx);
      }
    }
  }
  config.is_moe = num_experts > 1 && !moe_layers.empty();
  config.has_shared_experts = num_shared_experts > 0;
  config.moe_config.num_experts = num_experts;
  config.moe_config.experts_topk = config_json.at("num_experts_per_token").get<uint32_t>();
  config.moe_config.moe_inter_size = moe_intermediate_size;
  config.moe_config.first_k_dense_replace = first_k_dense_replace;
  config.moe_config.num_expert_group = config_json.at("num_expert_group").get<uint32_t>();
  config.moe_config.expert_groups_topk = config_json.at("topk_group").get<uint32_t>();
  config.moe_config.scoring_func = config_json.value("moe_router_activation_func", "sigmoid");
  config.moe_config.topk_method = config_json.value("topk_method", "noaux_tc");
  config.moe_config.norm_topk_prob = config_json.value("moe_renormalize", true);
  config.moe_config.routed_scaling_factor = config_json.at("routed_scaling_factor").get<float>();
  config.moe_config.num_shared_experts = num_shared_experts;
  config.moe_config.shared_expert_inter_size = num_shared_experts * moe_intermediate_size;
  config.moe_config.use_e_score_correction_bias = (config.moe_config.topk_method == "noaux_tc");
  config.moe_config.use_vllm_moe = config_json.value("use_grouped_topk", true);
  config.moe_config.moe_layers = std::move(moe_layers);

  if (config_json.contains("q_lora_rank") && config_json.at("q_lora_rank").is_number()) {
    config.mla_config.q_lora_rank = config_json.at("q_lora_rank").get<uint32_t>();
  } else {
    config.mla_config.q_lora_rank = 0;
  }
  config.mla_config.kv_lora_rank = config_json.at("kv_lora_rank").get<uint32_t>();
  config.mla_config.qk_nope_head_dim = config_json.at("qk_nope_head_dim").get<uint32_t>();
  config.mla_config.qk_rope_head_dim = config_json.at("qk_rope_head_dim").get<uint32_t>();
  config.mla_config.v_head_dim = config_json.at("v_head_dim").get<uint32_t>();
  config.mla_config.mla_use_nope = config_json.value("mla_use_nope", true);
  config.mla_config.mla_use_output_gate = config_json.value("mla_use_output_gate", false);
  config.size_per_head = config.mla_config.qk_nope_head_dim + config.mla_config.qk_rope_head_dim;
  config.rotary_embedding = config.mla_config.qk_rope_head_dim;

  const nlohmann::json& linear = config_json.at("linear_attn_config");
  KLLM_CHECK_WITH_INFO(linear.at("num_heads").get<uint32_t>() == config.head_num,
                       "Kimi-Linear linear_attn_config.num_heads must equal num_attention_heads");
  auto& kimi_linear_config = config.kimi_linear_config;
  kimi_linear_config.head_dim = linear.at("head_dim").get<uint32_t>();
  kimi_linear_config.short_conv_kernel_size = linear.at("short_conv_kernel_size").get<uint32_t>();
  kimi_linear_config.use_full_rank_gate = linear.value("use_full_rank_gate", false);
  ValidateStateDtype(linear);
  if (linear.contains("gate_lower_bound") && !linear.at("gate_lower_bound").is_null()) {
    kimi_linear_config.gate_lower_bound = linear.at("gate_lower_bound").get<float>();
  }
  const std::vector<int> kda_layers = linear.at("kda_layers").get<std::vector<int>>();
  std::vector<int> full_attn_layers;
  if (linear.contains("full_attn_layers") && linear.at("full_attn_layers").is_array()) {
    full_attn_layers = linear.at("full_attn_layers").get<std::vector<int>>();
  } else {
    const std::unordered_set<int> kda_set(kda_layers.begin(), kda_layers.end());
    for (int layer = 1; layer <= static_cast<int>(config.num_layer); ++layer) {
      if (kda_set.count(layer) == 0) {
        full_attn_layers.push_back(layer);
      }
    }
  }
  std::vector<bool> seen(config.num_layer, false);
  const auto add_layers = [&](const std::vector<int>& layers, bool is_kda, const char* field) {
    for (const int one_based_layer : layers) {
      KLLM_CHECK_WITH_INFO(one_based_layer >= 1 && one_based_layer <= static_cast<int>(config.num_layer),
                           fmt::format("Kimi-Linear {} contains an out-of-range 1-based layer id", field));
      const size_t layer_idx = static_cast<size_t>(one_based_layer - 1);
      KLLM_CHECK_WITH_INFO(!seen[layer_idx],
                           fmt::format("Kimi-Linear {} contains a duplicate or overlapping layer id", field));
      seen[layer_idx] = true;
      if (is_kda) {
        kimi_linear_config.kda_layers.insert(static_cast<uint32_t>(one_based_layer));
      }
    }
  };
  add_layers(kda_layers, true, "kda_layers");
  add_layers(full_attn_layers, false, "full_attn_layers");
  KLLM_CHECK_WITH_INFO(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }),
                       "Kimi-Linear layer lists must cover every decoder layer exactly once");
  config.use_mla = !full_attn_layers.empty();
}

void FillSchedulerTopology(ModelConfig& model_config) {
  model_config.use_linear_attn = !model_config.kimi_linear_config.kda_layers.empty();
  model_config.attn_scale = 1.0f / std::sqrt(static_cast<float>(model_config.size_per_head));
  std::string layer_types(model_config.num_layer, 'F');
  for (size_t layer_idx = 0; layer_idx < model_config.num_layer; ++layer_idx) {
    if (model_config.kimi_linear_config.IsKdaLayer(static_cast<int>(layer_idx))) {
      layer_types[layer_idx] = 'L';
    }
  }
  // Preserve the existing Mamba allocator/request topology consumed by the
  // scheduler; inflight KDA state itself stays in KimiK3SharedAttentionMeta.
  model_config.model_attributes["layer_types"] = std::move(layer_types);
}

}  // namespace

void ParseKimiLinearAttributes(const nlohmann::json& config_json, ModelConfig& model_config) {
  ParseKimiLinearBackbone(config_json, model_config);
  FillSchedulerTopology(model_config);
}

void ParseKimiLinearAttributes(const nlohmann::json& config_json, KimiLinearConfig& model_config) {
  ParseKimiLinearBackbone(config_json, model_config);
}

}  // namespace ksana_llm
