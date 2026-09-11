/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/glm5_next/glm5_next_config.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "utils/logger.h"

namespace ksana_llm {
namespace {

template <typename Config>
void ParseGlm5NextBackbone(const nlohmann::json& config_json, Config& config) {
  // Common backbone fields.
  config.head_num = config_json.at("num_attention_heads").get<uint32_t>();
  config.num_key_value_heads = config_json.at("num_key_value_heads").get<uint32_t>();
  config.hidden_units = config_json.at("hidden_size").get<uint32_t>();
  config.inter_size = config_json.at("intermediate_size").get<uint32_t>();
  config.num_layer = config_json.at("num_hidden_layers").get<uint32_t>();
  config.num_nextn_predict_layers = config_json.value("num_nextn_predict_layers", 0u);
  config.vocab_size = config_json.at("vocab_size").get<uint32_t>();
  config.layernorm_eps = config_json.value("rms_norm_eps", 1e-5f);
  config.activation_function = config_json.value("hidden_act", "silu");
  config.swiglu_limit = config_json.value("swiglu_limit", 0.0f);

  // MoE: GLM-5-next uses the DeepSeek field names (n_routed_experts, ...).
  const uint32_t num_experts = config_json.at("n_routed_experts").get<uint32_t>();
  const uint32_t num_shared_experts = config_json.at("n_shared_experts").get<uint32_t>();
  const uint32_t moe_intermediate_size = config_json.at("moe_intermediate_size").get<uint32_t>();
  const uint32_t first_k_dense_replace = config_json.at("first_k_dense_replace").get<uint32_t>();
  std::vector<size_t> moe_layers;
  if (num_experts > 1) {
    for (size_t layer_idx = first_k_dense_replace; layer_idx < config.num_layer; ++layer_idx) {
      moe_layers.push_back(layer_idx);
    }
  }
  config.has_shared_experts = num_shared_experts > 0;
  KLLM_CHECK_WITH_INFO(num_shared_experts > 0 || first_k_dense_replace >= config.num_layer,
                       fmt::format("GLM-5-next requires n_shared_experts > 0 when MoE layers are present, got {} "
                                   "(first_k_dense_replace={}, num_hidden_layers={})",
                                   num_shared_experts, first_k_dense_replace, config.num_layer));
  config.moe_config.num_experts = num_experts;
  config.moe_config.experts_topk = config_json.at("num_experts_per_tok").get<uint32_t>();
  config.moe_config.moe_inter_size = moe_intermediate_size;
  config.moe_config.first_k_dense_replace = first_k_dense_replace;
  config.moe_config.num_expert_group = config_json.value("n_group", 1u);
  config.moe_config.expert_groups_topk = config_json.value("topk_group", 1u);
  config.moe_config.scoring_func = config_json.value("scoring_func", "sigmoid");
  config.moe_config.topk_method = config_json.value("topk_method", "noaux_tc");
  config.moe_config.norm_topk_prob = config_json.value("norm_topk_prob", true);
  config.moe_config.routed_scaling_factor = config_json.at("routed_scaling_factor").get<float>();
  config.moe_config.num_shared_experts = num_shared_experts;
  config.moe_config.shared_expert_inter_size = num_shared_experts * moe_intermediate_size;
  config.moe_config.use_e_score_correction_bias = (config.moe_config.topk_method == "noaux_tc");
  config.moe_config.use_vllm_moe = true;
  config.moe_config.moe_layers = std::move(moe_layers);
  if (!config.moe_config.moe_layers.empty()) {
    config.moe = &config.moe_config;
  }

  // MLA: GLM-5-next is a pure-nope variant, qk_rope_head_dim is 0.
  config.mla_config.q_lora_rank = config_json.at("q_lora_rank").get<uint32_t>();
  config.mla_config.kv_lora_rank = config_json.at("kv_lora_rank").get<uint32_t>();
  config.mla_config.qk_nope_head_dim = config_json.at("qk_nope_head_dim").get<uint32_t>();
  config.mla_config.qk_rope_head_dim = config_json.at("qk_rope_head_dim").get<uint32_t>();
  config.mla_config.v_head_dim = config_json.at("v_head_dim").get<uint32_t>();
  config.mla_config.mla_use_nope = config_json.value("mla_use_nope", true);
  config.mla_config.mla_use_output_gate = config_json.value("mla_use_output_gate", false);
  config.size_per_head = config.mla_config.qk_nope_head_dim + config.mla_config.qk_rope_head_dim;
  config.rotary_embedding = config.mla_config.qk_rope_head_dim;
  KLLM_CHECK_WITH_INFO(config_json.at("qk_head_dim").get<uint32_t>() == config.size_per_head,
                       "GLM-5-next qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim");
  if (config.mla_config.mla_use_nope) {
    KLLM_CHECK_WITH_INFO(config.mla_config.qk_rope_head_dim == 0,
                         fmt::format("GLM-5-next mla_use_nope requires qk_rope_head_dim == 0, got {}",
                                     config.mla_config.qk_rope_head_dim));
  }

  // KDA linear attention layers. Same linear_attn_config field names as
  // Kimi-Linear, but the layer ids are 0-based (Kimi-Linear uses 1-based).
  // Shift by one on insert: KimiLinearAttnConfig::IsKdaLayer looks up
  // layer_idx + 1.
  const nlohmann::json& linear = config_json.at("linear_attn_config");
  KLLM_CHECK_WITH_INFO(linear.at("num_heads").get<uint32_t>() == config.head_num,
                       "GLM-5-next linear_attn_config.num_heads must equal num_attention_heads");
  auto& kimi_linear_config = config.kimi_linear_config;
  kimi_linear_config.head_dim = linear.at("head_dim").get<uint32_t>();
  kimi_linear_config.short_conv_kernel_size = linear.at("short_conv_kernel_size").get<uint32_t>();
  kimi_linear_config.use_full_rank_gate = linear.value("use_full_rank_gate", false);
  if (linear.contains("gate_lower_bound") && !linear.at("gate_lower_bound").is_null()) {
    kimi_linear_config.gate_lower_bound = linear.at("gate_lower_bound").get<float>();
  }
  const std::vector<int> kda_layers = linear.at("kda_layers").get<std::vector<int>>();
  std::vector<int> full_attn_layers;
  if (linear.contains("full_attn_layers") && linear.at("full_attn_layers").is_array()) {
    full_attn_layers = linear.at("full_attn_layers").get<std::vector<int>>();
  } else {
    const std::unordered_set<int> kda_set(kda_layers.begin(), kda_layers.end());
    for (int layer = 0; layer < static_cast<int>(config.num_layer); ++layer) {
      if (kda_set.count(layer) == 0) {
        full_attn_layers.push_back(layer);
      }
    }
  }
  std::vector<bool> seen(config.num_layer, false);
  const auto add_layers = [&](const std::vector<int>& layers, bool is_kda, const char* field) {
    for (const int zero_based_layer : layers) {
      KLLM_CHECK_WITH_INFO(zero_based_layer >= 0 && zero_based_layer < static_cast<int>(config.num_layer),
                           fmt::format("GLM-5-next {} contains an out-of-range 0-based layer id", field));
      const size_t layer_idx = static_cast<size_t>(zero_based_layer);
      KLLM_CHECK_WITH_INFO(!seen[layer_idx],
                           fmt::format("GLM-5-next {} contains a duplicate or overlapping layer id", field));
      seen[layer_idx] = true;
      if (is_kda) {
        kimi_linear_config.kda_layers.insert(static_cast<uint32_t>(zero_based_layer + 1));
      }
    }
  };
  add_layers(kda_layers, true, "kda_layers");
  add_layers(full_attn_layers, false, "full_attn_layers");
  KLLM_CHECK_WITH_INFO(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }),
                       "GLM-5-next layer lists must cover every decoder layer exactly once");
  if (!full_attn_layers.empty()) {
    config.mla = &config.mla_config;
  }
  config.kimi_linear = &config.kimi_linear_config;
  // Hybrid linear-attn models use the mamba-state cache layout.
  config.use_linear_attn = !kimi_linear_config.kda_layers.empty();

  // DSA indexer with k-pool compression on the sparse-attention layers.
  config.dsa = &config.dsa_config;
  config.dsa_config.index_head_dim = config_json.value("index_head_dim", 128u);
  config.dsa_config.index_n_heads = config_json.value("index_n_heads", 32u);
  config.dsa_config.index_topk = config_json.value("index_topk", 2048u);
  config.dsa_config.indexer_rope_interleave = config_json.value("indexer_rope_interleave", true);
  config.dsa_config.index_share_for_mtp_iteration = config_json.value("index_share_for_mtp_iteration", true);
  config.dsa_config.index_kpool = config_json.value("index_kpool", 1u);
  KLLM_CHECK_WITH_INFO(config.dsa_config.index_kpool > 1, "GLM-5-next requires index_kpool to be greater than 1");
  KLLM_CHECK_WITH_INFO(config_json.value("index_kpool_always_select_tail", true),
                       "GLM-5-next requires index_kpool_always_select_tail to be true");
  KLLM_CHECK_WITH_INFO(config_json.value("index_kpool_compress", true),
                       "GLM-5-next requires index_kpool_compress to be true");

  // Hyper-connections (mHC).
  KLLM_CHECK_WITH_INFO(config_json.value("mhc", true),
                       "GLM-5-next requires hyper-connections: config must set \"mhc\": true");
  config.mhc_config.hc_mult = config_json.value("hc_mult", 4u);
  config.mhc_config.hc_sinkhorn_iters = config_json.value("hc_sinkhorn_iters", 20u);
  config.mhc_config.hc_eps = config_json.value("hc_eps", 1e-6f);
  config.mhc = &config.mhc_config;
}

}  // namespace

void ParseGlm5NextAttributes(const nlohmann::json& config_json, Glm5NextConfig& model_config) {
  ParseGlm5NextBackbone(config_json, model_config);
}

}  // namespace ksana_llm
