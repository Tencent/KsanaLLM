/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "configure/model_config.h"
#include "models/common/common_config.h"
#include "models/qwen/qwen_config.h"
#include "nlohmann/json.hpp"
#include "utils/logger.h"

namespace ksana_llm {

// Qwen3.5/3.6 共用配置（Qwen3.6 仅后训练不同），text_config 已由 pytorch parser 展平。
// 混合层调度表（layer_types）由 ModelConfig::gdn 持有（PrepareQwen3_5Attributes），
// 此处不再重复解析；消费方见 model_config.h 的 GdnConfig::IsFullAttentionLayer。
struct Qwen3_5Config : public QwenConfig {
  virtual ~Qwen3_5Config() {}

  // ---- Qwen3.5 / Qwen3.6 specific ----

  // FA 层额外参数。
  // 参与 RoPE 的 head_dim 比例（Qwen3.6 为 0.25，即前 25% 维）。
  float partial_rotary_factor = 0.25f;
  // attn_output_gate=true 时输出乘 output_gate_type(gate_proj(x))；Qwen3.6 为 "swish"。
  bool attn_output_gate = true;
  std::string output_gate_type{"swish"};
  // MRoPE（多模态旋转位置编码）配置。
  bool mrope_interleaved = true;
  std::vector<int> mrope_section;  // 例如 {11, 11, 10}

  // DeltaNet（linear attention）层参数。
  uint32_t linear_num_key_heads = 16;
  uint32_t linear_num_value_heads = 48;
  uint32_t linear_key_head_dim = 128;
  uint32_t linear_value_head_dim = 128;
  uint32_t linear_conv_kernel_dim = 4;
  // 循环 SSM state 的 dtype：Qwen3.6 强制 FP32（即使激活是 BF16/FP16）。
  std::string mamba_ssm_dtype{"float32"};

  // MTP 头层数（HF 键名 mtp_num_hidden_layers，框架统一命名）；dense loader 将
  // mtp.layers.0.* 重映射为 model.layers.{num_layer}.* 作为普通 FA 层加载。
  uint32_t num_nextn_predict_layers = 0;
};

// Qwen3.5/3.6 混合主干属性：把逐层注意力类型 + DeltaNet 头维度写入
// ModelConfig::gdn，供 Qwen3_5Model::CreateLayers 读取。
inline void PrepareQwen3_5Attributes(const nlohmann::json &config_json, ModelConfig &model_config) {
  // is_visual 在 text_config 展平前已从外层 vision_config 判定（model_config_parser.cpp），
  // PrepareCommonModelAttributes 用 "visual" key 判定会重置，此处恢复。
  const bool has_vision = model_config.is_visual;
  PrepareCommonModelAttributes(config_json, model_config);
  model_config.is_visual = has_vision;
  model_config.is_quant = config_json.contains("quantization_config");

  // Qwen3.5 的字段名是 mtp_num_hidden_layers（框架统一用 num_nextn_predict_layers 门控）。
  model_config.num_nextn_predict_layers = config_json.value("mtp_num_hidden_layers", 0u);

  // DeltaNet 头维度。默认值取最大配置（27B）保证安全超分配。
  GdnConfig& gdn = model_config.gdn;
  gdn.num_key_heads = config_json.value("linear_num_key_heads", 16u);
  gdn.num_value_heads = config_json.value("linear_num_value_heads", 48u);
  gdn.head_k_dim = config_json.value("linear_key_head_dim", 128u);
  gdn.head_v_dim = config_json.value("linear_value_head_dim", 128u);
  gdn.conv_kernel_dim = config_json.value("linear_conv_kernel_dim", 4u);
  gdn.ssm_dtype = config_json.value("mamba_ssm_dtype", std::string{"float32"});

  // FA 层参数。
  gdn.full_attention_interval = config_json.value("full_attention_interval", 4u);
  gdn.partial_rotary_factor = config_json.value("partial_rotary_factor", 0.25f);
  gdn.attn_output_gate = config_json.value("attn_output_gate", true);

  // QK norm 在 RoPE 前应用（对齐 HF）；rope_theta 在 rope_parameters 下。
  model_config.enable_qk_pre_norm_before_rotary_pos = true;
  const nlohmann::json &rope_params =
      (config_json.contains("rope_parameters") && config_json["rope_parameters"].is_object())
          ? config_json["rope_parameters"]
          : config_json;
  const float partial_rotary = rope_params.value("partial_rotary_factor", 0.25f);
  model_config.rotary_embedding =
      static_cast<int>(std::lround(static_cast<double>(model_config.size_per_head) * partial_rotary));
  if (rope_params.contains("rope_theta")) {
    model_config.rope_theta = rope_params.value("rope_theta", model_config.rope_theta);
  }
  // MRoPE：mrope_section 以 cumsum 形式存储（分段 [0,s_t)/[s_t,s_t+s_h)/[s_t+s_h,end))。
  if (rope_params.contains("mrope_section") && !rope_params["mrope_section"].empty()) {
    model_config.rope_scaling_factor_config.type = "mrope";
    model_config.rope_scaling_factor_config.mrope_interleaved =
        rope_params.value("mrope_interleaved", true);
    const auto raw = rope_params["mrope_section"].get<std::vector<int>>();
    auto& sec = model_config.rope_scaling_factor_config.mrope_section;
    sec.resize(raw.size());
    int acc = 0;
    for (size_t i = 0; i < raw.size(); ++i) {
      acc += raw[i];
      sec[i] = acc;
    }
  }
  KLLM_LOG_INFO << fmt::format("Qwen3.5/3.6 full-attn rope: rotary_dim={}, rope_theta={}, use_qk_norm=1, mrope={}",
                               model_config.rotary_embedding, model_config.rope_theta,
                               model_config.rope_scaling_factor_config.type == "mrope");

  // 混合层调度表：只存 full-attention 层索引（默认 GDN linear，full 是例外，
  // 对齐 Kimi-K3 kda_layers 的集合式）。缺失或长度不符回退 interval 模式。
  std::unordered_set<uint32_t>& full_attention_layers = gdn.full_attention_layers;
  bool have_layer_table = false;
  if (config_json.contains("layer_types") && config_json["layer_types"].is_array()) {
    const auto &arr = config_json["layer_types"];
    if (arr.size() == model_config.num_layer) {
      have_layer_table = true;
      for (size_t i = 0; i < arr.size(); ++i) {
        const std::string s = arr[i].get<std::string>();
        if (s == "full_attention") {
          full_attention_layers.insert(static_cast<uint32_t>(i));
        } else if (s != "linear_attention") {
          KLLM_THROW(fmt::format("Unknown layer_type entry: {}", s));
        }
      }
    } else {
      KLLM_LOG_WARNING << fmt::format("layer_types length {} != num_layer {}, falling back to interval pattern",
                                      arr.size(), model_config.num_layer);
    }
  }
  if (!have_layer_table) {
    const uint32_t interval = std::max<uint32_t>(gdn.full_attention_interval, 1u);
    for (uint32_t i = 0; i < model_config.num_layer; ++i) {
      if (((i + 1) % interval) == 0) {
        full_attention_layers.insert(i);
      }
    }
  }
  // 存在 GDN linear 层即置位（对齐 Kimi-K3 的动态判定；全 full 时不置）。
  model_config.use_linear_attn = full_attention_layers.size() < model_config.num_layer;

  KLLM_LOG_INFO << fmt::format(
      "Qwen3.5/3.6 hybrid attributes prepared: layers={}, linear_kv_heads={}/{}, "
      "head_dim={}/{}, full_attn_interval={}, attn_output_gate={}",
      model_config.num_layer, gdn.num_key_heads, gdn.num_value_heads, gdn.head_k_dim, gdn.head_v_dim,
      gdn.full_attention_interval, gdn.attn_output_gate);
}

}  // namespace ksana_llm
