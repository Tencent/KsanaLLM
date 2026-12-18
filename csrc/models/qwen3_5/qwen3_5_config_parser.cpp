/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_5/qwen3_5_config_parser.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "configure/environment.h"
#include "configure/json_config_utils.h"
#include "configure/quant_config_parser.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

Status Qwen35ConfigParser::ParseModelConfig(const nlohmann::json &config_json,
                                            const ParallelismBasicConfig &parallel_basic_config,
                                            const std::string &model_dir,
                                            std::shared_ptr<BaseModelConfig> &model_config) {
  std::shared_ptr<Qwen35Config> qwen3_5_config = CreateConfig();
  model_config = qwen3_5_config;

  qwen3_5_config->weight_data_type = GetModelDataType(config_json);
  qwen3_5_config->type = config_json.value("model_type", "qwen3_5");

  // 字段名参考 HF Qwen3.6-27B config.json（text_config）。
  qwen3_5_config->head_num = config_json.value("num_attention_heads", 24);
  qwen3_5_config->num_key_value_heads = config_json.value("num_key_value_heads", 4);
  qwen3_5_config->inter_size = config_json.value("intermediate_size", 17408);
  qwen3_5_config->vocab_size = config_json.value("vocab_size", 248320);
  qwen3_5_config->num_layer = config_json.value("num_hidden_layers", 64);
  qwen3_5_config->hidden_units = config_json.value("hidden_size", 5120);
  qwen3_5_config->layernorm_eps = config_json.value("rms_norm_eps", 1e-6);
  // value() 只在 key 缺失时用默认值，显式 null 会直接返回 null，需额外判空。
  auto safe_int = [&](const char *key, int fallback) -> int {
    if (!config_json.contains(key) || config_json[key].is_null()) return fallback;
    return config_json[key].get<int>();
  };
  qwen3_5_config->start_id = safe_int("bos_token_id", 0);
  qwen3_5_config->end_id = safe_int("eos_token_id", 0);
  qwen3_5_config->end_ids = std::vector<uint32_t>{qwen3_5_config->end_id};
  // pad_token_id 默认等于 eos_token_id（Qwen 惯例）。
  qwen3_5_config->pad_id = safe_int("pad_token_id", qwen3_5_config->end_id);
  qwen3_5_config->max_position_embeddings = safe_int("max_position_embeddings", 262144);
  qwen3_5_config->size_per_head = safe_int("head_dim", 256);

  if (!config_json.contains("tie_word_embeddings")) {
    qwen3_5_config->exist_tie_embeddings_param = false;
  }
  qwen3_5_config->tie_word_embeddings = config_json.value("tie_word_embeddings", false);

  // vision_config 已由 PytorchConfigParser 展平回填（对齐 EnvModelConfigParser）。
  qwen3_5_config->is_visual = config_json.contains("vision_config");

  // RoPE 在 rope_parameters 下；partial_rotary_factor 在顶层另有副本。
  float rope_theta = 10000000.0f;
  float partial_rotary_factor = config_json.value("partial_rotary_factor", 0.25f);
  bool mrope_interleaved = true;
  std::vector<int> mrope_section;
  if (config_json.contains("rope_parameters")) {
    const auto &rp = config_json["rope_parameters"];
    rope_theta = rp.value("rope_theta", rope_theta);
    partial_rotary_factor = rp.value("partial_rotary_factor", partial_rotary_factor);
    mrope_interleaved = rp.value("mrope_interleaved", mrope_interleaved);
    if (rp.contains("mrope_section")) {
      mrope_section = rp["mrope_section"].get<std::vector<int>>();
    }
  } else {
    // 旧 config 可能内联 rope 字段。
    rope_theta = config_json.value("rope_theta", rope_theta);
  }
  qwen3_5_config->rope_theta = rope_theta;
  qwen3_5_config->partial_rotary_factor = partial_rotary_factor;
  qwen3_5_config->mrope_interleaved = mrope_interleaved;
  qwen3_5_config->mrope_section = mrope_section;
  qwen3_5_config->rotary_embedding =
      static_cast<uint32_t>(std::round(qwen3_5_config->size_per_head * partial_rotary_factor));

  // MRoPE：mrope_section 以 cumsum 形式存储（分段 [0,s_t)/[s_t,s_t+s_h)/[s_t+s_h,end))，
  // 消费方读取 rope_scaling_factor_config.mrope_section。
  if (!mrope_section.empty()) {
    qwen3_5_config->rope_scaling_factor_config.type = "mrope";
    qwen3_5_config->rope_scaling_factor_config.mrope_interleaved = mrope_interleaved;
    auto &sec = qwen3_5_config->rope_scaling_factor_config.mrope_section;
    sec.resize(mrope_section.size());
    int acc = 0;
    for (size_t i = 0; i < mrope_section.size(); ++i) {
      acc += mrope_section[i];
      sec[i] = acc;
    }
  }

  // ---- Full Attention: output gate ----
  qwen3_5_config->attn_output_gate = config_json.value("attn_output_gate", true);
  qwen3_5_config->output_gate_type = config_json.value("output_gate_type", std::string{"swish"});

  // ---- DeltaNet (linear attention) ----
  qwen3_5_config->linear_num_key_heads = config_json.value("linear_num_key_heads", 16u);
  qwen3_5_config->linear_num_value_heads = config_json.value("linear_num_value_heads", 48u);
  qwen3_5_config->linear_key_head_dim = config_json.value("linear_key_head_dim", 128u);
  qwen3_5_config->linear_value_head_dim = config_json.value("linear_value_head_dim", 128u);
  qwen3_5_config->linear_conv_kernel_dim = config_json.value("linear_conv_kernel_dim", 4u);
  // GDN rec state 池固定为 bf16，checkpoint 的 mamba_ssm_dtype 不参与运行时配置。

  qwen3_5_config->num_nextn_predict_layers = config_json.value("mtp_num_hidden_layers", 0u);

  // ---- GDN (GatedDeltaNet) shared geometry, bound to BaseModelConfig::gdn ----
  GdnConfig &gdn = qwen3_5_config->gdn_config;
  qwen3_5_config->gdn = &gdn;
  gdn.num_key_heads = static_cast<int>(qwen3_5_config->linear_num_key_heads);
  gdn.num_value_heads = static_cast<int>(qwen3_5_config->linear_num_value_heads);
  gdn.head_k_dim = static_cast<int>(qwen3_5_config->linear_key_head_dim);
  gdn.head_v_dim = static_cast<int>(qwen3_5_config->linear_value_head_dim);
  gdn.conv_kernel_dim = static_cast<int>(qwen3_5_config->linear_conv_kernel_dim);
  gdn.full_attention_interval = config_json.value("full_attention_interval", 4);
  gdn.partial_rotary_factor = qwen3_5_config->partial_rotary_factor;
  gdn.attn_output_gate = qwen3_5_config->attn_output_gate;
  gdn.output_gate_type = qwen3_5_config->output_gate_type;

  // QK norm is applied before RoPE (aligned with HF).
  qwen3_5_config->enable_qk_pre_norm_before_rotary_pos = true;

  // Hybrid layer table: only full-attention layer indices are stored (GDN linear is the
  // default; full attention is the exception, mirroring Kimi-K3's kda_layers set).
  std::unordered_set<uint32_t> &full_attention_layers = gdn.full_attention_layers;
  bool have_layer_table = false;
  if (config_json.contains("layer_types") && config_json["layer_types"].is_array()) {
    const auto &arr = config_json["layer_types"];
    if (arr.size() == qwen3_5_config->num_layer) {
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
                                      arr.size(), qwen3_5_config->num_layer);
    }
  }
  if (!have_layer_table) {
    const uint32_t interval = std::max<uint32_t>(static_cast<uint32_t>(gdn.full_attention_interval), 1u);
    for (uint32_t i = 0; i < qwen3_5_config->num_layer; ++i) {
      if (((i + 1) % interval) == 0) {
        full_attention_layers.insert(i);
      }
    }
  }
  // Set when any GDN linear layer exists (not set when all layers are full attention).
  qwen3_5_config->use_linear_attn = full_attention_layers.size() < qwen3_5_config->num_layer;

  const nlohmann::json *quantization = nullptr;
  if (config_json.contains("quantization_config")) {
    quantization = &config_json["quantization_config"];
  }
  if (quantization == nullptr && config_json.contains("compression_config")) {
    quantization = &config_json["compression_config"];
  }
  if (quantization != nullptr) {
    qwen3_5_config->quant = &qwen3_5_config->quant_config;
    if (!quantization->contains("quant_method")) {
      return Status(RET_INVALID_ARGUMENT, "Qwen3.5 quantization config missing required field 'quant_method'");
    }
    const std::string quant_method = quantization->at("quant_method");
    if (quant_method == "fp8") {
      ParseFP8QuantConfig(*quantization, qwen3_5_config->moe != nullptr, qwen3_5_config->quant_config);
    } else if (quant_method == "compressed-tensors") {
      ParseW8A8DcuQuantConfig(*quantization, qwen3_5_config->quant_config);
    } else {
      KLLM_LOG_ERROR << fmt::format("Qwen3.5 unsupported quant method: {}", quant_method);
      return Status(RET_MODEL_LOAD_FAILED, fmt::format("Qwen3.5 unsupported quant method: {}", quant_method));
    }
  }

  KLLM_LOG_INFO << fmt::format(
      "Qwen35 config parsed: layers={}, hidden={}, deltanet_qk_h={} v_h={} hd={}, "
      "rope_theta={}, partial_rotary={:.3f}, attn_output_gate={}"
#ifdef ENABLE_DCU
      ", rec_state_dtype=fp32",
#else
      ", rec_state_dtype=bf16",
#endif
      qwen3_5_config->num_layer, qwen3_5_config->hidden_units, qwen3_5_config->linear_num_key_heads,
      qwen3_5_config->linear_num_value_heads, qwen3_5_config->linear_key_head_dim, qwen3_5_config->rope_theta,
      qwen3_5_config->partial_rotary_factor, qwen3_5_config->attn_output_gate);

  return Status();
}

}  // namespace ksana_llm
