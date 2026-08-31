/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_5/qwen3_5_config_parser.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include "configure/environment.h"
#include "configure/json_config_utils.h"
#include "configure/quant_config_parser.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

Status Qwen3_5ConfigParser::ParseModelConfig(const nlohmann::json &config_json,
                                             const ParallelismBasicConfig &parallel_basic_config,
                                             const std::string &model_dir,
                                             std::shared_ptr<BaseModelConfig> &model_config) {
  std::shared_ptr<Qwen3_5Config> qwen3_5_config = CreateConfig();
  model_config = qwen3_5_config;

  qwen3_5_config->weight_data_type = GetModelDataType(config_json);

  // 字段名参考 HF Qwen3.6-27B config.json（text_config）。
  qwen3_5_config->head_num = config_json.value("num_attention_heads", 24);
  qwen3_5_config->num_key_value_heads = config_json.value("num_key_value_heads", 4);
  qwen3_5_config->inter_size = config_json.value("intermediate_size", 17408);
  qwen3_5_config->vocab_size = config_json.value("vocab_size", 248320);
  qwen3_5_config->num_layer = config_json.value("num_hidden_layers", 64);
  qwen3_5_config->hidden_units = config_json.value("hidden_size", 5120);
  qwen3_5_config->layernorm_eps = config_json.value("rms_norm_eps", 1e-6);
  // value() 只在 key 缺失时用默认值，显式 null 会直接返回 null，需额外判空。
  auto safe_int = [&](const char* key, int fallback) -> int {
    if (!config_json.contains(key) || config_json[key].is_null()) return fallback;
    return config_json[key].get<int>();
  };
  qwen3_5_config->start_id = safe_int("bos_token_id", 0);
  qwen3_5_config->end_id = safe_int("eos_token_id", 0);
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

  // ---- Full Attention: output gate ----
  qwen3_5_config->attn_output_gate = config_json.value("attn_output_gate", true);
  qwen3_5_config->output_gate_type = config_json.value("output_gate_type", std::string{"swish"});

  // ---- DeltaNet (linear attention) ----
  qwen3_5_config->linear_num_key_heads = config_json.value("linear_num_key_heads", 16u);
  qwen3_5_config->linear_num_value_heads = config_json.value("linear_num_value_heads", 48u);
  qwen3_5_config->linear_key_head_dim = config_json.value("linear_key_head_dim", 128u);
  qwen3_5_config->linear_value_head_dim = config_json.value("linear_value_head_dim", 128u);
  qwen3_5_config->linear_conv_kernel_dim = config_json.value("linear_conv_kernel_dim", 4u);
  qwen3_5_config->mamba_ssm_dtype = config_json.value("mamba_ssm_dtype", std::string{"float32"});

  qwen3_5_config->num_nextn_predict_layers = config_json.value("mtp_num_hidden_layers", 0u);

  // 只接 fp8（block-wise e4m3）量化。
  qwen3_5_config->is_quant = config_json.contains("quantization_config");
  if (qwen3_5_config->is_quant) {
    if (!config_json["quantization_config"].contains("quant_method")) {
      return Status(RET_INVALID_ARGUMENT, "Qwen3.5 quantization_config missing required field 'quant_method'");
    }
    const std::string quant_method = config_json["quantization_config"].at("quant_method");
    if (quant_method == "fp8") {
      ParseFP8QuantConfig(config_json["quantization_config"], qwen3_5_config->is_moe,
                          qwen3_5_config->quant_config);
    } else {
      KLLM_LOG_ERROR << fmt::format("Qwen3.5 unsupported quant method: {}", quant_method);
      return Status(RET_MODEL_LOAD_FAILED,
                    fmt::format("Qwen3.5 unsupported quant method: {}", quant_method));
    }
  }

  KLLM_LOG_INFO << fmt::format(
      "Qwen3_5 config parsed: layers={}, hidden={}, deltanet_qk_h={} v_h={} hd={}, "
      "rope_theta={}, partial_rotary={:.3f}, attn_output_gate={}, mamba_state_dtype={}",
      qwen3_5_config->num_layer, qwen3_5_config->hidden_units,
      qwen3_5_config->linear_num_key_heads, qwen3_5_config->linear_num_value_heads,
      qwen3_5_config->linear_key_head_dim, qwen3_5_config->rope_theta, qwen3_5_config->partial_rotary_factor,
      qwen3_5_config->attn_output_gate, qwen3_5_config->mamba_ssm_dtype);

  return Status();
}

}  // namespace ksana_llm
