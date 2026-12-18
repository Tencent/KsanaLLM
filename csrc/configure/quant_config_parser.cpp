/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/quant_config_parser.h"

#include <vector>

#include "fmt/core.h"
#include "utils/logger.h"

namespace ksana_llm {

void ParseGPTQQuantConfig(const nlohmann::json &config_json, bool is_moe, QuantConfig &quant_config) {
  quant_config.method = QUANT_GPTQ;
  quant_config.bits = config_json.at("bits");
  quant_config.group_size = config_json.at("group_size");
  quant_config.desc_act = config_json.value("desc_act", false);
  quant_config.input_scale = config_json.value("input_scale", false);
  KLLM_LOG_INFO << fmt::format(
      "using quant model, quant method gptq, bits: {}, group_size: {}, desc_act: {}, input_scale:{}", quant_config.bits,
      quant_config.group_size, quant_config.desc_act, quant_config.input_scale);
}

void ParseAWQQuantConfig(const nlohmann::json &config_json, bool is_moe, QuantConfig &quant_config) {
  if (is_moe) {
    KLLM_THROW(fmt::format("Not support quant_method awq for moe model."));
  }
  quant_config.method = QUANT_AWQ;
  quant_config.bits = config_json.at("bits");
  quant_config.group_size = config_json.at("group_size");
  KLLM_LOG_INFO << fmt::format("using quant model, quant method awq, bits: {}, group_size: {}", quant_config.bits,
                               quant_config.group_size);
}

void ParseFP8QuantConfig(const nlohmann::json &config_json, bool is_moe, QuantConfig &quant_config) {
  quant_config.method = QUANT_FP8_E4M3;
  quant_config.is_checkpoint_fp8_serialized = true;
  // Use value() rather than at(): some FP8 checkpoints (notably blockwise ones, where activation
  // quantization is always dynamic) omit activation_scheme. Missing field => dynamic.
  quant_config.is_activation_scheme_static = (config_json.value("activation_scheme", "") == "static");
  if (config_json.contains("weight_block_size") && config_json["weight_block_size"].is_array()) {
    quant_config.is_fp8_blockwise = true;
    quant_config.method = QUANT_BLOCK_FP8_E4M3;
    quant_config.weight_block_size = config_json["weight_block_size"].get<std::vector<size_t>>();
  }
  if (is_moe && quant_config.is_fp8_blockwise == false && !quant_config.is_activation_scheme_static) {
    KLLM_THROW(fmt::format("Not support dyanmic fp8 quant_method for moe model."));
  }
  quant_config.scale_fmt = config_json.value("scale_fmt", "none");
  KLLM_LOG_INFO << fmt::format(
      "using quant model, quant method fp8, method type: {}, is_checkpoint_fp8_serialized: {}, "
      "is_activation_scheme_static: {}, scale_fmt: {}",
      GetQuantModeString(quant_config.method), quant_config.is_checkpoint_fp8_serialized,
      quant_config.is_activation_scheme_static, quant_config.scale_fmt);
}

void ParseModelOptQuantConfig(const nlohmann::json &config_json, bool is_moe, QuantConfig &quant_config) {
  std::string algo = config_json.value("quant_algo", "");
  if (algo == "W4A8_AWQ") {
    quant_config.method = QUANT_W4A8_AWQ;
    KLLM_LOG_INFO << "using quant model, quant method W4A8_AWQ";
  } else {
    KLLM_THROW("only support W4A8_AWQ algo in modelopt");
  }
}

void ParseW4A8KlxQuantConfig(QuantConfig &quant_config) {
  quant_config.method = QUANT_W4A8_KLX;
  KLLM_LOG_INFO << "using quant model, quant method W4A8_KLX (Kunlun format)";
}

void ParseW4A8Int4QuantConfig(const nlohmann::json &config_json, QuantConfig &quant_config) {
  ParseW4A8KlxQuantConfig(quant_config);
  quant_config.bits = config_json.value("bits", static_cast<size_t>(4));
  // Per-channel scale, not GPTQ groups.
  quant_config.group_size = 0;
  quant_config.input_scale = false;
  quant_config.desc_act = false;
  quant_config.enable_moe_int4 = true;
  quant_config.expert_dtype = "w4a8_int4";
  if (config_json.contains("modules_to_not_convert") && config_json.at("modules_to_not_convert").is_array()) {
    quant_config.pattern_layers = config_json.at("modules_to_not_convert").get<std::vector<std::string>>();
  }
  if (config_json.contains("ignore") && config_json.at("ignore").is_array()) {
    quant_config.ignored_layers = config_json.at("ignore").get<std::vector<std::string>>();
  }
  KLLM_LOG_INFO << fmt::format(
      "w4a8_int4: bits={}, int8 modules_to_not_convert={}, bf16 ignore={}, experts packed int4", quant_config.bits,
      quant_config.pattern_layers.size(), quant_config.ignored_layers.size());
}

bool IsW4A8KlxWeightScaleKey(const std::string &weight_name) {
  // Must contain a literal ".weight_scale" component and not be a block-wise FP8 "_inv" scale, whose name
  // ("...weight_scale_inv") contains ".weight_scale" as a substring.
  const std::string marker = ".weight_scale";
  const size_t pos = weight_name.find(marker);
  if (pos == std::string::npos) {
    return false;
  }
  // A norm scale (`.q_norm.weight_scale`, `..._norm.weight_scale`) is never a W8 weight scale. Test only the
  // component the marker attaches to, so a name that merely contains "norm" elsewhere -- e.g. a module named
  // `normalize_attn` -- is not rejected: a whole-name find("norm") would misclassify those as non-W4A8_KLX.
  {
    const size_t component_end = pos;
    const size_t component_begin = weight_name.rfind('.', component_end - 1);
    const size_t begin = (component_begin == std::string::npos) ? 0 : component_begin + 1;
    const std::string component = weight_name.substr(begin, component_end - begin);
    const size_t norm_pos = component.rfind("norm");
    if (norm_pos != std::string::npos && norm_pos + 4 == component.size()) {
      return false;
    }
  }
  const std::string tail = weight_name.substr(pos + marker.size());
  // Accept only a bare suffix or a non-"_inv" suffix (e.g. a file-level ".weight_scale"), never "_inv".
  return tail.empty() || tail.rfind("_inv", 0) != 0;
}

void ParseCompressedTensorsQuantConfig(const nlohmann::json &quantization_config, bool is_moe,
                                       QuantConfig &quant_config, std::vector<QuantConfig> &sub_quant_configs) {
  KLLM_LOG_INFO << "Parsing compressed-tensors quantization config";

  if (!quantization_config.contains("config_groups")) {
    KLLM_THROW("compressed-tensors config: missing config_groups");
  }

  // Find the first config group with int weight quantization
  bool found = false;
  for (auto &[group_name, group_config] : quantization_config["config_groups"].items()) {
    if (group_config.contains("weights") && !group_config["weights"].is_null()) {
      auto &weights = group_config["weights"];
      quant_config.method = QUANT_GPTQ;
      quant_config.bits = weights.value("num_bits", 4);
      quant_config.group_size = weights.value("group_size", 32);
      quant_config.is_compressed_tensors = true;
      found = true;
      break;
    }
  }
  if (!found) {
    KLLM_THROW("compressed-tensors config: no valid weight quantization config_group found");
  }
  KLLM_LOG_INFO << fmt::format("compressed-tensors: bits={}, group_size={}", quant_config.bits,
                               quant_config.group_size);

  // Handle MoE ignore list: only experts are quantized
  if (quantization_config.contains("ignore") && quantization_config["ignore"].is_array()) {
    QuantConfig expert_quant = quant_config;
    expert_quant.pattern_layers = {".mlp.experts."};
    sub_quant_configs.push_back(expert_quant);
    // Non-expert layers are not quantized, keep bits/group_size for MoE layer config
    quant_config.method = QUANT_NONE;
    quant_config.enable_moe_int4 = true;
  }
}

void ParseW8A8DcuQuantConfig(const nlohmann::json &quantization_config, QuantConfig &quant_config) {
  KLLM_CHECK_WITH_INFO(quantization_config.value("format", "") == "int-quantized",
                       "DCU W8A8 requires the compressed-tensors int-quantized format");
  KLLM_CHECK_WITH_INFO(quantization_config.contains("config_groups"),
                       "compressed-tensors config: missing config_groups");
  for (const auto &[group_name, group_config] : quantization_config["config_groups"].items()) {
    if (!group_config.contains("weights") || group_config["weights"].is_null()) continue;
    const auto &weights = group_config["weights"];
    KLLM_CHECK_WITH_INFO(weights.value("num_bits", 0) == 8 && weights.value("type", "") == "int",
                         "W8A8 weights must use INT8");
    KLLM_CHECK_WITH_INFO(weights.value("strategy", "") == "channel", "W8A8 weights must use per-channel scales");
    KLLM_CHECK_WITH_INFO(!weights.value("dynamic", false), "W8A8 checkpoint weights must be static");
    KLLM_CHECK_WITH_INFO(weights.value("symmetric", true), "W8A8 weights must be symmetric");
    KLLM_CHECK_WITH_INFO(group_config.contains("input_activations") && !group_config["input_activations"].is_null(),
                         "W8A8 compressed-tensors config requires input_activations");
    const auto &activations = group_config["input_activations"];
    KLLM_CHECK_WITH_INFO(activations.value("type", "") == "int" && activations.value("num_bits", 0) == 8,
                         "W8A8 activations must use INT8");
    KLLM_CHECK_WITH_INFO(activations.value("strategy", "") == "token" && activations.value("dynamic", false),
                         "W8A8 activations must use dynamic per-token scales");
    KLLM_CHECK_WITH_INFO(activations.value("symmetric", true), "W8A8 activations must be symmetric");
    quant_config.method = QUANT_W8A8_DCU;
    quant_config.bits = 8;
    quant_config.group_size = 0;
    quant_config.is_compressed_tensors = true;
    if (quantization_config.contains("ignore") && quantization_config["ignore"].is_array()) {
      quant_config.ignored_layers = quantization_config["ignore"].get<std::vector<std::string>>();
    }
    return;
  }
  KLLM_THROW("compressed-tensors config: no valid weight quantization config_group found");
}

nlohmann::json ParseAndConvertQuantConfig(const nlohmann::json &hf_quant_config) {
  // 获取顶层quant_algo
  std::string top_level_quant_algo = hf_quant_config["quantization"].value("quant_algo", "");
  KLLM_CHECK_WITH_INFO(top_level_quant_algo == "MIXED_PRECISION",
                       "only support MIXED_PRECISION in hf_quant_config.json");
  // 参数构建
  nlohmann::json quantization_config;
  quantization_config["quant_method"] = "mixed";
  quantization_config["configs"]["fp8"]["method"] = "fp8";
  quantization_config["configs"]["fp8"]["activation_scheme"] = "dynamic";
  quantization_config["configs"]["fp8"]["fmt"] = "e4m3";
  quantization_config["configs"]["fp8"]["weight_block_size"] = nlohmann::json::array({128, 128});
  quantization_config["configs"]["w4a8"]["method"] = "rtn";
  quantization_config["configs"]["w4a8"]["bits"] = 4;
  quantization_config["configs"]["w4a8"]["group_size"] = 128;
  quantization_config["configs"]["w4a8"]["input_scale"] = true;
  quantization_config["layer_mapping"]["fp8"]["default_config"] = true;
  quantization_config["layer_mapping"]["fp8"]["pattern_layers"] = nlohmann::json::array();
  quantization_config["layer_mapping"]["fp8"]["ignored_layers"] = nlohmann::json::array();
  quantization_config["layer_mapping"]["w4a8"]["default_config"] = false;
  quantization_config["layer_mapping"]["w4a8"]["pattern_layers"] = nlohmann::json::array({".mlp.experts."});
  quantization_config["layer_mapping"]["w4a8"]["ignored_layers"] = nlohmann::json::array();
  return quantization_config;
}

}  // namespace ksana_llm
