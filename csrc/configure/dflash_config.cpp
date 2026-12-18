/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "configure/dflash_config.h"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <system_error>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include "configure/quant_config_parser.h"
#include "utils/ret_code.h"

namespace ksana_llm {
namespace {

Status Invalid(const std::string& message) { return Status(RET_MODEL_INVALID, "Invalid DFlash2 config: " + message); }

template <typename T>
Status ReadPositive(const nlohmann::json& object, const char* key, T* value) {
  if (!object.contains(key) || !object[key].is_number_integer()) {
    return Invalid(std::string("missing integer field '") + key + "'");
  }
  const auto parsed = object[key].get<int64_t>();
  if (parsed <= 0 || static_cast<uint64_t>(parsed) > std::numeric_limits<T>::max()) {
    return Invalid(std::string("field '") + key + "' must be positive");
  }
  *value = static_cast<T>(parsed);
  return Status();
}

Status ReadOverride(const std::unordered_map<std::string, std::string>& speculative_config, const char* key,
                    size_t* value) {
  const auto it = speculative_config.find(key);
  if (it == speculative_config.end()) return Status();

  const std::string& text = it->second;
  size_t parsed = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (text.empty() || error != std::errc() || end != text.data() + text.size() || parsed == 0) {
    return Invalid(std::string("override '") + key + "' must be a positive integer");
  }
  *value = parsed;
  return Status();
}

}  // namespace

static Status ParseDFlashConfigImpl(const std::unordered_map<std::string, std::string>& speculative_config,
                                    DFlashConfig* config) {
  if (config == nullptr) return Status(RET_INVALID_ARGUMENT, "DFlash2 config output is null");
  const auto model_it = speculative_config.find("draft_model_dir");
  if (model_it == speculative_config.end() || model_it->second.empty()) {
    return Invalid("speculative_config.draft_model_dir is required");
  }

  DFlashConfig parsed;
  parsed.model_dir = model_it->second;
  const std::filesystem::path config_path = std::filesystem::path(parsed.model_dir) / "config.json";
  std::ifstream input(config_path);
  if (!input.is_open()) return Status(RET_MODEL_NOT_FOUND, "DFlash2 config not found: " + config_path.string());

  nlohmann::json root;
  try {
    input >> root;
  } catch (const std::exception& e) {
    return Invalid("failed to parse " + config_path.string() + ": " + e.what());
  }
  if (!root.contains("architectures") || !root["architectures"].is_array() || root["architectures"].empty() ||
      root["architectures"][0] != "DFlash2DraftModel") {
    return Invalid("architectures[0] must be DFlash2DraftModel");
  }
  if (!root.contains("dflash_config") || !root["dflash_config"].is_object()) {
    return Invalid("missing object field 'dflash_config'");
  }
  const auto& draft = root["dflash_config"];

  STATUS_CHECK_RETURN(ReadPositive(draft, "block_size", &parsed.block_size));
  STATUS_CHECK_RETURN(ReadPositive(draft, "selector_top_k", &parsed.selector_top_k));
  STATUS_CHECK_RETURN(ReadPositive(draft, "selector_rank", &parsed.selector_rank));
  STATUS_CHECK_RETURN(ReadPositive(draft, "conv_group_size", &parsed.conv_group_size));
  STATUS_CHECK_RETURN(ReadPositive(draft, "conv_kernel_size", &parsed.conv_kernel_size));
  if (!draft.contains("mask_token_id") || !draft["mask_token_id"].is_number_integer()) {
    return Invalid("missing integer field 'mask_token_id'");
  }
  parsed.mask_token_id = draft["mask_token_id"].get<int32_t>();

  STATUS_CHECK_RETURN(ReadPositive(root, "hidden_size", &parsed.hidden_size));
  STATUS_CHECK_RETURN(ReadPositive(root, "intermediate_size", &parsed.intermediate_size));
  STATUS_CHECK_RETURN(ReadPositive(root, "num_hidden_layers", &parsed.num_hidden_layers));
  STATUS_CHECK_RETURN(ReadPositive(root, "num_attention_heads", &parsed.num_attention_heads));
  STATUS_CHECK_RETURN(ReadPositive(root, "num_key_value_heads", &parsed.num_key_value_heads));
  STATUS_CHECK_RETURN(ReadPositive(root, "head_dim", &parsed.head_dim));
  STATUS_CHECK_RETURN(ReadPositive(root, "vocab_size", &parsed.vocab_size));
  STATUS_CHECK_RETURN(ReadPositive(root, "sliding_window", &parsed.sliding_window));
  STATUS_CHECK_RETURN(ReadPositive(root, "max_position_embeddings", &parsed.max_position_embeddings));
  if (!root.contains("dtype") || !root["dtype"].is_string()) {
    return Invalid("field 'dtype' must be a string");
  }
  const std::string dtype = root["dtype"].get<std::string>();
  if (dtype == "bfloat16") {
    parsed.weight_data_type = TYPE_BF16;
  } else if (dtype == "float16") {
    parsed.weight_data_type = TYPE_FP16;
  } else if (dtype == "float32") {
    parsed.weight_data_type = TYPE_FP32;
  } else {
    return Invalid("dtype must be bfloat16, float16, or float32");
  }

  if (root.contains("compression_config")) {
    const auto& compression = root["compression_config"];
    if (!compression.is_object() || !compression.contains("quant_method") || !compression["quant_method"].is_string() ||
        compression["quant_method"].get<std::string>() != "compressed-tensors") {
      return Invalid("compression_config must use quant_method compressed-tensors");
    }
    // DFlash checkpoints call this format W8A8_INT8. It is the framework's
    // existing DCU per-channel-weight/per-token-activation W8A8 mode.
    ParseW8A8DcuQuantConfig(compression, parsed.quant_config);
    if (parsed.quant_config.method != QUANT_W8A8_DCU) {
      return Invalid("DFlash2 compressed-tensors checkpoint must use INT8 W8A8");
    }
    parsed.is_w8a8_int8 = true;
  }

  const auto quant_override = speculative_config.find("draft_quantization");
  if (quant_override != speculative_config.end()) {
    if (quant_override->second != "w8a8_int8") {
      return Invalid("override 'draft_quantization' only supports w8a8_int8");
    }
    if (!parsed.is_w8a8_int8) {
      return Invalid("draft_quantization=w8a8_int8 requires an INT8 compressed-tensors checkpoint");
    }
  }
  if (!root.contains("hidden_act") || !root["hidden_act"].is_string()) {
    return Invalid("field 'hidden_act' must be a string");
  }
  parsed.hidden_act = root["hidden_act"].get<std::string>();
  if (parsed.hidden_act != "silu") return Invalid("hidden_act must be silu");
  if (!root.contains("rms_norm_eps") || !root["rms_norm_eps"].is_number()) {
    return Invalid("field 'rms_norm_eps' must be a number");
  }
  parsed.rms_norm_eps = root["rms_norm_eps"].get<float>();
  if (!(parsed.rms_norm_eps > 0.0f)) return Invalid("rms_norm_eps must be positive");
  if (!root.contains("rope_parameters") || !root["rope_parameters"].is_object()) {
    return Invalid("missing object field 'rope_parameters'");
  }
  const auto& rope_parameters = root["rope_parameters"];
  if (!rope_parameters.contains("rope_theta") || !rope_parameters["rope_theta"].is_number()) {
    return Invalid("field 'rope_parameters.rope_theta' must be a number");
  }
  parsed.rope_theta = rope_parameters["rope_theta"].get<float>();
  if (!(parsed.rope_theta > 0.0f)) return Invalid("rope_parameters.rope_theta must be positive");

  if (!root.contains("layer_types") || !root["layer_types"].is_array()) {
    return Invalid("missing array field 'layer_types'");
  }
  for (const auto& item : root["layer_types"]) {
    if (!item.is_string()) return Invalid("layer_types must contain strings");
    parsed.layer_types.push_back(item.get<std::string>());
  }
  if (parsed.layer_types.size() != parsed.num_hidden_layers) {
    return Invalid("layer_types size must equal num_hidden_layers");
  }
  for (const auto& type : parsed.layer_types) {
    if (type != "sliding_attention" && type != "full_attention") {
      return Invalid("unsupported layer type '" + type + "'");
    }
  }

  if (!draft.contains("target_layer_ids") || !draft["target_layer_ids"].is_array() ||
      draft["target_layer_ids"].empty()) {
    return Invalid("dflash_config.target_layer_ids must be a non-empty array");
  }
  size_t target_layer_count = 0;
  STATUS_CHECK_RETURN(ReadPositive(root, "num_target_layers", &target_layer_count));
  std::unordered_set<size_t> unique_layers;
  for (const auto& item : draft["target_layer_ids"]) {
    if (!item.is_number_integer()) return Invalid("target_layer_ids must contain integers");
    const int64_t layer = item.get<int64_t>();
    if (layer < 0 || static_cast<size_t>(layer) >= target_layer_count) {
      return Invalid("target_layer_ids contains an out-of-range layer");
    }
    if (!unique_layers.insert(static_cast<size_t>(layer)).second) {
      return Invalid("target_layer_ids contains a duplicate layer");
    }
    parsed.target_layer_ids.push_back(static_cast<size_t>(layer));
  }

  STATUS_CHECK_RETURN(ReadOverride(speculative_config, "block_size", &parsed.block_size));
  STATUS_CHECK_RETURN(ReadOverride(speculative_config, "candidate_top_k", &parsed.selector_top_k));
  if (parsed.block_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return Invalid("block_size exceeds supported range");
  }
  if (parsed.block_size < 2) return Invalid("block_size must include anchor plus at least one draft token");
  if (parsed.selector_top_k > parsed.vocab_size) return Invalid("selector_top_k exceeds vocab_size");
  if (parsed.mask_token_id < 0 || static_cast<size_t>(parsed.mask_token_id) >= parsed.vocab_size) {
    return Invalid("mask_token_id is outside the vocabulary");
  }
  if (parsed.hidden_size % parsed.conv_group_size != 0) {
    return Invalid("conv_group_size must divide hidden_size");
  }

  *config = std::move(parsed);
  return Status();
}

Status ParseDFlashConfig(const std::unordered_map<std::string, std::string>& speculative_config, DFlashConfig* config) {
  try {
    return ParseDFlashConfigImpl(speculative_config, config);
  } catch (const nlohmann::json::exception& e) {
    return Invalid("invalid JSON field: " + std::string(e.what()));
  }
}

}  // namespace ksana_llm
