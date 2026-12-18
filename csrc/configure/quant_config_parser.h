/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <string>

#include "configure/model_structures.h"
#include "nlohmann/json.hpp"

namespace ksana_llm {

// TODO(jinxcwu) 需要抽象成类

// Parse GPTQ quantization configuration
void ParseGPTQQuantConfig(const nlohmann::json &config_json, bool is_moe, QuantConfig &quant_config);

// Parse AWQ quantization configuration
void ParseAWQQuantConfig(const nlohmann::json &config_json, bool is_moe, QuantConfig &quant_config);

// Parse FP8 quantization configuration
void ParseFP8QuantConfig(const nlohmann::json &config_json, bool is_moe, QuantConfig &quant_config);

// Parse W4A8_AWQ quantization configuration
void ParseModelOptQuantConfig(const nlohmann::json &config_json, bool is_moe, QuantConfig &quant_config);

// Parse W4A8_KLX quantization configuration (Kunlun format)
// Used for Kimi-K2.6-klx-w4a8-gptq style models: INT8 per-channel weights, no activation scales.
void ParseW4A8KlxQuantConfig(QuantConfig &quant_config);

// Parse a native w4a8_int4 checkpoint (xsglang W4A8Int4Config).
// Routed experts are INT4 packed into INT8 (pack factor 2 on K) with per-channel FP32 weight_scale.
// modules_to_not_convert stay unpacked INT8. ignore stays BF16.
// This is not the Kimi GPTQ layout: no qzeros, no group-wise scales.
void ParseW4A8Int4QuantConfig(const nlohmann::json &config_json, QuantConfig &quant_config);

// True when `weight_name` looks like a Kunlun W4A8_KLX per-channel weight scale entry, used by the
// no-quantization_config auto-detection heuristic. Requires a literal ".weight_scale" suffix component and
// rejects block-wise FP8 names ending in "_inv" (`weight_scale_inv` contains ".weight_scale" as a substring,
// so a plain `find` would misfire on every FP8 blockwise checkpoint) and norm scales.
bool IsW4A8KlxWeightScaleKey(const std::string &weight_name);

// Parse compressed-tensors quantization configuration
// Extracts GPTQ-equivalent parameters from config_groups and handles MoE ignore list.
// Populates quant_config and sub_quant_configs for MoE INT4 pattern.
void ParseCompressedTensorsQuantConfig(const nlohmann::json &quantization_config, bool is_moe,
                                       QuantConfig &quant_config, std::vector<QuantConfig> &sub_quant_configs);

// Parse the DCU W8A8 format explicitly; the generic compressed-tensors parser keeps its GPTQ contract.
void ParseW8A8DcuQuantConfig(const nlohmann::json &quantization_config, QuantConfig &quant_config);

// Parse and convert mixed precision quantization configuration from hf_quant_config.json
nlohmann::json ParseAndConvertQuantConfig(const nlohmann::json &hf_quant_config);

}  // namespace ksana_llm