/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <regex>

#include "configure/schedule_config_parser.h"
#include "models/base/base_model_config.h"
#include "nlohmann/json.hpp"

namespace ksana_llm {

struct DeepSeekV3Config : public BaseModelConfig {
  virtual ~DeepSeekV3Config() {}

  bool ContainGptqWeights() const;

  QuantConfig GetGptqQuantConfig();

  bool IsWeightMatchGptq(const std::string& weight_name);

  bool IsGptqContain(const std::string& weight_name);

  // The max number of (input + output tokens)
  size_t max_token_num;

  size_t max_scheduler_token_num;

  int tensor_para_size;
  int attn_data_para_size;

  // The expert parallel size
  int expert_para_size;
  int moe_tensor_para_size;

  int max_batch_size;
  size_t block_token_num;

  QuantConfig quant_config;

  // Config for moe
  bool has_shared_experts = false;
  MoeConfig moe_config;
  ExpertParallelConfig expert_parallel_config;

  // Config for mla
  MlaConfig mla_config;
  // Config for dsa
  DsaConfig dsa_config;
  Eagle3DraftConfig eagle3_config;

  Eagle3DraftConfig* MutableEagle3DraftConfig() override { return &eagle3_config; }

  bool load_bias = true;               // Check if load all weights bias.
  bool is_compressed_tensors = false;  // compressed-tensors quant format (weight already transposed)

  std::vector<std::pair<std::regex, std::string>> w4a8_patterns_ = {
      // compressed-tensors format: weight_packed → qweight, weight_scale → scales
      // These MUST come before the generic .weight pattern to avoid mismatching
      std::make_pair(std::regex(R"(model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.([^.]+)\.weight_packed)"),
                     std::string("model.layers.$1.mlp.experts.$2.$3.qweight")),
      std::make_pair(std::regex(R"(model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.([^.]+)\.weight_scale$)"),
                     std::string("model.layers.$1.mlp.experts.$2.$3.scales")),
      std::make_pair(std::regex(R"(model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.([^.]+)\.weight_scale_inv)"),
                     std::string("model.layers.$1.mlp.experts.$2.$3.scales")),
      std::make_pair(std::regex(R"(model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.([^.]+)\.weight$)"),
                     std::string("model.layers.$1.mlp.experts.$2.$3.qweight")),
  };
};

}  // namespace ksana_llm
