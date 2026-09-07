/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <fstream>
#include <regex>
#include <set>
#include <string>

#include "models/base/base_model_config.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "nlohmann/json.hpp"
#include "utils/logger.h"

namespace ksana_llm {

// Infer DSpark stage count from local checkpoint metadata.
//
// The public DSpark top-level config currently keeps num_nextn_predict_layers=1
// even though the attached DSpark module has three mtp.N stages. The HF inference
// directory carries n_mtp_layers; if unavailable, fall back to the safetensors index.
inline int ReadDsparkNumLayers(const std::string& model_path, int default_value) {
  // 1. Try inference/config.json -> "n_mtp_layers"
  const std::string inference_config = model_path + "/inference/config.json";
  {
    std::ifstream file(inference_config);
    if (file.is_open()) {
      try {
        nlohmann::json json_data;
        file >> json_data;
        if (json_data.contains("n_mtp_layers") && !json_data["n_mtp_layers"].is_null()) {
          int n_layers = json_data["n_mtp_layers"].get<int>();
          if (n_layers > 0) {
            return n_layers;
          }
        }
      } catch (const std::exception& e) {
        KLLM_LOG_WARNING << fmt::format("Failed to parse {}: {}", inference_config, e.what());
      }
    }
  }

  // 2. Fall back to model.safetensors.index.json -> count distinct mtp.<N> stages
  const std::string index_path = model_path + "/model.safetensors.index.json";
  {
    std::ifstream file(index_path);
    if (file.is_open()) {
      try {
        nlohmann::json json_data;
        file >> json_data;
        if (json_data.contains("weight_map")) {
          std::set<int> stage_ids;
          for (auto it = json_data["weight_map"].begin(); it != json_data["weight_map"].end(); ++it) {
            const std::string& name = it.key();
            // Split by '.' and check pattern "mtp.<N>.xxx"
            size_t first_dot = name.find('.');
            if (first_dot == std::string::npos || name.substr(0, first_dot) != "mtp") {
              continue;
            }
            size_t second_dot = name.find('.', first_dot + 1);
            if (second_dot == std::string::npos) {
              continue;
            }
            const std::string stage_str = name.substr(first_dot + 1, second_dot - first_dot - 1);
            try {
              stage_ids.insert(std::stoi(stage_str));
            } catch (const std::exception&) {
              // Ignore non-integer stage ids.
            }
          }
          if (!stage_ids.empty()) {
            return *stage_ids.rbegin() + 1;
          }
        }
      } catch (const std::exception& e) {
        KLLM_LOG_WARNING << fmt::format("Failed to parse {}: {}", index_path, e.what());
      }
    }
  }

  return default_value;
}

// DeepSeekV4 shares the DeepSeekV3 MLA/MoE machinery but replaces the DSA attention
// with DSv4 attention (plus MHC and DSpark), so it derives from DeepSeekV3Config.
struct DeepSeekV4Config : public DeepSeekV3Config {
  virtual ~DeepSeekV4Config() {}

  Dsv4AttnConfig dsv4_attn_config;

  MhcConfig mhc_config;

  DsparkConfig dspark_config;
};

}  // namespace ksana_llm
