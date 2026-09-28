/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/base_model_config_parser.h"
#include "models/deepseek_v4/deepseek_v4_config_parser.h"
#include "models/deepseek_v41/deepseek_v41_config.h"

namespace ksana_llm {

// Model config parser for deepseek_v4.1.
class DeepSeekV41ConfigParser : public DeepSeekV4ConfigParser {
 public:
  // Parse config from config.json
  virtual Status ParseModelConfig(const nlohmann::json &config_json,
                                 const ParallelismBasicConfig &parallel_basic_config, const std::string &model_dir,
                                 std::shared_ptr<BaseModelConfig> &model_config) override;

 private:
  // Flatten the nested `text_config` into a single json object, lifting the top-level keys that sit
  // outside it (special-token ids, quantization_config, dtype). Returns `config_json` unchanged when
  // there is no nested text_config (already-flat configs).
  static nlohmann::json FlattenTextConfig(const nlohmann::json &config_json);

  // Parse the Engram (n-gram hash memory) section.
  static Status ParseEngramConfig(const nlohmann::json &config_json, std::shared_ptr<DeepSeekV41Config> config);

  // Parse the V4.1-specific attention section.
  static Status ParseDsv41AttnConfig(const nlohmann::json &config_json, std::shared_ptr<DeepSeekV41Config> config);
};

}  // namespace ksana_llm
