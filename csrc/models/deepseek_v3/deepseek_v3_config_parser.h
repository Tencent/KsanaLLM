/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/base_model_config_parser.h"
#include "models/deepseek_v3/deepseek_v3_config.h"

namespace ksana_llm {

// Model config parser for deepseek_v3.
class DeepSeekV3ConfigParser : public BaseModelConfigParser {
 public:
  // Parse config from config.json
  virtual Status ParseModelConfig(const nlohmann::json &config_json,
                                  const ParallelismBasicConfig &parallel_basic_config, const std::string &model_dir,
                                  std::shared_ptr<BaseModelConfig> &model_config) override;

 protected:
  // Parse common fields into an already-created DeepSeekV3Config (or subclass).
  // Shared with KimiK3ConfigParser, which extends DeepSeekV3 with a few extra fields.
  Status ParseFields(const nlohmann::json &config_json, const ParallelismBasicConfig &parallel_basic_config,
                     const std::string &model_dir, std::shared_ptr<DeepSeekV3Config> config);

  // Parse quant config
  Status ParseQuantConfig(const nlohmann::json &quant_config_json, std::shared_ptr<DeepSeekV3Config> deepseek_v3_config,
                          const std::string &yaml_weight_quant_method, const std::string &yaml_gptq_backend);
};
}  // namespace ksana_llm
