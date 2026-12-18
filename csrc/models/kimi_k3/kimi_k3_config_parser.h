/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/deepseek_v3/deepseek_v3_config_parser.h"
#include "models/kimi_k3/kimi_k3_config.h"

namespace ksana_llm {

// Model config parser for kimi_k3 (executor process).
class KimiK3ConfigParser : public BaseModelConfigParser {
 public:
  // Parse config from config.json
  virtual Status ParseModelConfig(const nlohmann::json &config_json,
                                  const ParallelismBasicConfig &parallel_basic_config, const std::string &model_dir,
                                  std::shared_ptr<BaseModelConfig> &model_config) override;

 private:
  // Parse quant config
  Status ParseQuantConfig(const nlohmann::json &config_json, std::shared_ptr<KimiK3Config> kimi_k3_config,
                          const std::string &yaml_weight_quant_method, const std::string &yaml_gptq_backend);
};
}  // namespace ksana_llm
