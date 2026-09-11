/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include "models/base/base_model_config_parser.h"
#include "models/glm5_next/glm5_next_config.h"

namespace ksana_llm {

class Glm5NextConfigParser : public BaseModelConfigParser {
 public:
  Status ParseModelConfig(const nlohmann::json& config_json, const ParallelismBasicConfig& parallel_basic_config,
                          const std::string& model_dir, std::shared_ptr<BaseModelConfig>& model_config) override;

 private:
  Status ParseQuantConfig(const nlohmann::json& config_json, std::shared_ptr<Glm5NextConfig> glm5_next_config,
                          const std::string& yaml_weight_quant_method, const std::string& yaml_gptq_backend);
};

}  // namespace ksana_llm
