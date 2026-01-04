/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include "models/base/base_model_config_parser.h"

namespace ksana_llm {

// Model config parser for bge-reranker-minicpm loader.
class BgeRerankerMinicpmConfigParser : public BaseModelConfigParser {
 public:
  // Parse config from config.json
  Status ParseModelConfig(const nlohmann::json &config_json, const ParallelismBasicConfig &parallel_basic_config,
                          const std::string &model_dir, std::shared_ptr<BaseModelConfig> &model_config) override;
};

}  // namespace ksana_llm
