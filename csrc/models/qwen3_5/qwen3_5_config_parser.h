/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/base_model_config_parser.h"
#include "models/qwen3_5/qwen3_5_config.h"

namespace ksana_llm {

// Qwen3.5/3.6 config parser。上游 PytorchConfigParser 已把 text_config 展平，
// 这里直接读顶层 config_json。
class Qwen35ConfigParser : public BaseModelConfigParser {
 public:
  Qwen35ConfigParser() = default;
  virtual ~Qwen35ConfigParser() override = default;

  virtual Status ParseModelConfig(const nlohmann::json &config_json,
                                  const ParallelismBasicConfig &parallel_basic_config, const std::string &model_dir,
                                  std::shared_ptr<BaseModelConfig> &model_config) override;

 protected:
  // MoE parser 继承后返回 Qwen35MoeConfig，避免切片复制。
  virtual std::shared_ptr<Qwen35Config> CreateConfig() { return std::make_shared<Qwen35Config>(); }
};

}  // namespace ksana_llm
