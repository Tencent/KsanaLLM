/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/qwen3_5/qwen3_5_config_parser.h"
#include "models/qwen3_5_moe/qwen3_5_moe_config.h"

namespace ksana_llm {

// Qwen3.5-MoE/3.6-MoE config parser：继承 Dense parser 解析主干，再叠加 MoE 字段。
class Qwen3_5MoeConfigParser : public Qwen3_5ConfigParser {
 public:
  Qwen3_5MoeConfigParser() = default;
  virtual ~Qwen3_5MoeConfigParser() override = default;

  virtual Status ParseModelConfig(const nlohmann::json& config_json,
                                  const ParallelismBasicConfig& parallel_basic_config,
                                  const std::string& model_dir,
                                  std::shared_ptr<BaseModelConfig>& model_config) override;

 protected:
  std::shared_ptr<Qwen3_5Config> CreateConfig() override { return std::make_shared<Qwen3_5MoeConfig>(); }
};

}  // namespace ksana_llm
