/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>

#include "models/qwen3_5/qwen3_5_config.h"
#include "models/qwen3_5_moe/qwen3_5_moe_config_parser.h"
#include "models/qwen4_exp/qwen4_exp_config.h"

namespace ksana_llm {

// Qwen4-Exp (Qwen3.8-Flash-Next) config parser：继承 Qwen35MoeConfigParser 拿到
// GDN + FA + MoE + FP8 + MTP 全套解析，仅增量解析 hyper_connection / PLE / QSA。
class Qwen4ExpConfigParser : public Qwen35MoeConfigParser {
 public:
  Qwen4ExpConfigParser() = default;
  ~Qwen4ExpConfigParser() override = default;

  Status ParseModelConfig(const nlohmann::json& config_json, const ParallelismBasicConfig& parallel_basic_config,
                          const std::string& model_dir, std::shared_ptr<BaseModelConfig>& model_config) override;

 protected:
  // 覆写以返回 Qwen4ExpConfig，避免切片复制。
  std::shared_ptr<Qwen35Config> CreateConfig() override { return std::make_shared<Qwen4ExpConfig>(); }
};

}  // namespace ksana_llm
