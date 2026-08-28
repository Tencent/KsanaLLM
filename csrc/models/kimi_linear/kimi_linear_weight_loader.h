/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <unordered_map>

#include "models/deepseek_v3/deepseek_v3_weight_loader.h"
#include "models/kimi_linear/kimi_linear_config.h"

namespace ksana_llm {

class KimiLinearWeightLoader final : public DeepSeekV3WeightLoader {
 public:
  KimiLinearWeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                         std::shared_ptr<Environment> env,
                         std::shared_ptr<Context> context);

 protected:
  bool TryProcessCustomWeight(
      const std::string& name, const Tensor& host_tensor, int dev_rank,
      std::unordered_map<std::string, Tensor>& device_weights) override;

 private:
  // Cache the checked derived config once; every weight callback otherwise
  // repeated the same dynamic cast and model-type defence.
  std::shared_ptr<KimiLinearConfig> config_;
};

}  // namespace ksana_llm
