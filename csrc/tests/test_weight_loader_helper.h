/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "configure/environment.h"
#include "configure/context.h"
#include "model_loader/weight_loader/model_weight_loader.h"
#include "utils/singleton.h"

namespace ksana_llm {

inline std::shared_ptr<BaseWeight> LoadTestWeights(
    const BaseModelConfig& /*unused*/, const RuntimeConfig& /*unused*/,
    std::shared_ptr<Context> context) {
  auto model_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  ModelWeightLoader weight_loader(Singleton<Environment>::GetInstance(), context);
  auto dev_weight = std::make_shared<ModelWeight>();
  weight_loader.LoadWeight(model_cfg, dev_weight);
  return dev_weight;
}

}  // namespace ksana_llm
