/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "cache_manager/cache_layout/cache_layout_factory.h"
#include "configure/environment.h"
#include "configure/schedule_config_parser.h"

namespace ksana_llm {

inline std::shared_ptr<BaseModelCacheLayout> GetTestModelCacheLayout(std::shared_ptr<Environment> env) {
  auto base_cfg = env->GetBaseModelConfig();
  PipelineConfig pipeline_config;
  env->GetPipelineConfig(pipeline_config);
  RuntimeConfig runtime_config;
  env->GetRuntimeConfig(runtime_config);
  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*base_cfg, runtime_config);
  layout->Initialize(*base_cfg, pipeline_config, runtime_config);
  return layout;
}

}  // namespace ksana_llm
