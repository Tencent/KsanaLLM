/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/mha_cache_layout.h"
#include "cache_manager/cache_layout/mla_cache_layout.h"
#include "configure/schedule_config_parser.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "models/llama/llama_model_config.h"

namespace ksana_llm {

// Target and Draft each own a pool so two attention geometries are not LCM-padded into one block.
// Target pool selection currently requires MLA; Draft pool uses FillEagle3DraftModelConfig (Llama-MHA).
class Eagle3SplitPoolModelCacheLayout : public BaseModelCacheLayout {
 public:
  Eagle3SplitPoolModelCacheLayout() {
    RegisterBlockCacheLayout("kv-cache", std::make_shared<MlaBlockCacheLayout>());
    RegisterBlockCacheLayout("draft-kv-cache", std::make_shared<MhaBlockCacheLayout>());
  }

  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    RegisterTargetPool(model_config, pipeline_config, runtime_config);
    RegisterDraftPool(model_config, pipeline_config, runtime_config);
  }

 private:
  void RegisterTargetPool(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                          const RuntimeConfig& runtime_config) {
    // Target KV excludes the logical nextn layer because that layer executes as
    // index N but its physical cache lives in the Draft-local pool.
    PipelineConfig target_pipeline_config = pipeline_config;
    target_pipeline_config.lower_nextn_layer_idx = -1;
    target_pipeline_config.upper_nextn_layer_idx = -1;
    RegisterBlockCacheLayout(
        "kv-cache", std::make_shared<MlaBlockCacheLayout>(model_config, target_pipeline_config, runtime_config));
  }

  void RegisterDraftPool(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                         const RuntimeConfig& runtime_config) {
    PipelineConfig draft_pipeline_config = pipeline_config;
    draft_pipeline_config.lower_layer_idx = 0;
    draft_pipeline_config.upper_layer_idx = 0;
    draft_pipeline_config.lower_nextn_layer_idx = -1;
    draft_pipeline_config.upper_nextn_layer_idx = -1;
    LlamaModelConfig draft_cfg;
    FillEagle3DraftModelConfig(model_config, draft_cfg);
    RegisterBlockCacheLayout("draft-kv-cache",
                             std::make_shared<MhaBlockCacheLayout>(draft_cfg, draft_pipeline_config, runtime_config));
  }
};

}  // namespace ksana_llm
