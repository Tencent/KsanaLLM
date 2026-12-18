/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "configure/dflash_config.h"
#include "models/base/base_model_config.h"
#include "models/base/layer_creation_context.h"

namespace ksana_llm {

// Adapt the HuggingFace DFlash config to the model-independent fields consumed
// by Ksana modules.  The object must outlive every DFlash LayerCreationContext.
std::shared_ptr<BaseModelConfig> CreateDFlashBaseModelConfig(const DFlashConfig& config);

// Derive the auxiliary model's runtime/pipeline configuration without
// inheriting target-only attention semantics (notably FP8 KV and 40-layer
// pipeline ranges).  Physical cache block bytes remain unchanged because the
// draft and target share allocator blocks through DFlashModelCacheLayoutView.
RuntimeConfig CreateDFlashRuntimeConfig(const RuntimeConfig& target_runtime);
PipelineConfig CreateDFlashPipelineConfig(const DFlashConfig& config, const PipelineConfig& target_pipeline);

// Applies the checkpoint's per-layer attention policy. Full-attention layers
// are unbounded and bidirectional; sliding-attention layers are causal.
Status ConfigureDFlashAttentionLayer(const DFlashConfig& config, size_t layer_idx,
                                     ModelCreationConfig* creation_config);

}  // namespace ksana_llm
