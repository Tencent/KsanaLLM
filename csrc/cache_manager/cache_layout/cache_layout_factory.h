/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/deepseek_v4_cache_layout.h"
#include "cache_manager/cache_layout/dsa_cache_layout.h"
#include "cache_manager/cache_layout/mamba_cache_layout.h"
#include "cache_manager/cache_layout/mha_cache_layout.h"
#include "cache_manager/cache_layout/mla_cache_layout.h"

namespace ksana_llm {

// The factory class used to create model-level cache layout.
class CacheLayoutFactory {
 public:
  // Config-based overload: derives the attention flags from BaseModelConfig.
  // This is the single place that maps sub-config pointers to layout flags.
  // The linear-attn branch uses the config-aware MambaModelCacheLayout ctor so the
  // kv-cache placeholder matches RegisterLayouts (Mla vs Mha) before Initialize.
  static std::shared_ptr<BaseModelCacheLayout> CreateModelCacheLayout(const BaseModelConfig& model_config) {
    if (model_config.dsv4_attn != nullptr) {
      return std::make_shared<DeepSeekV4ModelCacheLayout>();
    }
    if (model_config.dsa != nullptr) {
      return std::make_shared<DsaModelCacheLayout>();
    }
    if (model_config.use_linear_attn) {
      return std::make_shared<MambaModelCacheLayout>(model_config);
    }
    if (model_config.mla != nullptr) {
      return std::make_shared<MlaModelCacheLayout>();
    }
    return std::make_shared<MhaModelCacheLayout>();
  }

  // Flags-based overload for callers that already have the flags at hand (e.g. tests).
  static std::shared_ptr<BaseModelCacheLayout> CreateModelCacheLayout(bool use_dsv4_attn, bool use_dsa,
                                                                      bool use_linear_attn, bool use_mla) {
    if (use_dsv4_attn) {
      return std::make_shared<DeepSeekV4ModelCacheLayout>();
    }
    if (use_dsa) {
      return std::make_shared<DsaModelCacheLayout>();
    }
    if (use_linear_attn) {
      KLLM_CHECK_WITH_INFO(!use_dsv4_attn && !use_dsa,
                           "linear-attention hybrid model with dsv4/dsa attention is not supported");
      return std::make_shared<MambaModelCacheLayout>();
    }
    if (use_mla) {
      return std::make_shared<MlaModelCacheLayout>();
    }
    return std::make_shared<MhaModelCacheLayout>();
  }
};

}  // namespace ksana_llm
