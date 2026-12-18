/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <cstddef>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/dsa_cache_layout.h"
#include "cache_manager/cache_layout/dsa_kpool_cache_layout.h"
#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "cache_manager/cache_layout/kda_cache_layout.h"
#include "cache_manager/cache_layout/mha_cache_layout.h"
#include "cache_manager/cache_layout/mla_cache_layout.h"
#include "configure/schedule_config_parser.h"
#include "utils/logger.h"

namespace ksana_llm {

class MambaBlockCacheLayout : public BaseBlockCacheLayout {
 public:
  explicit MambaBlockCacheLayout(size_t block_cache_size) : block_cache_size_(block_cache_size) {}
  MambaBlockCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                        const RuntimeConfig& runtime_config) {
    Initialize(model_config, pipeline_config, runtime_config);
  }
  virtual ~MambaBlockCacheLayout() {}

  size_t GetBlockCacheSize() override { return block_cache_size_; }

  size_t GetLayerNumPerBlock() override { return 0; }

  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    block_cache_size_ = 0;
  }

 private:
  size_t block_cache_size_ = 0;
};

// 混合 LA 模型的 model 级布局：kv-cache 与 mamba-state 均无条件注册。
class MambaModelCacheLayout : public BaseModelCacheLayout {
 public:
  // 无配置路径（executor）：只注册存在性，真实尺寸由 engine 侧提供。
  // use_dsa_kpool：linear-attn + dsa-kpool 混合模型，kv-cache 走 DSA 布局并额外注册 tail-cache。
  explicit MambaModelCacheLayout(bool use_dsa_kpool = false) {
    if (use_dsa_kpool) {
      RegisterBlockCacheLayout("kv-cache", std::make_shared<DsaBlockCacheLayout>());
      RegisterBlockCacheLayout("tail-cache", std::make_shared<DsaKpoolTailCacheLayout>());
    } else {
      RegisterBlockCacheLayout("kv-cache", std::make_shared<MhaBlockCacheLayout>());
    }
    RegisterBlockCacheLayout("mamba-state", std::make_shared<MambaBlockCacheLayout>(0));
  }
  explicit MambaModelCacheLayout(const BaseModelConfig& model_config) {
    if (model_config.dsa != nullptr) {
      KLLM_CHECK_WITH_INFO(model_config.dsa->index_kpool > 1,
                           "MambaModelCacheLayout expects dsa->index_kpool > 1 when dsa is set");
      RegisterBlockCacheLayout("kv-cache", std::make_shared<DsaBlockCacheLayout>());
      RegisterBlockCacheLayout("tail-cache", std::make_shared<DsaKpoolTailCacheLayout>());
    } else if (model_config.mla != nullptr) {
      RegisterBlockCacheLayout("kv-cache", std::make_shared<MlaBlockCacheLayout>());
    } else {
      RegisterBlockCacheLayout("kv-cache", std::make_shared<MhaBlockCacheLayout>());
    }
    RegisterBlockCacheLayout("mamba-state", std::make_shared<MambaBlockCacheLayout>(0));
  }
  MambaModelCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                        const RuntimeConfig& runtime_config) {
    RegisterLayouts(model_config, pipeline_config, runtime_config);
  }
  virtual ~MambaModelCacheLayout() {}

  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    RegisterLayouts(model_config, pipeline_config, runtime_config);
  }

 private:
  void RegisterLayouts(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                       const RuntimeConfig& runtime_config) {
    // --- "kv-cache"：DSA kpool or standard MHA/MLA ---
    if (model_config.dsa != nullptr) {
      KLLM_CHECK_WITH_INFO(model_config.dsa->index_kpool > 1,
                           "MambaModelCacheLayout expects dsa->index_kpool > 1 when dsa is set");
      RegisterBlockCacheLayout("kv-cache",
                               std::make_shared<DsaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
      RegisterBlockCacheLayout(
          "tail-cache", std::make_shared<DsaKpoolTailCacheLayout>(model_config, pipeline_config, runtime_config));
    } else if (model_config.mla != nullptr) {
      RegisterBlockCacheLayout("kv-cache",
                               std::make_shared<MlaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
    } else {
      RegisterBlockCacheLayout("kv-cache",
                               std::make_shared<MhaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
    }

    // --- "mamba-state"：(conv + recurrent) ----------------------
    // linear-attn 模型各一套 state 几何（本类只在 use_linear_attn 时构造）：KDA(Kimi)/GDN(state 池自管)/空占位。
    if (model_config.kimi_linear != nullptr && !model_config.kimi_linear->kda_layers.empty()) {
      RegisterBlockCacheLayout("mamba-state",
                               std::make_shared<KDAStateLayout>(model_config, pipeline_config, runtime_config));
    } else if (model_config.gdn != nullptr) {
      RegisterBlockCacheLayout("mamba-state",
                               std::make_shared<GdnBlockLayout>(model_config, pipeline_config, runtime_config));
    } else {
      RegisterBlockCacheLayout("mamba-state", std::make_shared<MambaBlockCacheLayout>(0));
    }

    // "SWA-cache" 池 = state 快照槽：无条件注册（门控会让 KV 分配踩空）；KDA 无 is_snapshot，块与 working 同几何。
    if (model_config.gdn != nullptr) {
      RegisterBlockCacheLayout("SWA-cache", std::make_shared<GdnBlockLayout>(model_config, pipeline_config,
                                                                             runtime_config, /*is_snapshot=*/true));
    } else if (model_config.kimi_linear != nullptr && !model_config.kimi_linear->kda_layers.empty()) {
      RegisterBlockCacheLayout("SWA-cache",
                               std::make_shared<KDAStateLayout>(model_config, pipeline_config, runtime_config));
    }
  }
};

}  // namespace ksana_llm
