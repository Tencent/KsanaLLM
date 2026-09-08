/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <cstddef>

#include "cache_manager/cache_layout/base_cache_layout.h"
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
  MambaModelCacheLayout() {
    RegisterBlockCacheLayout("kv-cache", std::make_shared<MhaBlockCacheLayout>());
    RegisterBlockCacheLayout("mamba-state", std::make_shared<MambaBlockCacheLayout>(0));
  }
  explicit MambaModelCacheLayout(const BaseModelConfig& model_config) {
    if (model_config.mla != nullptr) {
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
    // --- "kv-cache"：FA。混合模型的 FA 层是标准 MHA/MLA，复用通用 BlockCacheLayout
    // （不假定 MHA，MLA 层走 Mla 布局）；linear-attn 内部逐层布局是模型侧
    // linear-attn 布局的职责（待实现）。----
    if (model_config.mla != nullptr) {
      RegisterBlockCacheLayout("kv-cache",
                               std::make_shared<MlaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
    } else {
      RegisterBlockCacheLayout("kv-cache",
                               std::make_shared<MhaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
    }

    // --- "mamba-state"：(conv + recurrent) ----------------------
    if (model_config.kimi_linear != nullptr && !model_config.kimi_linear->kda_layers.empty()) {
      RegisterBlockCacheLayout("mamba-state",
                               std::make_shared<KDAStateLayout>(model_config, pipeline_config, runtime_config));
    } else if (model_config.gdn != nullptr &&
               (!model_config.gdn->full_attention_layers.empty() || model_config.gdn->num_key_heads > 0)) {
      // Qwen3.5/3.6 GDN（use_linear_attn 且非 KDA）：state 池自管，这里只注册
      // 静态几何供 meta 消费（KDAStateLayout 同链路）。
      RegisterBlockCacheLayout("mamba-state",
                               std::make_shared<GdnBlockLayout>(model_config, pipeline_config, runtime_config));
    } else {
      RegisterBlockCacheLayout("mamba-state", std::make_shared<MambaBlockCacheLayout>(0));
    }
  }
};

}  // namespace ksana_llm
