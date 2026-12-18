/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "configure/schedule_config_parser.h"

namespace ksana_llm {

// The layer layout of deepseek dsa layer.
class DsaLayerCacheLayout : public BaseLayerCacheLayout {
 public:
  DsaLayerCacheLayout() {}
  virtual ~DsaLayerCacheLayout() {}

  size_t indexer_k_offset = 0;
  size_t indexer_v_offset = 0;
  size_t attention_k_offset = 0;
  size_t attention_v_offset = 0;
};

// The cache layout of DeepSeek Sparse MLA.
class DsaBlockCacheLayout : public BaseBlockCacheLayout {
 public:
  DsaBlockCacheLayout() {}
  DsaBlockCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                      const RuntimeConfig& runtime_config) {
    Initialize(model_config, pipeline_config, runtime_config);
  }
  virtual ~DsaBlockCacheLayout() {}

  virtual size_t GetBlockCacheSize() override { return block_cache_size_; }

  virtual size_t GetLayerNumPerBlock() override { return layer_cache_layouts_.size(); }

  virtual KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (layer_index < 0 || layer_index >= static_cast<int>(layer_cache_layouts_.size())) {
      throw std::runtime_error(fmt::format("DsaBlockCacheLayout: The layer_index {} is exceed layerlayout_size {}.",
                                           layer_index, layer_cache_layouts_.size()));
    }
    const auto& layer = layer_cache_layouts_[layer_index];
    if (kv_cache_type == "attention") {
      return {layer->attention_k_offset, layer->attention_v_offset};
    }
    // kv_cache_type == "indexer"
    return {layer->indexer_k_offset, layer->indexer_v_offset};
  }

  // indexer (lower offset) is processed before attention (higher offset),
  // matching the layout creation order in InitializeKVCacheConfigs.
  virtual std::vector<std::string> GetActiveKvCacheTypes() override { return {"indexer", "attention"}; }

  // calc the block cache layout, invoked only once.
  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    // all layers including mtp.
    const size_t node_layer_num = ComputeNodeLayerNum(model_config, pipeline_config);

    size_t dsa_layer_base_offset = 0;
    for (size_t layer_index = 0; layer_index < node_layer_num; ++layer_index) {
      std::shared_ptr<DsaLayerCacheLayout> mla_layer_cache_layout = std::make_shared<DsaLayerCacheLayout>();
      mla_layer_cache_layout->base_offset = dsa_layer_base_offset;
      mla_layer_cache_layout->layer_index = layer_index;

      if (!model_config.IsFullLayer(static_cast<uint32_t>(pipeline_config.lower_layer_idx + layer_index))) {
        mla_layer_cache_layout->indexer_k_offset = 0;
        mla_layer_cache_layout->indexer_v_offset = 0;
        mla_layer_cache_layout->attention_k_offset = 0;
        mla_layer_cache_layout->attention_v_offset = 0;
        mla_layer_cache_layout->cache_size = 0;
      } else {
        InitLayerCacheLayout(model_config, runtime_config, mla_layer_cache_layout);
        dsa_layer_base_offset += mla_layer_cache_layout->cache_size;
      }

      layer_cache_layouts_.push_back(mla_layer_cache_layout);
    }
    block_cache_size_ = dsa_layer_base_offset;
  }

 private:
  void InitLayerCacheLayout(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config,
                            std::shared_ptr<DsaLayerCacheLayout> dsa_layer_cache_layout) {
    // The indexer part.
    // Always quant to fp8_e4m3
    const DataType indexer_kv_cache_dtype = TYPE_FP8_E4M3;

    // the indexer cache layout is:
    // [key:
    //         block_token_num x index_head_dim (fp8 quant)]
    // [value:
    //         block_token_num x index_head_dim / 128 (fp32 scale)}]
    constexpr size_t QUANT_BLOCK_SIZE = 128;
    const size_t key_head_bytes = model_config.dsa->index_head_dim * GetTypeSize(indexer_kv_cache_dtype);
    const size_t value_head_bytes = model_config.dsa->index_head_dim / QUANT_BLOCK_SIZE * GetTypeSize(TYPE_FP32);

    // mla have only one head.
    size_t block_token_num = runtime_config.attn_backend_config.block_token_num;
    size_t indexer_cache_size = (key_head_bytes + value_head_bytes) * block_token_num;

    dsa_layer_cache_layout->indexer_k_offset = dsa_layer_cache_layout->base_offset;
    dsa_layer_cache_layout->indexer_v_offset =
        dsa_layer_cache_layout->indexer_k_offset + block_token_num * key_head_bytes;

    // The mla part.
    size_t key_value_head_bytes;
    const DataType& mla_kv_cache_dtype = runtime_config.attn_backend_config.kv_cache_dtype;
    // Snapshot the decision so the row width this layout was sized with is recorded here. The layers still read
    // the process-wide switch; Glm5Int8KvResolve warns if it is re-resolved after this point, which is what keeps
    // the two views consistent. Wiring the layers onto this member is a follow-up, so do not read it as done.
    is_int8_mixed_ =
        Glm5Int8KvEnabled() && Glm5Int8MixedApplies(model_config.mla->kv_lora_rank, model_config.mla->qk_rope_head_dim);
    if (is_int8_mixed_) {
      // [int8 latent | fp32 scales]. Rope is absent. The block still holds every
      // layer; only this attention region shrinks.
      key_value_head_bytes = Glm5Int8MixedTokenBytes(model_config.mla->kv_lora_rank);
    } else if (mla_kv_cache_dtype == TYPE_FP8_DS_MLA) {
      // the layer cache layout is:
      // [key/value:
      //             block_token_num x (kv_lora_rank<fp8 quant> +
      //                                kv_lora_rank / 128<fp32 scale> +
      //                                qk_rope_head_dim)]
      constexpr size_t QUANT_BLOCK_SIZE = 128;
      key_value_head_bytes = model_config.mla->kv_lora_rank * GetTypeSize(TYPE_FP8_E4M3) +
                             model_config.mla->kv_lora_rank / QUANT_BLOCK_SIZE * GetTypeSize(TYPE_FP32) +
                             model_config.mla->qk_rope_head_dim * GetTypeSize(model_config.weight_data_type);
    } else {
      // The memory layout is:
      // [key/value:
      //             block_token_num x (kv_lora_rank +
      //                                qk_rope_head_dim)]
      key_value_head_bytes =
          (model_config.mla->kv_lora_rank + model_config.mla->qk_rope_head_dim) * GetTypeSize(mla_kv_cache_dtype);
    }

    // mla have only one head.
    size_t attention_cache_size = key_value_head_bytes * runtime_config.attn_backend_config.block_token_num;
#ifdef ENABLE_KUNLUN
    // On Kunlun GLM-5.3-Flash int8 mixed mode, attention reads/writes the flat sidecar pool
    // (InstallGlm5Int8AttentionPool), so reserving attention bytes inside the main KV block wastes ~80%
    // of the main pool. Keep attention_k_offset > 0 so DSA layers stay distinguishable from KDA layers,
    // and zero attention_cache_size in the main pool while folding the sidecar cost into CalculateBlockNumber.
    if (is_int8_mixed_ && model_config.type == "glm5_next") {
      attention_cache_size = 0;
    }
#endif

    // The key and value used same offset.
    dsa_layer_cache_layout->attention_k_offset = dsa_layer_cache_layout->base_offset + indexer_cache_size;
    dsa_layer_cache_layout->attention_v_offset = dsa_layer_cache_layout->attention_k_offset;

    dsa_layer_cache_layout->cache_size = indexer_cache_size + attention_cache_size;
  }

 private:
  size_t block_cache_size_ = 0;
  // Snapshot of the GLM5 int8 mixed-cache decision, taken while sizing the layers. Everything downstream reads
  // this instead of the process-wide switch, so the row width always matches what was allocated.
  bool is_int8_mixed_ = false;
  std::vector<std::shared_ptr<DsaLayerCacheLayout>> layer_cache_layouts_;
};

// The model-level cache layout for DSA, registers DsaBlockCacheLayout under "kv-cache".
class DsaModelCacheLayout : public BaseModelCacheLayout {
 public:
  DsaModelCacheLayout() { RegisterBlockCacheLayout("kv-cache", std::make_shared<DsaBlockCacheLayout>()); }
  DsaModelCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                      const RuntimeConfig& runtime_config) {
    RegisterBlockCacheLayout("kv-cache",
                             std::make_shared<DsaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
  }
  virtual ~DsaModelCacheLayout() {}

  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    RegisterBlockCacheLayout("kv-cache",
                             std::make_shared<DsaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
  }
};

}  // namespace ksana_llm
