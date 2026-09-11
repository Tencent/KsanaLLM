/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "cache_manager/cache_layout/dsa_cache_layout.h"
#include "configure/environment.h"
#include "configure/schedule_config_parser.h"

namespace ksana_llm {

// The per-layer tail cache layout for DSA kpool.
// Stores tokens that cannot be compressed yet (fewer than index_kpool accumulated).
// Each layer holds two equal-sized regions:
//   k_offset    : tail_token_num * index_head_dim * sizeof(weight_data_type)
//   score_offset: tail_token_num * index_head_dim * sizeof(weight_data_type)
// where tail_token_num = index_kpool - 1 + GetDecodeTokenNumThreshold().
class DsaKpoolTailLayerCacheLayout : public BaseLayerCacheLayout {
 public:
  DsaKpoolTailLayerCacheLayout() {}
  virtual ~DsaKpoolTailLayerCacheLayout() {}

  size_t k_offset = 0;
  size_t score_offset = 0;
};

// The block-level tail cache layout for DSA kpool.
class DsaKpoolTailCacheLayout : public BaseBlockCacheLayout {
 public:
  DsaKpoolTailCacheLayout() {}
  DsaKpoolTailCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                          const RuntimeConfig& runtime_config) {
    Initialize(model_config, pipeline_config, runtime_config);
  }
  virtual ~DsaKpoolTailCacheLayout() {}

  virtual size_t GetBlockCacheSize() override { return block_cache_size_; }

  virtual KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (layer_index < 0 || layer_index >= static_cast<int>(layer_cache_layouts_.size())) {
      throw std::runtime_error(fmt::format("DsaKpoolTailCacheLayout: The layer_index {} is exceed layerlayout_size {}.",
                                           layer_index, layer_cache_layouts_.size()));
    }
    const auto& layer = layer_cache_layouts_[layer_index];
    if (kv_cache_type == "k") {
      return {layer->k_offset, layer->k_offset};
    }
    if (kv_cache_type == "score") {
      return {layer->score_offset, layer->score_offset};
    }
    throw std::runtime_error(
        fmt::format("DsaKpoolTailCacheLayout: kv_cache_type '{}' not supported (expected k / score).", kv_cache_type));
  }

  // Tail layout is not part of the main KV loop.
  virtual std::vector<std::string> GetActiveKvCacheTypes() override { return {}; }

  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    const bool predict_nextn =
        static_cast<int>(pipeline_config.lower_nextn_layer_idx) >= static_cast<int>(model_config.num_layer);
    const size_t node_nextn_layer_num =
        predict_nextn ? pipeline_config.upper_nextn_layer_idx - pipeline_config.lower_nextn_layer_idx + 1 : 0;
    const size_t node_layer_num =
        pipeline_config.upper_layer_idx - pipeline_config.lower_layer_idx + 1 + node_nextn_layer_num;

    const uint32_t index_kpool = model_config.dsa->index_kpool;
    // Tail holds (index_kpool - 1) unflushed tokens plus decode_token_num for spec decode.
    const size_t tail_token_num = static_cast<size_t>(index_kpool) - 1 + GetDecodeTokenNumThreshold();
    const size_t tail_region_size =
        tail_token_num * model_config.dsa->index_head_dim * GetTypeSize(model_config.weight_data_type);

    size_t layer_base_offset = 0;
    for (size_t layer_index = 0; layer_index < node_layer_num; ++layer_index) {
      auto layer_cache_layout = std::make_shared<DsaKpoolTailLayerCacheLayout>();
      layer_cache_layout->base_offset = layer_base_offset;
      layer_cache_layout->layer_index = static_cast<int32_t>(layer_index);

      if (!model_config.IsFullLayer(static_cast<uint32_t>(pipeline_config.lower_layer_idx + layer_index))) {
        layer_cache_layout->k_offset = 0;
        layer_cache_layout->score_offset = 0;
        layer_cache_layout->cache_size = 0;
      } else {
        layer_cache_layout->k_offset = layer_base_offset;
        layer_cache_layout->score_offset = layer_base_offset + tail_region_size;
        layer_cache_layout->cache_size = 2 * tail_region_size;
        layer_base_offset += layer_cache_layout->cache_size;
      }

      layer_cache_layouts_.push_back(layer_cache_layout);
    }
    block_cache_size_ = layer_base_offset;
  }

 private:
  size_t block_cache_size_ = 0;
  std::vector<std::shared_ptr<DsaKpoolTailLayerCacheLayout>> layer_cache_layouts_;
};

}  // namespace ksana_llm
