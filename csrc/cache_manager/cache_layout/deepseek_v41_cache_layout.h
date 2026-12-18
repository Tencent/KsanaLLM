/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/deepseek_v4_cache_layout.h"
#include "configure/environment.h"
#include "configure/schedule_config_parser.h"
#include "utils/logger.h"

namespace ksana_llm {

// Parking ring width of C2.
inline uint32_t ComputeC2RingSize() {
  const size_t threshold = GetDecodeTokenNumThreshold();
  uint32_t ring_size = 2u;
  while (threshold > 1 && ring_size < static_cast<uint32_t>(threshold) + 2u) {
    ring_size <<= 1;
  }
  return ring_size;
}

// Only ratio-2 KV source layers own C2 state. The caller validates the config and layer index.
inline bool IsC2StateLayer(const BaseModelConfig& model_config, uint32_t global_layer) {
  return model_config.dsv4_attn->compress_ratios[global_layer] == 2u &&
         model_config.dsv41_attn->IsKvSourceLayer(global_layer);
}

// Count C2 state layers in this node's global layer range, including any MTP layers in the range.
inline size_t ComputeC2LayerNum(const BaseModelConfig& model_config, size_t layer_start_on_node,
                                size_t layer_num_on_node) {
  KLLM_CHECK(model_config.dsv41_attn && model_config.dsv4_attn);
  const size_t total_layer_num = model_config.dsv4_attn->compress_ratios.size();
  KLLM_CHECK(layer_start_on_node <= total_layer_num && layer_num_on_node <= total_layer_num - layer_start_on_node);
  size_t c2_layer_num = 0;
  for (size_t layer = 0; layer < layer_num_on_node; ++layer) {
    if (IsC2StateLayer(model_config, static_cast<uint32_t>(layer_start_on_node + layer))) {
      ++c2_layer_num;
    }
  }
  return c2_layer_num;
}

// The per-layer cache layout of a DeepSeek-V4.1 layer.
class DeepSeekV41LayerCacheLayout : public BaseLayerCacheLayout {
 public:
  DeepSeekV41LayerCacheLayout() {}
  virtual ~DeepSeekV41LayerCacheLayout() {}

  size_t indexer_k_offset = 0;
  size_t indexer_v_offset = 0;
  size_t attention_k_offset = 0;
  size_t attention_v_offset = 0;
};

// The block-level main KV cache layout for DeepSeek-V4.1.
// Per-layer regions are driven by the dsv41_attn source sets:
//   kv-source layer     : allocates a fresh [indexer | attention] pair — only
//                         kv-source layers store cache.
//   non-source layer    : allocates nothing; its indexer/attention offsets alias
//                         the previous layer's offsets, so reads reuse the most
//                         recent kv-source layer's cache regions.
//   ratio-0 layer       : no main-KV footprint; offsets point to the layer base.
class DeepSeekV41CacheLayout : public BaseBlockCacheLayout {
 public:
  DeepSeekV41CacheLayout() {}
  DeepSeekV41CacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                         const RuntimeConfig& runtime_config) {
    Initialize(model_config, pipeline_config, runtime_config);
  }
  virtual ~DeepSeekV41CacheLayout() {}

  virtual size_t GetBlockCacheSize() override { return block_cache_size_; }

  virtual size_t GetLayerNumPerBlock() override { return layer_cache_layouts_.size(); }

  virtual KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (layer_index < 0 || layer_index >= static_cast<int>(layer_cache_layouts_.size())) {
      throw std::runtime_error(fmt::format("DeepSeekV41CacheLayout: The layer_index {} exceeds layerlayout_size {}.",
                                           layer_index, layer_cache_layouts_.size()));
    }
    const auto& layer = layer_cache_layouts_[layer_index];
    if (kv_cache_type == "attention") {
      return {layer->attention_k_offset, layer->attention_v_offset};
    } else if (kv_cache_type == "indexer") {
      return {layer->indexer_k_offset, layer->indexer_v_offset};
    }
    throw std::runtime_error(
        fmt::format("DeepSeekV41CacheLayout: kv_cache_type '{}' not supported (only 'indexer' and 'attention' are "
                    "expected).",
                    kv_cache_type));
  }

  // indexer (lower offset) is processed before attention (higher offset),
  // matching the layout creation order in InitializeKVCacheConfigs.
  virtual std::vector<std::string> GetActiveKvCacheTypes() override { return {"indexer", "attention"}; }

  // Per-layer prefix sum over this node's local layers; back() == block_cache_size_.
  // Initialize() advances layer_base_offset by each layer's cache_size, so entry i is
  // local layer i's base offset and the deltas are its sizes.
  //
  // pd_v2 needs this because a V4.1 block has no uniform per-layer stride: only kv-source
  // layers own bytes (ratio 2 and ratio 1 differ in size), while non-source and ratio-0
  // layers contribute 0. A zero-size layer makes the dispatcher skip it.
  virtual std::vector<uint64_t> GetLayerBaseOffsets() override {
    // Before Initialize there is no table. The contract makes EMPTY the "no table, fall back"
    // sentinel, so return that instead of a one-element {block_cache_size_}: a degenerate table
    // is not empty, and a caller that only checks empty() would take it for a real table.
    if (layer_cache_layouts_.empty()) {
      return {};
    }
    std::vector<uint64_t> offsets;
    offsets.reserve(layer_cache_layouts_.size() + 1);
    for (const auto& layer : layer_cache_layouts_) {
      offsets.push_back(static_cast<uint64_t>(layer->base_offset));
    }
    offsets.push_back(static_cast<uint64_t>(block_cache_size_));
    return offsets;
  }

  // Calculate the block cache layout; invoked only once.
  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    // All layers including MTP.
    const size_t node_layer_num = ComputeNodeLayerNum(model_config, pipeline_config);

    size_t layer_base_offset = 0;
    std::shared_ptr<DeepSeekV41LayerCacheLayout> prev_layer_cache_layout;
    for (size_t layer_index = pipeline_config.lower_layer_idx;
         layer_index < (pipeline_config.lower_layer_idx + node_layer_num); ++layer_index) {
      auto layer_cache_layout = std::make_shared<DeepSeekV41LayerCacheLayout>();
      layer_cache_layout->base_offset = layer_base_offset;
      layer_cache_layout->layer_index = static_cast<int32_t>(layer_index);

      InitLayerCacheLayout(model_config, runtime_config, layer_cache_layout, prev_layer_cache_layout);
      layer_base_offset += layer_cache_layout->cache_size;

      layer_cache_layouts_.push_back(layer_cache_layout);
      prev_layer_cache_layout = layer_cache_layout;
    }
    block_cache_size_ = layer_base_offset;
  }

 private:
  // Compute the indexer and attention offsets/sizes for a single layer.
  // Source layers allocate fresh regions; non-source layers reuse the previous
  // layer's offsets (offset aliasing, cache_size = 0).
  void InitLayerCacheLayout(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config,
                            const std::shared_ptr<DeepSeekV41LayerCacheLayout>& layer_cache_layout,
                            const std::shared_ptr<DeepSeekV41LayerCacheLayout>& prev_layer_cache_layout) {
    const size_t layer_index = static_cast<size_t>(layer_cache_layout->layer_index);
    const auto* dsv41_cfg = model_config.dsv41_attn;
    KLLM_CHECK_WITH_INFO(dsv41_cfg != nullptr, "DeepSeekV41CacheLayout requires a dsv41_attn config");
    KLLM_CHECK_WITH_INFO(model_config.dsv4_attn != nullptr,
                         "DeepSeekV41CacheLayout requires a dsv4_attn config (dsv41 implies dsv4)");

    const size_t block_token_num = runtime_config.attn_backend_config.block_token_num;
    const uint32_t compress_ratio = model_config.dsv4_attn->compress_ratios[layer_index];
    const size_t compressed_block_token_num = compress_ratio == 0 ? 0 : block_token_num / compress_ratio;

    if (compress_ratio == 0) {
      layer_cache_layout->indexer_k_offset = layer_cache_layout->base_offset;
      layer_cache_layout->indexer_v_offset = layer_cache_layout->base_offset;
      layer_cache_layout->attention_k_offset = layer_cache_layout->base_offset;
      layer_cache_layout->attention_v_offset = layer_cache_layout->base_offset;
      layer_cache_layout->cache_size = 0;
      return;
    }

    // Non-source layers reuse the previous layer's regions: inherit its offsets
    // by default and only overwrite them when this layer allocates.
    if (prev_layer_cache_layout) {
      layer_cache_layout->indexer_k_offset = prev_layer_cache_layout->indexer_k_offset;
      layer_cache_layout->indexer_v_offset = prev_layer_cache_layout->indexer_v_offset;
      layer_cache_layout->attention_k_offset = prev_layer_cache_layout->attention_k_offset;
      layer_cache_layout->attention_v_offset = prev_layer_cache_layout->attention_v_offset;
    }

    if (!dsv41_cfg->IsKvSourceLayer(static_cast<uint32_t>(layer_index))) {
      // Pure reuse layer: the inherited offsets alias the most recent source
      // layer's regions; cache_size is explicitly 0.
      layer_cache_layout->cache_size = 0;

      KLLM_LOG_DEBUG << fmt::format(
          "DeepSeekV41 layer {} kv-cache layout: non-source, reuse indexer=[{},{}] attn=[{},{}]", layer_index,
          layer_cache_layout->indexer_k_offset, layer_cache_layout->indexer_v_offset,
          layer_cache_layout->attention_k_offset, layer_cache_layout->attention_v_offset);
      return;
    }

    // ---- Indexer part ----
    size_t indexer_key_bytes = 0;
    size_t indexer_value_bytes = 0;
    ComputeIndexerCacheSize(model_config, compressed_block_token_num, indexer_key_bytes, indexer_value_bytes);
    layer_cache_layout->indexer_k_offset = layer_cache_layout->base_offset;
    layer_cache_layout->indexer_v_offset = layer_cache_layout->indexer_k_offset + indexer_key_bytes;
    const size_t indexer_cache_size = indexer_key_bytes + indexer_value_bytes;

    // ---- Attention (MLA) part ----
    const DataType& mla_kv_cache_dtype = runtime_config.attn_backend_config.kv_cache_dtype;
    const size_t attention_cache_size =
        ComputeKeyValueHeadBytes(model_config, mla_kv_cache_dtype, compressed_block_token_num);

    // The key and value share the same offset (MLA property).
    layer_cache_layout->attention_k_offset = layer_cache_layout->base_offset + indexer_cache_size;
    layer_cache_layout->attention_v_offset = layer_cache_layout->attention_k_offset;

    layer_cache_layout->cache_size = indexer_cache_size + attention_cache_size;

    KLLM_LOG_DEBUG << fmt::format(
        "DeepSeekV41 layer {} kv-cache layout: indexer=[{},{}) attn=[{},{}) cache_size={}", layer_index,
        layer_cache_layout->indexer_k_offset, layer_cache_layout->indexer_k_offset + indexer_cache_size,
        layer_cache_layout->attention_k_offset, layer_cache_layout->attention_k_offset + attention_cache_size,
        layer_cache_layout->cache_size);
  }

 private:
  size_t block_cache_size_ = 0;
  std::vector<std::shared_ptr<DeepSeekV41LayerCacheLayout>> layer_cache_layouts_;
};

// The per-layer SWA cache layout of a DeepSeek-V4.1 layer (MLA: K/V share offset).
class DeepSeekV41SwaLayerCacheLayout : public BaseLayerCacheLayout {
 public:
  DeepSeekV41SwaLayerCacheLayout() {}
  virtual ~DeepSeekV41SwaLayerCacheLayout() {}

  size_t swa_k_offset = 0;
  size_t swa_v_offset = 0;
};

// The block-level SWA cache layout for DeepSeek-V4.1.
// one SWA block is just all layers' full-size MLA SWA regions concatenated:
//   [swa_0 | swa_1 | ... | swa_N-1]
// All layers (source or not, MTP included) are uniformly sized, so a single
// base + fixed stride addressing works.
class DeepSeekV41SwaCacheLayout : public BaseBlockCacheLayout {
 public:
  DeepSeekV41SwaCacheLayout() {}
  DeepSeekV41SwaCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                            const RuntimeConfig& runtime_config) {
    Initialize(model_config, pipeline_config, runtime_config);
  }
  virtual ~DeepSeekV41SwaCacheLayout() {}

  virtual size_t GetBlockCacheSize() override { return block_cache_size_; }

  virtual size_t GetLayerNumPerBlock() override { return layer_cache_layouts_.size(); }

  virtual KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (layer_index < 0 || layer_index >= static_cast<int>(layer_cache_layouts_.size())) {
      throw std::runtime_error(fmt::format("DeepSeekV41SwaCacheLayout: The layer_index {} exceeds layerlayout_size {}.",
                                           layer_index, layer_cache_layouts_.size()));
    }
    if (kv_cache_type == "swa") {
      const auto& layer = layer_cache_layouts_[layer_index];
      return {layer->swa_k_offset, layer->swa_v_offset};
    }
    throw std::runtime_error(
        fmt::format("DeepSeekV41SwaCacheLayout: kv_cache_type '{}' not supported (only "
                    "'swa' is expected).",
                    kv_cache_type));
  }

  virtual std::vector<std::string> GetActiveKvCacheTypes() override { return {}; }

  // Calculate the block cache layout; invoked only once.
  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    // All layers including MTP.
    const size_t node_layer_num = ComputeNodeLayerNum(model_config, pipeline_config);

    const size_t block_token_num = runtime_config.attn_backend_config.block_token_num;
    const DataType& mla_kv_cache_dtype = runtime_config.attn_backend_config.kv_cache_dtype;
    const size_t swa_cache_size = ComputeKeyValueHeadBytes(model_config, mla_kv_cache_dtype, block_token_num);

    size_t layer_base_offset = 0;
    for (size_t layer_index = pipeline_config.lower_layer_idx;
         layer_index < (pipeline_config.lower_layer_idx + node_layer_num); ++layer_index) {
      auto layer_cache_layout = std::make_shared<DeepSeekV41SwaLayerCacheLayout>();
      layer_cache_layout->base_offset = layer_base_offset;
      layer_cache_layout->layer_index = static_cast<int32_t>(layer_index);

      layer_cache_layout->swa_k_offset = layer_base_offset;
      layer_cache_layout->swa_v_offset = layer_base_offset;  // MLA: K/V share offset
      layer_cache_layout->cache_size = swa_cache_size;
      layer_base_offset += swa_cache_size;

      KLLM_LOG_DEBUG << fmt::format("DeepSeekV41 layer {} SWA-cache layout: swa=[{},{}) cache_size={}", layer_index,
                                    layer_cache_layout->swa_k_offset, layer_cache_layout->swa_k_offset + swa_cache_size,
                                    layer_cache_layout->cache_size);
      layer_cache_layouts_.push_back(layer_cache_layout);
    }
    block_cache_size_ = layer_base_offset;
  }

 private:
  size_t block_cache_size_ = 0;
  std::vector<std::shared_ptr<DeepSeekV41SwaLayerCacheLayout>> layer_cache_layouts_;
};

// The block-level cache layout for the ratio-2 compressor pair-ring state.
class DeepSeekV41CompressorStateLayout : public BaseBlockCacheLayout {
 public:
  DeepSeekV41CompressorStateLayout() {}
  DeepSeekV41CompressorStateLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                                   const RuntimeConfig& runtime_config) {
    Initialize(model_config, pipeline_config, runtime_config);
  }
  virtual ~DeepSeekV41CompressorStateLayout() {}

  virtual size_t GetBlockCacheSize() override { return block_cache_size_; }

  virtual size_t GetLayerNumPerBlock() override { return layer_offsets_.size(); }

  virtual KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (layer_index < 0 || layer_index >= static_cast<int>(layer_offsets_.size())) {
      throw std::runtime_error(
          fmt::format("DeepSeekV41CompressorStateLayout: The layer_index {} exceeds layerlayout_size {}.", layer_index,
                      layer_offsets_.size()));
    }
    // key and value share the same offset (MLA property).
    return {layer_offsets_[layer_index], layer_offsets_[layer_index]};
  }

  virtual std::vector<std::string> GetActiveKvCacheTypes() override { return {"attention"}; }

  // Calculate the block cache layout; invoked only once.
  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    // All layers including MTP.
    const size_t node_layer_num = ComputeNodeLayerNum(model_config, pipeline_config);

    // One ring row per layer: | kv (head_dim) | score (head_dim) | in the state dtype.
    const size_t layer_state_size =
        2 * model_config.size_per_head * GetTypeSize(runtime_config.compressor_config.state_dtype);

    const auto* dsv41_cfg = model_config.dsv41_attn;
    KLLM_CHECK_WITH_INFO(dsv41_cfg != nullptr, "DeepSeekV41CompressorStateLayout requires a dsv41_attn config");
    KLLM_CHECK_WITH_INFO(model_config.dsv4_attn != nullptr,
                         "DeepSeekV41CompressorStateLayout requires a dsv4_attn config (dsv41 implies dsv4)");

    const auto& compress_ratios = model_config.dsv4_attn->compress_ratios;
    KLLM_CHECK(static_cast<size_t>(pipeline_config.lower_layer_idx) + node_layer_num <= compress_ratios.size());

    size_t layer_base_offset = 0;
    for (size_t layer_index = pipeline_config.lower_layer_idx;
         layer_index < (pipeline_config.lower_layer_idx + node_layer_num); ++layer_index) {
      // Only kv-source ratio-2 layers store the pair-ring state; others take no
      // space (offset 0 is a safe placeholder — the compressor only exists on
      // kv-source layers, so inactive layers never dereference it).
      if (IsC2StateLayer(model_config, static_cast<uint32_t>(layer_index))) {
        layer_offsets_.push_back(layer_base_offset);
        layer_base_offset += layer_state_size;
      } else {
        layer_offsets_.push_back(0);
      }
    }
    block_cache_size_ = layer_base_offset;
  }

 private:
  size_t block_cache_size_ = 0;
  std::vector<size_t> layer_offsets_;
};

// The model-level cache layout for DeepSeek-V4.1.
// Registers the following block cache layouts:
//   "kv-cache"  : DeepSeekV41CacheLayout           (per-layer indexer+attention, source-layer driven)
//   "SWA-cache" : DeepSeekV41SwaCacheLayout        (per-layer swa only)
//   "C2-state"  : DeepSeekV41CompressorStateLayout (ratio-2 pair-ring state)
class DeepSeekV41ModelCacheLayout : public BaseModelCacheLayout {
 public:
  DeepSeekV41ModelCacheLayout() {}
  DeepSeekV41ModelCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                              const RuntimeConfig& runtime_config) {
    RegisterLayouts(model_config, pipeline_config, runtime_config);
  }
  virtual ~DeepSeekV41ModelCacheLayout() {}

  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    RegisterLayouts(model_config, pipeline_config, runtime_config);
  }

 private:
  void RegisterLayouts(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                       const RuntimeConfig& runtime_config) {
    RegisterBlockCacheLayout("kv-cache",
                             std::make_shared<DeepSeekV41CacheLayout>(model_config, pipeline_config, runtime_config));
    RegisterBlockCacheLayout(
        "SWA-cache", std::make_shared<DeepSeekV41SwaCacheLayout>(model_config, pipeline_config, runtime_config));
    RegisterBlockCacheLayout(
        "C2-state", std::make_shared<DeepSeekV41CompressorStateLayout>(model_config, pipeline_config, runtime_config));
  }
};

}  // namespace ksana_llm
