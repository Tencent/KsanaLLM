/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/environment.h"
#include "models/base/base_model_config.h"
#include "utils/singleton.h"

#include "configure/schedule_config_parser.h"

namespace ksana_llm {

// Compute the number of layers hosted by the current node, including the MTP(nextn) layers.
inline size_t ComputeNodeLayerNum(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config) {
  const bool predict_nextn =
      static_cast<int>(pipeline_config.lower_nextn_layer_idx) >= static_cast<int>(model_config.num_layer);
  const size_t node_nextn_layer_num =
      predict_nextn ? pipeline_config.upper_nextn_layer_idx - pipeline_config.lower_nextn_layer_idx + 1 : 0;
  return pipeline_config.upper_layer_idx - pipeline_config.lower_layer_idx + 1 + node_nextn_layer_num;
}

// Per-layer K/V byte offsets within one block (absolute, already include the layer base offset).
struct KvCacheLayerOffsets {
  size_t k_offset = 0;
  size_t v_offset = 0;
};

// The base class of cache layout of one layer.
class BaseLayerCacheLayout {
 public:
  BaseLayerCacheLayout() {}
  virtual ~BaseLayerCacheLayout() {}

  // The layer index, for easily usage.
  int32_t layer_index = 0;

  // The base offset of current layer.
  size_t base_offset = 0;

  // The total cache size of layer, in byte.
  size_t cache_size = 0;
};

// The base class of cache layout of all layers in one block.
class BaseBlockCacheLayout {
 public:
  BaseBlockCacheLayout() {}
  virtual ~BaseBlockCacheLayout() {}

  // calc the block cache layout, invoked only once.
  virtual void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                          const RuntimeConfig& runtime_config) {
    throw std::runtime_error("Not implemented");
  }

  // Calculate the size of each cache block, in bytes.
  // The pipeline_config is used for distributed mode.
  virtual size_t GetBlockCacheSize() { throw std::runtime_error("Not implemented"); }

  // Layers packed into one block of this layout. The "kv-cache" pool includes MTP
  // nextn when those layers share the block, and excludes the EAGLE3 Draft pool
  // registered as "draft-kv-cache".
  virtual size_t GetLayerNumPerBlock() { throw std::runtime_error("Not implemented"); }

  // Layers holding a KV slot (others have cache_size == 0).
  virtual size_t FullAttentionLayerNum() { return 0; }

  // Return the K/V byte offsets for the given kv_cache_type and layer_index.
  // Offsets are absolute within one block (already include the layer base offset).
  virtual KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) {
    throw std::runtime_error("Not implemented");
  }

  // Return the list of active kv_cache_type strings for this layout.
  // The order matches the layout creation order in InitializeKVCacheConfigs:
  // indexer (lower offset) is processed before attention (higher offset).
  virtual std::vector<std::string> GetActiveKvCacheTypes() { throw std::runtime_error("Not implemented"); }

  // Per-layer base offsets inside ONE block as a prefix sum over this node's LOCAL
  // layers: size == node_layer_num + 1, [0] == 0, back() == GetBlockCacheSize(), and
  // [i+1] - [i] == the byte size of local layer i (all kv_cache_types of that layer
  // together, since layers are laid out contiguously).
  //
  // Used by pd_v2 to describe a stage's KV block layout to a peer node without
  // assuming a uniform per-layer stride: DeepSeek-V4's per-layer size is driven by
  // compress_ratios[global_layer] and is non-uniform even within one PP stage.
  //
  // Returns an empty vector by default (and for any layout that has not overridden
  // it) — callers must treat empty as "no table available" and fall back, NOT as an
  // error, so non-DSv4 layouts keep working unchanged. Unlike the accessors above
  // this does not throw: it is queried opportunistically at pool-registration time.
  virtual std::vector<uint64_t> GetLayerBaseOffsets() { return {}; }

  // Number of flattened K/V pages occupied by one logical allocator block.
  // Zero keeps the legacy layer-count-based calculation. Hybrid layouts whose
  // active attention layer count differs from the model layer count override
  // this so block-table IDs use the physical layout stride.
  virtual size_t GetKvCacheBlockStrideInPages() const { return 0; }

  // Page stride used by block IDs supplied in ForwardRequest. Normally this
  // equals GetKvCacheBlockStrideInPages (or zero for the legacy path). An
  // auxiliary cache view can override it when it consumes target-model block
  // IDs expressed in a different page geometry.
  virtual size_t GetExternalKvCacheBlockStrideInPages() const { return GetKvCacheBlockStrideInPages(); }

  // Optional DFlash2 draft-KV region appended to the same logical allocator
  // block as the target KV cache.  Offsets are bytes from the allocator block
  // base; the stride is expressed in DFlash KV pages (whose geometry can
  // differ from the target model's page geometry).
  virtual bool HasDFlashKvCache() const { return false; }
  virtual KvCacheLayerOffsets GetDFlashKvCacheLayerOffsets(int32_t layer_index) {
    throw std::runtime_error("DFlash2 KV cache is not present in this layout");
  }
  virtual size_t GetDFlashKvCacheBlockStrideInPages() const { return 0; }
  virtual size_t GetDFlashKvCachePageSize() const { return 0; }
};

class BaseModelCacheLayout {
 public:
  BaseModelCacheLayout() {}
  virtual ~BaseModelCacheLayout() {}

  // Initialize all registered block cache layouts with the given configs.
  // Derived classes override this to (re-)initialize their underlying BlockCacheLayout.
  virtual void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                          const RuntimeConfig& runtime_config) {
    throw std::runtime_error("BaseModelCacheLayout::Initialize not implemented");
  }

  std::shared_ptr<BaseBlockCacheLayout> GetBlockCacheLayout(const std::string& block_cache_type) {
    if (block_cache_layouts_.find(block_cache_type) == block_cache_layouts_.end()) {
      throw std::runtime_error(
          fmt::format("BaseModelCacheLayout: The block_cache_type {} is not found.", block_cache_type));
    }
    return block_cache_layouts_[block_cache_type];
  }

  bool IsBlockCacheTypeExist(const std::string& block_cache_type) {
    return block_cache_layouts_.find(block_cache_type) != block_cache_layouts_.end();
  }

 protected:
  // Register a block cache layout under the given type name.
  // Derived classes call this in their constructor to populate the layout map.
  void RegisterBlockCacheLayout(const std::string& block_cache_type, std::shared_ptr<BaseBlockCacheLayout> layout) {
    block_cache_layouts_[block_cache_type] = layout;
  }

 private:
  std::unordered_map<std::string, std::shared_ptr<BaseBlockCacheLayout>> block_cache_layouts_;
};
}  // namespace ksana_llm
