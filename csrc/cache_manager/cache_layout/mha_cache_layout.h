/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <memory>
#include <numeric>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/dflash_config.h"
#include "configure/schedule_config_parser.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

class MhaLayerCacheLayout : public BaseLayerCacheLayout {
 public:
  MhaLayerCacheLayout() {}
  virtual ~MhaLayerCacheLayout() {}

  size_t k_offset = 0;
  size_t v_offset = 0;
};

// The cache layout of MHA.
class MhaBlockCacheLayout : public BaseBlockCacheLayout {
 public:
  MhaBlockCacheLayout() {}
  MhaBlockCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                      const RuntimeConfig& runtime_config) {
    Initialize(model_config, pipeline_config, runtime_config);
  }
  virtual ~MhaBlockCacheLayout() {}

  virtual size_t GetBlockCacheSize() override { return block_cache_size_; }

  size_t GetKvCacheBlockStrideInPages() const override { return kv_cache_block_stride_in_pages_; }

  virtual size_t GetLayerNumPerBlock() override { return layer_cache_layouts_.size(); }

  virtual size_t FullAttentionLayerNum() override {
    return std::count_if(layer_cache_layouts_.begin(), layer_cache_layouts_.end(),
                         [](const auto& layer) { return layer->cache_size > 0; });
  }

  bool HasDFlashKvCache() const override { return !dflash_layer_cache_layouts_.empty(); }

  KvCacheLayerOffsets GetDFlashKvCacheLayerOffsets(int32_t layer_index) override {
    if (layer_index < 0 || layer_index >= static_cast<int32_t>(dflash_layer_cache_layouts_.size())) {
      throw std::runtime_error(fmt::format("MhaBlockCacheLayout: DFlash layer_index {} exceeds layout size {}.",
                                           layer_index, dflash_layer_cache_layouts_.size()));
    }
    const auto& layer = dflash_layer_cache_layouts_[layer_index];
    return {layer->k_offset, layer->v_offset};
  }

  size_t GetDFlashKvCacheBlockStrideInPages() const override { return dflash_kv_cache_block_stride_in_pages_; }

  size_t GetDFlashKvCachePageSize() const override { return dflash_kv_cache_page_size_; }

  virtual KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (layer_index < 0 || layer_index >= static_cast<int>(layer_cache_layouts_.size())) {
      throw std::runtime_error(fmt::format("MhaBlockCacheLayout: The layer_index {} is exceed layerlayout_size {}.",
                                           layer_index, layer_cache_layouts_.size()));
    }
    const auto& layer = layer_cache_layouts_[layer_index];
    return {layer->k_offset, layer->v_offset};
  }

  virtual std::vector<std::string> GetActiveKvCacheTypes() override { return {"attention"}; }

  // calc the block cache layout, invoked only once.
  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    layer_cache_layouts_.clear();
    dflash_layer_cache_layouts_.clear();
    kv_cache_block_stride_in_pages_ = 0;
    dflash_kv_cache_page_size_ = 0;
    dflash_kv_cache_block_stride_in_pages_ = 0;
    // all layers including mtp.
    const size_t node_layer_num = ComputeNodeLayerNum(model_config, pipeline_config);

    // nextn/MTP layers follow the main window and are full attention by design.
    const size_t main_layer_num = pipeline_config.upper_layer_idx - pipeline_config.lower_layer_idx + 1;
    size_t mla_layer_base_offset = 0;
    for (size_t layer_index = 0; layer_index < node_layer_num; ++layer_index) {
      std::shared_ptr<MhaLayerCacheLayout> mha_layer_cache_layout = std::make_shared<MhaLayerCacheLayout>();
      mha_layer_cache_layout->base_offset = mla_layer_base_offset;
      mha_layer_cache_layout->layer_index = layer_index;

      // Only full-attention layers get a slot; without one the nextn/draft layer aliases layer 0.
      const bool is_full_layer =
          layer_index >= main_layer_num ||
          model_config.IsFullLayer(static_cast<uint32_t>(pipeline_config.lower_layer_idx + layer_index));
      if (!is_full_layer) {
        mha_layer_cache_layout->k_offset = 0;
        mha_layer_cache_layout->v_offset = 0;
        mha_layer_cache_layout->cache_size = 0;
      } else {
        InitLayerCacheLayout(model_config, runtime_config, mha_layer_cache_layout);
        mla_layer_base_offset += mha_layer_cache_layout->cache_size;
      }

      layer_cache_layouts_.push_back(mha_layer_cache_layout);
    }
    block_cache_size_ = mla_layer_base_offset;

    // DFlash uses the same logical request blocks as the target model, but its
    // KV page geometry is independent (for Qwen3.6 it has more, smaller KV
    // heads and stores BF16 even when target KV is FP8).  Align the boundary to
    // both page sizes, then append one K and one V page per draft layer.
    if (runtime_config.dflash_config != nullptr) {
      const auto& draft = *runtime_config.dflash_config;
      const size_t tp_size = runtime_config.parallel_basic_config.attn_tensor_parallel_size;
      KLLM_CHECK_WITH_INFO(tp_size > 0, "DFlash2 KV layout requires non-zero attention TP size");
      const size_t local_draft_kv_heads = DivRoundUp(draft.num_key_value_heads, tp_size);
      dflash_kv_cache_page_size_ = runtime_config.attn_backend_config.block_token_num * local_draft_kv_heads *
                                   draft.head_dim * GetTypeSize(TYPE_BF16);
      KLLM_CHECK_WITH_INFO(dflash_kv_cache_page_size_ > 0, "DFlash2 KV layout requires non-zero KV page geometry");

      const size_t local_target_kv_heads = DivRoundUp(model_config.num_key_value_heads, tp_size);
      const size_t target_page_size = runtime_config.attn_backend_config.block_token_num * local_target_kv_heads *
                                      model_config.size_per_head *
                                      GetTypeSize(runtime_config.attn_backend_config.kv_cache_dtype);
      KLLM_CHECK_WITH_INFO(target_page_size > 0, "DFlash2 augmented target KV layout has zero page size");
      const size_t alignment = std::lcm(target_page_size, dflash_kv_cache_page_size_);
      block_cache_size_ = DivRoundUp(block_cache_size_, alignment) * alignment;

      for (size_t layer_index = 0; layer_index < draft.num_hidden_layers; ++layer_index) {
        auto layer = std::make_shared<MhaLayerCacheLayout>();
        layer->layer_index = static_cast<int32_t>(layer_index);
        layer->base_offset = block_cache_size_;
        layer->cache_size = 2 * dflash_kv_cache_page_size_;
        layer->k_offset = layer->base_offset;
        layer->v_offset = layer->k_offset + dflash_kv_cache_page_size_;
        block_cache_size_ += layer->cache_size;
        dflash_layer_cache_layouts_.push_back(std::move(layer));
      }
      KLLM_CHECK_WITH_INFO(
          block_cache_size_ % target_page_size == 0 && block_cache_size_ % dflash_kv_cache_page_size_ == 0,
          "DFlash2 augmented KV block is not page aligned");
      dflash_kv_cache_block_stride_in_pages_ = block_cache_size_ / dflash_kv_cache_page_size_;
      kv_cache_block_stride_in_pages_ = block_cache_size_ / target_page_size;
    }
    // Hybrid MHA layouts pack only active K/V layers. Plain MHA keeps the
    // legacy zero-stride fallback used by other model paths.
    if (runtime_config.dflash_config == nullptr) {
      kv_cache_block_stride_in_pages_ = model_config.use_linear_attn ? FullAttentionLayerNum() * 2 : 0;
    }
  }

 private:
  void InitLayerCacheLayout(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config,
                            std::shared_ptr<MhaLayerCacheLayout> mha_layer_cache_layout) {
    // the layer cache layout is:
    // [key:
    //          {block_token_num, head_num, head_dim}]
    // [value:
    //         {block_token_num, head_num, head_dim}]
    const size_t key_value_head_num =
        DivRoundUp(model_config.num_key_value_heads, runtime_config.parallel_basic_config.attn_tensor_parallel_size);

    const DataType& kv_cache_dtype = runtime_config.attn_backend_config.kv_cache_dtype;
    const size_t key_heads_bytes = model_config.size_per_head * GetTypeSize(kv_cache_dtype);
    const size_t value_heads_bytes = model_config.size_per_head * GetTypeSize(kv_cache_dtype);

    const size_t block_token_bytes = key_value_head_num * (key_heads_bytes + value_heads_bytes);
    mha_layer_cache_layout->cache_size = block_token_bytes * runtime_config.attn_backend_config.block_token_num;

    mha_layer_cache_layout->k_offset = mha_layer_cache_layout->base_offset;
    mha_layer_cache_layout->v_offset = mha_layer_cache_layout->k_offset + (mha_layer_cache_layout->cache_size / 2);
  }

 private:
  size_t block_cache_size_ = 0;
  size_t kv_cache_block_stride_in_pages_ = 0;
  size_t dflash_kv_cache_page_size_ = 0;
  size_t dflash_kv_cache_block_stride_in_pages_ = 0;
  std::vector<std::shared_ptr<MhaLayerCacheLayout>> layer_cache_layouts_;
  std::vector<std::shared_ptr<MhaLayerCacheLayout>> dflash_layer_cache_layouts_;
};

// The model-level cache layout for MHA, registers MhaBlockCacheLayout under "kv-cache".
class MhaModelCacheLayout : public BaseModelCacheLayout {
 public:
  MhaModelCacheLayout() { RegisterBlockCacheLayout("kv-cache", std::make_shared<MhaBlockCacheLayout>()); }
  MhaModelCacheLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                      const RuntimeConfig& runtime_config) {
    RegisterBlockCacheLayout("kv-cache",
                             std::make_shared<MhaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
  }
  virtual ~MhaModelCacheLayout() {}

  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override {
    RegisterBlockCacheLayout("kv-cache",
                             std::make_shared<MhaBlockCacheLayout>(model_config, pipeline_config, runtime_config));
  }
};

}  // namespace ksana_llm
