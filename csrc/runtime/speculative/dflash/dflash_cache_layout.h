/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "cache_manager/cache_layout/base_cache_layout.h"

namespace ksana_llm {

// Read-only view that presents the DFlash2 region appended to a target cache
// block as an ordinary MHA cache layout.  The allocator still owns one shared
// physical block; draft attention only sees its six K/V layer offsets and its
// own page-unit block stride.
class DFlashBlockCacheLayoutView final : public BaseBlockCacheLayout {
 public:
  DFlashBlockCacheLayoutView(std::shared_ptr<BaseBlockCacheLayout> target_layout, size_t draft_layer_num);

  size_t GetBlockCacheSize() override;
  size_t GetLayerNumPerBlock() override { return draft_layer_num_; }
  size_t FullAttentionLayerNum() override { return draft_layer_num_; }
  KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override;
  std::vector<std::string> GetActiveKvCacheTypes() override { return {"attention"}; }
  size_t GetKvCacheBlockStrideInPages() const override;
  size_t GetExternalKvCacheBlockStrideInPages() const override;

 private:
  std::shared_ptr<BaseBlockCacheLayout> target_layout_;
  size_t draft_layer_num_ = 0;
};

class DFlashModelCacheLayoutView final : public BaseModelCacheLayout {
 public:
  explicit DFlashModelCacheLayoutView(const std::shared_ptr<BaseModelCacheLayout>& target_layout,
                                      size_t draft_layer_num);
};

}  // namespace ksana_llm
