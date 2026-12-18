/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_cache_layout.h"

#include <stdexcept>

namespace ksana_llm {

DFlashBlockCacheLayoutView::DFlashBlockCacheLayoutView(std::shared_ptr<BaseBlockCacheLayout> target_layout,
                                                       size_t draft_layer_num)
    : target_layout_(std::move(target_layout)), draft_layer_num_(draft_layer_num) {
  if (target_layout_ == nullptr || !target_layout_->HasDFlashKvCache() ||
      target_layout_->GetDFlashKvCachePageSize() == 0 || target_layout_->GetDFlashKvCacheBlockStrideInPages() == 0 ||
      draft_layer_num_ == 0) {
    throw std::invalid_argument("DFlash2 cache view requires an initialized target layout with draft KV storage");
  }
}

size_t DFlashBlockCacheLayoutView::GetBlockCacheSize() {
  // This must remain the allocator's complete physical block size.  Returning
  // only the draft subregion would make consecutive logical block addresses
  // overlap the target KV region.
  return target_layout_->GetBlockCacheSize();
}

KvCacheLayerOffsets DFlashBlockCacheLayoutView::GetKvCacheLayerOffsets(int32_t layer_index,
                                                                       const std::string& kv_cache_type) {
  if (kv_cache_type != "attention") {
    throw std::invalid_argument("DFlash2 cache view only exposes the attention cache type");
  }
  return target_layout_->GetDFlashKvCacheLayerOffsets(layer_index);
}

size_t DFlashBlockCacheLayoutView::GetKvCacheBlockStrideInPages() const {
  return target_layout_->GetDFlashKvCacheBlockStrideInPages();
}

size_t DFlashBlockCacheLayoutView::GetExternalKvCacheBlockStrideInPages() const {
  return target_layout_->GetKvCacheBlockStrideInPages();
}

DFlashModelCacheLayoutView::DFlashModelCacheLayoutView(const std::shared_ptr<BaseModelCacheLayout>& target_layout,
                                                       size_t draft_layer_num) {
  if (target_layout == nullptr || !target_layout->IsBlockCacheTypeExist("kv-cache")) {
    throw std::invalid_argument("DFlash2 cache view requires a target kv-cache layout");
  }
  RegisterBlockCacheLayout("kv-cache", std::make_shared<DFlashBlockCacheLayoutView>(
                                           target_layout->GetBlockCacheLayout("kv-cache"), draft_layer_num));
}

}  // namespace ksana_llm
