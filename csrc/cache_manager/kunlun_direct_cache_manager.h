/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "cache_manager/direct_cache_manager.h"
#include "cache_manager/kunlun_dummy_page.h"

namespace ksana_llm {

// 昆仑专用 DirectCacheManager：把 kunlun_dummy_block_num（默认 1）个
// 前导物理 KV 块预留为 xfa paged-attention dummy page。
// 物理 0 必须预留的原因见 kunlun_dummy_page.h。
class KunlunDirectCacheManager : public DirectCacheManager {
 public:
  KunlunDirectCacheManager(const CacheManagerConfig& cache_manager_config,
                           std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group = nullptr,
                           std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group = nullptr,
                           std::shared_ptr<BlockAllocatorGroupInterface> mamba_block_allocator_group = nullptr);

  ~KunlunDirectCacheManager() override = default;

  size_t GetDummyReservedBlockNumber() const override { return dummy_pages_.dummy_block_num(); }

 protected:
  bool TryReserveDummyPage(DirectCachedBlock* cached_block, int memory_block_id) override;
  void CheckDummyReservation() override;

 private:
  KunlunDummyPageHolder<DirectCachedBlock> dummy_pages_;
};

}  // namespace ksana_llm
