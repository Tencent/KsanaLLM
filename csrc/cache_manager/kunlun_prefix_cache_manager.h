/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "cache_manager/kunlun_dummy_page.h"
#include "cache_manager/prefix_cache_manager.h"

namespace ksana_llm {

// 昆仑专用 PrefixCacheManager：dummy page 预留与 KunlunDirectCacheManager 相同。
// dummy page 不进 prefix 树。
class KunlunPrefixCacheManager : public PrefixCacheManager {
 public:
  KunlunPrefixCacheManager(const CacheManagerConfig& cache_manager_config,
                           std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group = nullptr,
                           std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group = nullptr);

  ~KunlunPrefixCacheManager() override = default;

  size_t GetDummyReservedBlockNumber() const override { return dummy_pages_.dummy_block_num(); }

 protected:
  bool TryReserveDummyPage(PrefixCachedBlock* cached_block, int memory_block_id) override;
  void CheckDummyReservation() override;

 private:
  KunlunDummyPageHolder<PrefixCachedBlock> dummy_pages_;
};

}  // namespace ksana_llm
