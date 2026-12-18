/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "cache_manager/kunlun_direct_cache_manager.h"

namespace ksana_llm {

KunlunDirectCacheManager::KunlunDirectCacheManager(
    const CacheManagerConfig& cache_manager_config, std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group,
    std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group,
    std::shared_ptr<BlockAllocatorGroupInterface> mamba_block_allocator_group)
    : DirectCacheManager(cache_manager_config, block_allocator_group, swa_block_allocator_group,
                         mamba_block_allocator_group),
      dummy_pages_(cache_manager_config.kunlun_dummy_block_num) {}

bool KunlunDirectCacheManager::TryReserveDummyPage(DirectCachedBlock* cached_block, int memory_block_id) {
  return dummy_pages_.TryReserve(cached_block, memory_block_id);
}

void KunlunDirectCacheManager::CheckDummyReservation() { dummy_pages_.CheckComplete(); }

}  // namespace ksana_llm
