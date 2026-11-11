/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "cache_manager/batch_shared/batch_shared_manager.h"
#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "cache_manager/cache_manager_interface.h"
#include "configure/environment.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

template <class CachedBlockType, class CachedRequestType>
class BaseCacheManager {
 public:
  explicit BaseCacheManager(const CacheManagerConfig& cache_manager_config,
                            std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group) {
    cache_manager_config_ = cache_manager_config;
    block_allocator_group_ = block_allocator_group;
    block_device_num_ = block_allocator_group_->GetBlockAllocatorDevices().size();

    if (cache_manager_config_.enable_batch_shared) {
      batch_shared_trie_ = std::make_unique<BatchSharedTrie>();
    }
  }

  ~BaseCacheManager() = default;

  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup() const { return block_allocator_group_; }

  // The value is from block mamanger.
  size_t GetHostFreeBlockNumber() { return block_allocator_group_->GetHostBlockAllocator()->GetFreeBlockNumber(); }

  size_t GetDeviceUsedBlockNumber() { return block_allocator_group_->GetDeviceBlockAllocator()->GetUsedBlockNumber(); }

 protected:
  // Create a new cached request instance.
  CachedRequestType* CreateCachedRequest(int64_t req_id) {
    // New created request is in waiting state, and have no cached blocks.PrefixCacheManager
    auto cached_request = std::make_unique<CachedRequestType>();
    cached_request->req_id = req_id;

    // Get a raw pointer from the unique pointer of CachedRequestType without ownership.
    CachedRequestType* cached_request_ptr = cached_request.get();
    // Append to request list.
    cached_requests_.emplace(req_id, std::move(cached_request));

    return cached_request_ptr;
  }

  bool IsPrefixCachingEnabled() { return cache_manager_config_.enable_prefix_caching; }

  // Find other request ids in the same batch that share a prefix with the current request.
  // logits_slice_begin is the absolute token position of the first logits slice within this
  // forward's sequence (same coordinate system as seq_token_num / shared_token_num); 0 means
  // no slice and no cap.
  void AddBatchShared(int64_t req_id, const std::vector<int>& input_token_ids, const size_t shared_token_num,
                      const size_t seq_token_num, const size_t logits_slice_begin,
                      std::vector<int64_t>& shared_req_ids) {
    shared_req_ids.clear();
    if (!cache_manager_config_.enable_batch_shared || seq_token_num <= shared_token_num + 1) {
      return;
    }

    BatchSharedInput batch_shared_input(input_token_ids, req_id, shared_token_num, seq_token_num);
    BatchSharedOutput batch_shared_output;
    batch_shared_trie_->Insert(batch_shared_input, batch_shared_output);
    shared_req_ids = std::move(batch_shared_output.shared_ids);
    if (logits_slice_begin > 0) {
      const size_t cap = logits_slice_begin > shared_token_num ? logits_slice_begin - shared_token_num : 0;
      if (shared_req_ids.size() > cap) {
        shared_req_ids.resize(cap);
      }
    }
  }

  // Reset batch shared prefix information
  void ClearBatchShared() {
    if (cache_manager_config_.enable_batch_shared) {
      batch_shared_trie_->Clear();
    }
  }

 protected:
  CacheManagerConfig cache_manager_config_;

  // The block allocators for this cache manager instance.
  std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group_ = nullptr;

  // The devices of current cache manager.
  size_t block_device_num_;

  // The cached blocks that have no computed data, and could be reused freely.
  std::queue<CachedBlockType*> free_cached_blocks_;

  // All requests, the key is request id.
  std::unordered_map<int64_t, std::unique_ptr<CachedRequestType>> cached_requests_;

  // Used to find shared prefix in the same batch
  std::unique_ptr<BatchSharedTrie> batch_shared_trie_;
};

}  // namespace ksana_llm
