/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "cache_manager/default_cache_manager.h"
#include "cache_manager/prefix_cache_manager_test_helper.h"
#include "configure/environment.h"
#include "runtime/request_state.h"
#include "test.h"
#include "utils/logger.h"
#include "utils/memory_allocator.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#include "utils/status.h"
#include "utils/string_utils.h"

using namespace ksana_llm;

namespace {
PrefixCacheManager* NewPrefixCacheManager(const CacheManagerConfig& cfg,
                                          std::shared_ptr<BlockAllocatorGroupInterface> fa,
                                          std::shared_ptr<BlockAllocatorGroupInterface> swa = nullptr) {
  return new DefaultPrefixCacheManager(cfg, fa, swa);
}

bool TreeHasMemory(const PrefixCachedBlock* node, int memory_block_id) {
  if (node == nullptr) {
    return false;
  }
  if (!node->is_root && node->memory_block_id == memory_block_id) {
    return true;
  }
  for (const auto& child : node->children) {
    if (TreeHasMemory(child.second, memory_block_id)) {
      return true;
    }
  }
  return false;
}
}  // namespace

class PrefixCacheManagerTest : public testing::Test {
 protected:
  void SetUp() override {
    BlockAllocatorGroupConfig group_1_config;
    group_1_config.devices = {0, 1};
    group_1_config.device_block_num = device_block_num;
    group_1_config.host_block_num = host_block_num;
    group_1_config.block_size = block_token_num * 1024 * 1024;

    block_allocator_creation_fn_ = [](MemoryLocation location, size_t block_num, size_t block_size, int rank,
                                      std::shared_ptr<MemoryAllocatorInterface> memory_allocator,
                                      std::shared_ptr<Context> context) {
      return std::make_shared<FakedBlockAllocator>(location, block_num, block_size, rank, memory_allocator, context);
    };

    context_ = std::make_shared<Context>();
    memory_allocator_ = std::make_shared<FakedMemoryAllocator>();

    cache_manager_config.block_token_num = 16;
    cache_manager_config.tensor_para_size = 2;
    cache_manager_config.enable_prefix_caching = true;

    block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(group_1_config, memory_allocator_, context_,
                                                                        block_allocator_creation_fn_);
    cache_manager = NewPrefixCacheManager(cache_manager_config, block_allocator_group_);
    faked_token_generator = new FakedTokenGenerator();
  }

  void TearDown() override {
    delete faked_token_generator;
    delete cache_manager;
  }

  // All blocks except last should be on tree, check state of every block.
  void CheckCachedRequetBlocks(int64_t req_id) {
    size_t req_block_num = cache_manager->cached_requests_[req_id]->cached_blocks.size();
    for (size_t i = 0; i < req_block_num; ++i) {
      PrefixCachedBlock* cb = cache_manager->cached_requests_[req_id]->cached_blocks[i];
      PrefixCachedBlock* cb_prev =
          (i == 0) ? cache_manager->root_cached_block_ : cache_manager->cached_requests_[req_id]->cached_blocks[i - 1];

      if (i != req_block_num - 1) {
        EXPECT_EQ(cb->parent, cb_prev);
        EXPECT_EQ(cb->parent->children[cb->token_ids], cb);
        EXPECT_EQ(cb->active_requests.size(), 1);
        EXPECT_EQ(cb->is_shareable, true);
        EXPECT_EQ(cb->is_device_location, true);
      } else {
        EXPECT_EQ(cb->parent, nullptr);
        EXPECT_EQ(cb->active_requests.size(), 0);
        EXPECT_EQ(cb->is_shareable, false);
        EXPECT_EQ(cb->is_device_location, true);
      }
    }
  }

 protected:
  BlockManagerConfig block_manager_config;

  CacheManagerConfig cache_manager_config;

  PrefixCacheManager* cache_manager = nullptr;

  FakedTokenGenerator* faked_token_generator = nullptr;

  std::shared_ptr<Context> context_ = nullptr;
  std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = nullptr;
  BlockAllocatorCreationFunc block_allocator_creation_fn_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group_ = nullptr;

  size_t device_block_num = 100;
  size_t host_block_num = 100;

  size_t block_token_num = 16;
  size_t tensor_para_size = 2;
  size_t attn_data_parallel_size = 1;

  // Dummy pages (if any) are withheld from the free list; ask the instance.
  size_t UsableDeviceBlocks() const { return device_block_num - cache_manager->GetDummyReservedBlockNumber(); }
};

TEST_F(PrefixCacheManagerTest, SingleRequestTest) {
  cache_manager->InitializeCachedBlocks();

  // All blocks should be used.
  EXPECT_EQ(block_allocator_group_->GetDeviceBlockAllocator()->GetFreeBlockNumber(), 0);
  EXPECT_EQ(cache_manager->GetUsableBlockNumber(), UsableDeviceBlocks());
  EXPECT_EQ(cache_manager->GetHostFreeBlockNumber(), host_block_num);

  // Create a faked request.
  std::vector<int> output_token_ids;
  faked_token_generator->GeneratePromptTokens({std::make_pair(1, 82)}, output_token_ids);

  // Check needed block num.
  int64_t req_id = 1;
  size_t shared_token_num;
  size_t shared_block_num;
  size_t unique_block_num;
  cache_manager->GetRequestPrefixBlockNumber(req_id, output_token_ids, output_token_ids.size(), shared_block_num,
                                             unique_block_num, shared_token_num);

  // Check request state.
  EXPECT_EQ(cache_manager->cached_requests_.size(), 1);
  EXPECT_EQ(cache_manager->cached_requests_[req_id]->shared_block_num, shared_block_num);
  EXPECT_EQ(cache_manager->cached_requests_[req_id]->req_state, RequestState::kWaiting);
  EXPECT_EQ(cache_manager->cached_requests_[req_id]->cached_blocks.size(), shared_block_num);

  // No shared block, all unqiue block.
  EXPECT_EQ(shared_block_num, 0);
  EXPECT_EQ(unique_block_num, (82 + block_token_num - 1) / block_token_num);

  // No block on tree.
  EXPECT_EQ(cache_manager->root_cached_block_->children.size(), 0);

  // Allocate request block.
  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  Status status = cache_manager->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                       swa_block_idx_offset, mamba_kv_cache_block_id);
  EXPECT_TRUE(status.OK());

  // Check memory number.
  EXPECT_EQ(req_block_ids.size(), unique_block_num);

  // Recheck usable block num.
  EXPECT_EQ(cache_manager->GetUsableBlockNumber(), UsableDeviceBlocks() - unique_block_num);

  // Generate new token and update request.
  faked_token_generator->GenerateOneToken(1, output_token_ids);
  bool block_merged = false;
  status = cache_manager->UpdateRequestTokens(req_id, output_token_ids, output_token_ids.size() - 1, req_block_ids,
                                              block_merged, swa_req_block_ids, swa_block_idx_offset);
  EXPECT_TRUE(status.OK());

  // All blocks except last should be on tree, check state of every block.
  CheckCachedRequetBlocks(req_id);

  // Finish request
  cache_manager->DestroyFinishedRequest(req_id);

  // All block should be usable.
  EXPECT_EQ(cache_manager->GetUsableBlockNumber(), UsableDeviceBlocks());
  EXPECT_EQ(cache_manager->GetHostFreeBlockNumber(), host_block_num);

  // All filled block should be reusable now.
  EXPECT_EQ(cache_manager->reusable_cached_blocks_.size(), unique_block_num - 1);

  // Forcde to free some block.
  size_t real_free_block_num;
  cache_manager->FreeCachedBlocks(2, real_free_block_num);

  // Now the reusable block should decrease by 2.
  EXPECT_EQ(cache_manager->reusable_cached_blocks_.size(), unique_block_num - 3);
  EXPECT_EQ(cache_manager->GetUsableBlockNumber(), UsableDeviceBlocks());
  EXPECT_EQ(cache_manager->GetHostFreeBlockNumber(), host_block_num);

  // ///////////////////////////////////////////////////////////////////////////////
  // create 2 new request, with 36 tokens same as before.
  std::vector<int> output_token_ids_2;
  faked_token_generator->GeneratePromptTokens({std::make_pair(1, 36), std::make_pair(2, 18)}, output_token_ids_2);

  // Check needed block num.
  int64_t req_id_2 = 2;
  size_t shared_token_num_2 = 0;
  size_t shared_block_num_2 = 0;
  size_t unique_block_num_2 = 0;
  cache_manager->GetRequestPrefixBlockNumber(req_id_2, output_token_ids_2, output_token_ids_2.size(),
                                             shared_block_num_2, unique_block_num_2, shared_token_num_2);

  // Should be 2 matched blocks and 2 unique block.
  EXPECT_EQ(shared_block_num_2, 2);
  EXPECT_EQ(unique_block_num_2, ((54 + block_token_num - 1) / block_token_num) - 2);

  std::vector<int> req_block_ids_2;
  std::vector<int> swa_req_block_ids_2;
  std::vector<size_t> swa_block_idx_offset_2;
  int mamba_kv_cache_block_id_2 = -1;
  status = cache_manager->AllocateRequestBlocks(req_id_2, unique_block_num_2, req_block_ids_2, swa_req_block_ids_2,
                                                swa_block_idx_offset_2, mamba_kv_cache_block_id_2);
  EXPECT_TRUE(status.OK());

  // Create request 3.
  std::vector<int> output_token_ids_3;
  faked_token_generator->GeneratePromptTokens({std::make_pair(1, 36), std::make_pair(2, 18)}, output_token_ids_3);

  // Check needed block num.
  int64_t req_id_3 = 3;
  size_t shared_token_num_3 = 0;
  size_t shared_block_num_3 = 0;
  size_t unique_block_num_3 = 0;
  cache_manager->GetRequestPrefixBlockNumber(req_id_3, output_token_ids_3, output_token_ids_3.size(),
                                             shared_block_num_3, unique_block_num_3, shared_token_num_3);

  // Should be 2 matched blocks and 2 unique block.
  EXPECT_EQ(shared_block_num_3, 2);
  EXPECT_EQ(unique_block_num_3, ((54 + block_token_num - 1) / block_token_num) - 2);

  // Create request 5,
  std::vector<int> output_token_ids_5;
  faked_token_generator->GeneratePromptTokens({std::make_pair(1, 36), std::make_pair(2, 18)}, output_token_ids_5);

  // Check needed block num.
  int64_t req_id_5 = 5;
  size_t shared_token_num_5 = 0;
  size_t shared_block_num_5 = 0;
  size_t unique_block_num_5 = 0;
  cache_manager->GetRequestPrefixBlockNumber(req_id_5, output_token_ids_5, output_token_ids_5.size(),
                                             shared_block_num_5, unique_block_num_5, shared_token_num_5);

  // Should be 2 matched blocks and 2 unique block, used to check recalc of prefix.
  EXPECT_EQ(shared_block_num_5, 2);
  EXPECT_EQ(unique_block_num_5, ((54 + block_token_num - 1) / block_token_num) - 2);

  std::vector<int> req_block_ids_3;
  std::vector<int> swa_req_block_ids_3;
  std::vector<size_t> swa_block_idx_offset_3;
  int mamba_kv_cache_block_id_3 = -1;
  status = cache_manager->AllocateRequestBlocks(req_id_3, unique_block_num_3, req_block_ids_3, swa_req_block_ids_3,
                                                swa_block_idx_offset_3, mamba_kv_cache_block_id_3);
  EXPECT_TRUE(status.OK());

  // Now the matched block should have 2 active requests.
  EXPECT_EQ(cache_manager->cached_requests_[req_id_2]->cached_blocks[0]->active_requests.size(), 2);
  EXPECT_EQ(cache_manager->cached_requests_[req_id_2]->cached_blocks[1]->active_requests.size(), 2);
  EXPECT_EQ(cache_manager->cached_requests_[req_id_2]->cached_blocks[2]->active_requests.size(), 0);

  EXPECT_EQ(cache_manager->cached_requests_[req_id_3]->cached_blocks[0]->active_requests.size(), 2);
  EXPECT_EQ(cache_manager->cached_requests_[req_id_3]->cached_blocks[1]->active_requests.size(), 2);
  EXPECT_EQ(cache_manager->cached_requests_[req_id_3]->cached_blocks[2]->active_requests.size(), 0);

  // block 1st and 2nd must qual
  EXPECT_EQ(cache_manager->cached_requests_[req_id_2]->cached_blocks[0],
            cache_manager->cached_requests_[req_id_3]->cached_blocks[0]);
  EXPECT_EQ(cache_manager->cached_requests_[req_id_2]->cached_blocks[1],
            cache_manager->cached_requests_[req_id_3]->cached_blocks[1]);
  // block 3rd must not equal
  EXPECT_NE(cache_manager->cached_requests_[req_id_2]->cached_blocks[2],
            cache_manager->cached_requests_[req_id_3]->cached_blocks[2]);

  // Generate new token.
  faked_token_generator->GenerateOneToken(1, output_token_ids_2);
  faked_token_generator->GenerateOneToken(1, output_token_ids_3);

  // update first request token.
  block_merged = false;
  status =
      cache_manager->UpdateRequestTokens(req_id_2, output_token_ids_2, output_token_ids_2.size() - 1, req_block_ids_2,
                                         block_merged, swa_req_block_ids_2, swa_block_idx_offset_2);
  EXPECT_TRUE(status.OK());

  // update second request token, then the 3rd block should be merged.
  PrefixCachedBlock* merged_source = cache_manager->cached_requests_[req_id_3]->cached_blocks[2];
  const size_t free_blocks_before_merge = cache_manager->free_cached_blocks_.size();
  block_merged = false;
  status = cache_manager->UpdateRequestTokens(req_id_3, output_token_ids_3, output_token_ids_3.size() - 1,
                                              req_block_ids_3, block_merged, swa_req_block_ids_3,
                                              swa_block_idx_offset_3, /*defer_merged_block_recycle=*/true);
  EXPECT_TRUE(status.OK());
  EXPECT_TRUE(block_merged);
  ASSERT_EQ(cache_manager->cached_requests_[req_id_3]->deferred_recycle_blocks.size(), 1u);
  EXPECT_EQ(cache_manager->cached_requests_[req_id_3]->deferred_recycle_blocks.front(), merged_source);
  EXPECT_EQ(cache_manager->free_cached_blocks_.size(), free_blocks_before_merge);

  // The next completed step retires the metadata that still references the source block.
  status =
      cache_manager->UpdateRequestTokens(req_id_3, output_token_ids_3, output_token_ids_3.size() - 1, req_block_ids_3,
                                         block_merged, swa_req_block_ids_3, swa_block_idx_offset_3);
  EXPECT_TRUE(status.OK());
  EXPECT_TRUE(cache_manager->cached_requests_[req_id_3]->deferred_recycle_blocks.empty());
  EXPECT_EQ(cache_manager->free_cached_blocks_.size(), free_blocks_before_merge + 1);

  // Recheck prefix block of req 5, should be changed.
  cache_manager->GetRequestPrefixBlockNumber(req_id_5, output_token_ids_5, output_token_ids_5.size(),
                                             shared_block_num_5, unique_block_num_5, shared_token_num_5);

  // Should be 3 matched blocks and 1 unique block, becuase new block generated by req 2 and 3
  EXPECT_EQ(shared_block_num_5, 3);
  EXPECT_EQ(unique_block_num_5, ((54 + block_token_num - 1) / block_token_num) - 3);

  // Remove req 5.
  cache_manager->DestroyFinishedRequest(req_id_5);

  // block 3rd now must qual
  EXPECT_EQ(cache_manager->cached_requests_[req_id_2]->cached_blocks[2],
            cache_manager->cached_requests_[req_id_3]->cached_blocks[2]);

  // One reusable block remains among four timestamped filled blocks.
  EXPECT_EQ(cache_manager->reusable_cached_blocks_.size(), 1);
  EXPECT_EQ(cache_manager->timestamped_cached_blocks_.size(), 4);

  cache_manager->DestroyFinishedRequest(req_id_2);
  cache_manager->DestroyFinishedRequest(req_id_3);

  // test: 1 block in req, 5 block in cache_manager, expect fill 4 block and append 2 new block
  constexpr int64_t req_id_6 = 6;
  std::vector<int> req_block_ids_6(1);

  cache_manager->cached_requests_[req_id_6] = std::make_unique<PrefixCachedRequest>();
  for (size_t i = 0; i < 5; ++i) {
    PrefixCachedBlock* block = new PrefixCachedBlock();
    block->memory_block_id = 0;
    cache_manager->cached_requests_[req_id_6]->cached_blocks.emplace_back(block);
  }

  std::vector<int> swa_req_block_ids_6;
  std::vector<size_t> swa_block_idx_offset_6;
  int mamba_kv_cache_block_id_6 = -1;
  status = cache_manager->AllocateRequestBlocks(req_id_6, 2, req_block_ids_6, swa_req_block_ids_6,
                                                swa_block_idx_offset_6, mamba_kv_cache_block_id_6);
  EXPECT_EQ(req_block_ids_6.size(), 7);
}

TEST_F(PrefixCacheManagerTest, KunlunDummyBlockNumReservesLeadingPages) {
  delete cache_manager;
  cache_manager_config.kunlun_dummy_block_num = 2;
  cache_manager = NewPrefixCacheManager(cache_manager_config, block_allocator_group_);
  cache_manager->InitializeCachedBlocks();
  if (cache_manager->GetDummyReservedBlockNumber() == 0) {
    GTEST_SKIP() << "dummy pages are reserved only by Kunlun cache manager";
  }

  EXPECT_EQ(cache_manager->GetUsableBlockNumber(), device_block_num - 2);

  std::vector<int> output_token_ids;
  faked_token_generator->GeneratePromptTokens({std::make_pair(1, 48)}, output_token_ids);
  int64_t req_id = 1;
  size_t shared_token_num = 0, shared_block_num = 0, unique_block_num = 0;
  cache_manager->GetRequestPrefixBlockNumber(req_id, output_token_ids, output_token_ids.size(), shared_block_num,
                                             unique_block_num, shared_token_num);
  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  Status status = cache_manager->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                       swa_block_idx_offset, mamba_kv_cache_block_id);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  ASSERT_FALSE(req_block_ids.empty());
  for (int id : req_block_ids) {
    EXPECT_GE(id, 2) << "reserved dummy pages [0, 2) must not be allocated";
  }
}

TEST_F(PrefixCacheManagerTest, FlexibleCacheTest) {
  if (cache_manager != nullptr) {
    delete cache_manager;
  }
  cache_manager_config.min_flexible_cache_num = 32;
  cache_manager = NewPrefixCacheManager(cache_manager_config, block_allocator_group_);
  cache_manager->InitializeCachedBlocks();

  // All blocks should be used.
  EXPECT_EQ(block_allocator_group_->GetDeviceBlockAllocator()->GetFreeBlockNumber(), 0);
  EXPECT_EQ(cache_manager->GetUsableBlockNumber(), UsableDeviceBlocks());
  EXPECT_EQ(cache_manager->GetHostFreeBlockNumber(), host_block_num);

  // Create a faked request.
  std::vector<int> output_token_ids;
  faked_token_generator->GeneratePromptTokens({std::make_pair(1, 89)}, output_token_ids);

  // Check needed block num.
  int64_t req_id = 1;
  size_t shared_token_num;
  size_t shared_block_num;
  size_t unique_block_num;
  cache_manager->GetRequestPrefixBlockNumber(req_id, output_token_ids, output_token_ids.size(), shared_block_num,
                                             unique_block_num, shared_token_num);

  // Allocate request block.
  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  Status status = cache_manager->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                       swa_block_idx_offset, mamba_kv_cache_block_id);
  EXPECT_TRUE(status.OK());

  // Generate new token and update request.
  faked_token_generator->GenerateOneToken(1, output_token_ids);
  bool block_merged = false;
  status = cache_manager->UpdateRequestTokens(req_id, output_token_ids, output_token_ids.size() - 1, req_block_ids,
                                              block_merged, swa_req_block_ids, swa_block_idx_offset);
  EXPECT_TRUE(status.OK());
  int req_id_2 = 2;
  std::vector<int> dst_prefix16_tokens = output_token_ids;
  for (int i = block_token_num; i < dst_prefix16_tokens.size(); i++) {
    dst_prefix16_tokens[i] = (dst_prefix16_tokens[i] + 1) % faked_token_generator->GetVocabSize();
  }
  cache_manager->GetRequestPrefixBlockNumber(req_id_2, dst_prefix16_tokens, dst_prefix16_tokens.size(),
                                             shared_block_num, unique_block_num, shared_token_num);
  int mamba_kv_cache_block_id_2 = -1;
  status = cache_manager->AllocateRequestBlocks(req_id_2, unique_block_num, req_block_ids, swa_req_block_ids,
                                                swa_block_idx_offset, mamba_kv_cache_block_id_2);
  // req 1 |prefix cache tokens|prefix_last_token|delete_token|flexible_cache_token|
  // req 2 |prefix cache tokens|prefix_last_token|flexible_cache_token|
  for (int last_token_num = 1; last_token_num < block_token_num; last_token_num++) {
    for (int delete_token_num = 1; delete_token_num <= block_token_num; delete_token_num++) {
      std::vector<int> dst_tokens;
      int src_token_index = 0;
      for (; src_token_index < shared_token_num + last_token_num; src_token_index++) {
        dst_tokens.push_back(output_token_ids[src_token_index]);
      }
      src_token_index += delete_token_num;
      for (; src_token_index < output_token_ids.size(); src_token_index++) {
        dst_tokens.push_back(output_token_ids[src_token_index]);
      }
      std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
      size_t flexible_cache_len = 0;
      cache_manager->UpdateFlexibleCache(req_id_2, dst_tokens, shared_token_num, flexible_cached_copy_tasks,
                                         flexible_cache_len);
      auto hit_num = output_token_ids.size() / block_token_num * block_token_num - last_token_num - shared_token_num -
                     delete_token_num;
      hit_num = hit_num >= cache_manager_config.min_flexible_cache_num ? hit_num : 0;
      hit_num += last_token_num;
      const size_t max_hit_end = dst_tokens.empty() ? 0 : (dst_tokens.size() - 1);
      if (shared_token_num + cache_manager_config.min_flexible_cache_num + block_token_num * 2 > max_hit_end) {
        hit_num = 0;
      }
      // 硬上限：shared + flexible ≤ seq-1
      if (shared_token_num + hit_num > max_hit_end) {
        hit_num = max_hit_end - shared_token_num;
      }
      EXPECT_EQ(hit_num, flexible_cached_copy_tasks.size());
      EXPECT_EQ(hit_num, flexible_cache_len);
      EXPECT_LE(shared_token_num + flexible_cache_len, max_hit_end);
    }
  }

  cache_manager->DestroyFinishedRequest(req_id);
  cache_manager->DestroyFinishedRequest(req_id_2);
}

TEST_F(PrefixCacheManagerTest, InvalidRequestTest) {
  cache_manager->InitializeCachedBlocks();
  int64_t invalid_id = 999;

  // Allocate request block.
  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  size_t unique_block_num;
  int mamba_kv_cache_block_id = -1;
  Status status = cache_manager->AllocateRequestBlocks(invalid_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                       swa_block_idx_offset, mamba_kv_cache_block_id);
  EXPECT_EQ(status.GetCode(), RET_RUNTIME_FAILED);

  std::vector<int> output_token_ids;
  bool block_merged = false;
  status = cache_manager->UpdateRequestTokens(invalid_id, output_token_ids, 0, req_block_ids, block_merged,
                                              swa_req_block_ids, swa_block_idx_offset);
  EXPECT_EQ(status.GetCode(), RET_RUNTIME_FAILED);
}

// ============================================================================
// SWA (Sliding Window Attention) cache tests
// ============================================================================

// Test fixture that creates a PrefixCacheManager with SWA enabled.
// Configuration:
//   block_token_num = 16
//   sliding_window_size = 32  →  sliding_window_blocks = 2
//   FA blocks: device_block_num = 100
//   SWA blocks: swa_device_block_num = 50  (intentionally smaller to test eviction)
class PrefixCacheManagerSWATest : public testing::Test {
 protected:
  void SetUp() override {
    block_allocator_creation_fn_ = [](MemoryLocation location, size_t block_num, size_t block_size, int rank,
                                      std::shared_ptr<MemoryAllocatorInterface> memory_allocator,
                                      std::shared_ptr<Context> context) {
      return std::make_shared<FakedBlockAllocator>(location, block_num, block_size, rank, memory_allocator, context);
    };

    context_ = std::make_shared<Context>();
    memory_allocator_ = std::make_shared<FakedMemoryAllocator>();

    // FA block allocator group.
    BlockAllocatorGroupConfig fa_group_config;
    fa_group_config.devices = {0, 1};
    fa_group_config.device_block_num = fa_device_block_num;
    fa_group_config.host_block_num = fa_host_block_num;
    fa_group_config.block_size = block_token_num * 1024 * 1024;

    fa_block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                                           block_allocator_creation_fn_);

    // SWA block allocator group (device-only, no host swap for SWA).
    BlockAllocatorGroupConfig swa_group_config;
    swa_group_config.devices = {0};
    swa_group_config.device_block_num = swa_device_block_num;
    swa_group_config.host_block_num = 0;
    swa_group_config.block_size = block_token_num * 1024 * 1024;

    swa_block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(swa_group_config, memory_allocator_,
                                                                            context_, block_allocator_creation_fn_);

    cache_manager_config_.block_token_num = block_token_num;
    cache_manager_config_.tensor_para_size = 2;
    cache_manager_config_.enable_prefix_caching = true;
    cache_manager_config_.sliding_window_size = sliding_window_size;

    cache_manager_ =
        NewPrefixCacheManager(cache_manager_config_, fa_block_allocator_group_, swa_block_allocator_group_);
    cache_manager_->InitializeCachedBlocks();

    faked_token_generator_ = new FakedTokenGenerator();
  }

  void TearDown() override {
    delete faked_token_generator_;
    delete cache_manager_;
  }

  // Run a complete request lifecycle: GetRequestPrefixBlockNumber →
  // AllocateRequestBlocks → UpdateRequestTokens (fills all blocks) →
  // DestroyFinishedRequest.
  // Returns the shared_block_num reported by GetRequestPrefixBlockNumber.
  size_t RunFullRequest(int64_t req_id, const std::vector<int>& token_ids) {
    size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
    cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num);

    std::vector<int> req_block_ids;
    std::vector<int> swa_req_block_ids;
    std::vector<size_t> swa_block_idx_offset;
    int mamba_kv_cache_block_id = -1;
    Status status = cache_manager_->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                          swa_block_idx_offset, mamba_kv_cache_block_id);
    EXPECT_TRUE(status.OK());

    // Simulate filling all blocks by calling UpdateRequestTokens with all tokens.
    bool block_merged = false;
    status = cache_manager_->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                                 swa_req_block_ids, swa_block_idx_offset);
    EXPECT_TRUE(status.OK());

    cache_manager_->DestroyFinishedRequest(req_id);
    return shared_block_num;
  }

  // Run a request up to and including UpdateRequestTokens but WITHOUT calling
  // DestroyFinishedRequest.  The caller is responsible for cleanup.
  // Returns the req_id so the caller can inspect cached_requests_[req_id].
  // Output params req_block_ids / swa_req_block_ids / swa_block_idx_offset are
  // populated so the caller can pass them to subsequent API calls.
  int64_t RunRequestUntilUpdate(int64_t req_id, const std::vector<int>& token_ids, std::vector<int>& req_block_ids,
                                std::vector<int>& swa_req_block_ids, std::vector<size_t>& swa_block_idx_offset) {
    size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
    cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num);

    swa_block_idx_offset.clear();
    int mamba_kv_cache_block_id = -1;
    Status status = cache_manager_->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                          swa_block_idx_offset, mamba_kv_cache_block_id);
    EXPECT_TRUE(status.OK());

    bool block_merged = false;
    status = cache_manager_->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                                 swa_req_block_ids, swa_block_idx_offset);
    EXPECT_TRUE(status.OK());

    return req_id;
  }

 protected:
  CacheManagerConfig cache_manager_config_;
  PrefixCacheManager* cache_manager_ = nullptr;
  FakedTokenGenerator* faked_token_generator_ = nullptr;

  std::shared_ptr<Context> context_ = nullptr;
  std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = nullptr;
  BlockAllocatorCreationFunc block_allocator_creation_fn_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> fa_block_allocator_group_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group_ = nullptr;

  // block_token_num=16, sliding_window_size=32 → sliding_window_blocks=2
  // sliding_window_size 非 const：派生 fixture 会按 linear-attn 的取值（窗口 = 1 块）重建 manager。
  const size_t block_token_num = 16;
  size_t sliding_window_size = 32;
  const size_t sliding_window_blocks = 2;  // ceil(32/16)
  // 仅当 check_token_num % block_token_num == 0 时成立：check-1 再按 block 下取整，比满命中少 1 个 block。
  // 缺口单位是 block，不是「少 1 个 token」。
  const size_t kBlockAlignedSeqMinusOneShortfall = 1;

  const size_t fa_device_block_num = 100;
  const size_t fa_host_block_num = 100;
  const size_t swa_device_block_num = 50;
};

// Ensure every registered request is destroyed even when a fatal assertion exits the test.
class ScopedPrefixTestRequest {
 public:
  // The manager must outlive this guard and the request must already be registered.
  ScopedPrefixTestRequest(PrefixCacheManager* manager, int64_t req_id) : manager_(manager), req_id_(req_id) {}

  // Release the request before the manager and its fake allocators are destroyed.
  ~ScopedPrefixTestRequest() { manager_->DestroyFinishedRequest(req_id_); }

  ScopedPrefixTestRequest(const ScopedPrefixTestRequest&) = delete;
  ScopedPrefixTestRequest& operator=(const ScopedPrefixTestRequest&) = delete;

 private:
  PrefixCacheManager* manager_;
  int64_t req_id_;
};

// Compare full-prompt and chunk-sized allocations at the cache manager under SWA pressure.
TEST(PrefixCacheManagerSplitTest, FirstChunkFitsSwaWhileFullPromptDoesNot) {
  constexpr size_t kBlockTokens = 256;
  constexpr size_t kFaCapacity = 1024;
  // 昆仑把物理块 [0, kunlun_dummy_block_num) 预留为 ATB dummy page（默认 1 块，默认不配
  // 也会被 parser 强制为 1）；NV 后端的 TryReserveDummyPage 恒返回 false，不占块。
  constexpr size_t kDummyReserve = (ACTIVE_DEVICE_TYPE == DEVICE_TYPE_KUNLUN) ? 1 : 0;
  constexpr size_t kSwaCapacity = 318;
  constexpr size_t kPrefixBlocks = 11;
  constexpr size_t kPrefixTokens = kPrefixBlocks * kBlockTokens;
  constexpr size_t kPromptTokens = 184752;
  constexpr size_t kSplitTokens = 8192;
  constexpr size_t kFirstEnd = kPrefixTokens + kSplitTokens;
  constexpr size_t kSwaWindowTokens = 128;

  auto context = std::make_shared<Context>();
  auto memory_allocator = std::make_shared<FakedMemoryAllocator>();
  BlockAllocatorCreationFunc create_allocator = [](MemoryLocation location, size_t block_num, size_t block_size,
                                                   int rank, std::shared_ptr<MemoryAllocatorInterface> allocator,
                                                   std::shared_ptr<Context> allocator_context) {
    return std::make_shared<FakedBlockAllocator>(location, block_num, block_size, rank, allocator, allocator_context);
  };
  BlockAllocatorGroupConfig fa_config;
  fa_config.devices = {0};
  fa_config.device_block_num = kFaCapacity;
  fa_config.host_block_num = 0;
  fa_config.block_size = 1;  // The fake allocator tracks IDs only; it does not allocate KV memory.
  auto fa_group = std::make_shared<FakedBlockAllocatorGroup>(fa_config, memory_allocator, context, create_allocator);
  BlockAllocatorGroupConfig swa_config = fa_config;
  swa_config.device_block_num = kSwaCapacity;
  auto swa_group = std::make_shared<FakedBlockAllocatorGroup>(swa_config, memory_allocator, context, create_allocator);

  CacheManagerConfig config;
  config.block_token_num = kBlockTokens;
  config.tensor_para_size = 1;
  config.enable_prefix_caching = true;
  config.sliding_window_size = kSwaWindowTokens;
  config.enable_non_contiguous_swa_mode = false;
  config.enable_swa_encoder_replay = false;
  std::unique_ptr<PrefixCacheManager> manager(NewPrefixCacheManager(config, fa_group, swa_group));
  manager->InitializeCachedBlocks();
  ASSERT_EQ(manager->GetUsableBlockNumber(), kFaCapacity - kDummyReserve);
  ASSERT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), kSwaCapacity);

  std::vector<int> tokens(kPromptTokens);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int>(i);
  }
  const std::vector<int> seed_tokens(tokens.begin(), tokens.begin() + kPrefixTokens);
  {
    size_t shared = 0, unique = 0, shared_tokens = 0;
    const Status query =
        manager->GetRequestPrefixBlockNumber(1, seed_tokens, seed_tokens.size(), shared, unique, shared_tokens);
    ScopedPrefixTestRequest seed(manager.get(), 1);
    ASSERT_TRUE(query.OK()) << query.GetMessage();
    ASSERT_EQ(shared, 0u);
    ASSERT_EQ(unique, kPrefixBlocks);
    std::vector<int> fa_ids, swa_ids;
    std::vector<size_t> offsets;
    int mamba_id = -1;
    Status status = manager->AllocateRequestBlocks(1, unique, fa_ids, swa_ids, offsets, mamba_id);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
    ASSERT_EQ(fa_ids.size(), kPrefixBlocks);
    ASSERT_EQ(swa_ids.size(), kPrefixBlocks);
    bool merged = false;
    status = manager->UpdateRequestTokens(1, seed_tokens, seed_tokens.size(), fa_ids, merged, swa_ids, offsets);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
    ASSERT_EQ(swa_ids.size(), 1u);
    ASSERT_EQ(offsets, (std::vector<size_t>{10}));
  }
  ASSERT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), kSwaCapacity);

  // A failed full-prompt admission must leave the waiting request and both pools unchanged.
  {
    size_t shared = 0, unique = 0, shared_tokens = 0;
    const Status query = manager->GetRequestPrefixBlockNumber(2, tokens, tokens.size(), shared, unique, shared_tokens);
    ScopedPrefixTestRequest request(manager.get(), 2);
    ASSERT_TRUE(query.OK()) << query.GetMessage();
    ASSERT_EQ(shared, kPrefixBlocks);
    ASSERT_EQ(shared_tokens, kPrefixTokens);
    ASSERT_EQ(unique, 711u);
    const size_t full_blocks = manager->GetRequestStepBlockNumber(2, kPromptTokens);
    ASSERT_EQ(full_blocks, 711u);
    ASSERT_EQ(manager->GetRequestStepBlockNumber(2, kFirstEnd), 33u);
    const size_t fa_before = manager->GetUsableBlockNumber();
    ASSERT_GE(manager->GetRequestUsableBlockNumber(2), full_blocks);
    const size_t swa_before = manager->swa_cache_manager_->GetAvailableBlockCount();
    const size_t swa_free_before = swa_group->GetDeviceBlockAllocator()->GetFreeBlockNumber();
    const auto& reserved = manager->cached_requests_.at(2)->swa_window_fa_block_ids;
    ASSERT_EQ(reserved.size(), 1u);
    ASSERT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(reserved), kSwaCapacity - 1);
    std::vector<int> prospective_offsets;
    EXPECT_LT(manager->swa_cache_manager_->GetAllocatableSWACache(2, kPrefixBlocks, kPrefixBlocks + full_blocks,
                                                                  /*minimum_swa_block_num=*/2,
                                                                  /*disable_swa_block_num_adjust=*/false,
                                                                  prospective_offsets, reserved),
              0);
    std::vector<int> fa_ids, swa_ids;
    std::vector<size_t> offsets;
    int mamba_id = -1;
    const Status status = manager->AllocateRequestBlocks(2, full_blocks, fa_ids, swa_ids, offsets, mamba_id);
    EXPECT_EQ(status.GetCode(), RET_OUT_OF_DEVICE_MEMORY);
    EXPECT_EQ(manager->GetUsableBlockNumber(), fa_before);
    EXPECT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), swa_before);
    EXPECT_EQ(swa_group->GetDeviceBlockAllocator()->GetFreeBlockNumber(), swa_free_before);
    EXPECT_EQ(manager->cached_requests_.at(2)->cached_blocks.size(), kPrefixBlocks);
    EXPECT_EQ(manager->cached_requests_.at(2)->req_state, RequestState::kWaiting);
    EXPECT_TRUE(fa_ids.empty());
    EXPECT_TRUE(swa_ids.empty());
    EXPECT_TRUE(offsets.empty());
  }
  ASSERT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), kSwaCapacity);

  // A fresh request allocates one 8192-token chunk plus the model's next-token reserve.
  {
    size_t shared = 0, unique = 0, shared_tokens = 0;
    const Status query = manager->GetRequestPrefixBlockNumber(3, tokens, tokens.size(), shared, unique, shared_tokens);
    ScopedPrefixTestRequest request(manager.get(), 3);
    ASSERT_TRUE(query.OK()) << query.GetMessage();
    ASSERT_EQ(shared, kPrefixBlocks);
    ASSERT_EQ(shared_tokens, kPrefixTokens);
    ASSERT_EQ(kFirstEnd, 11008u);
    const size_t step_blocks = manager->GetRequestStepBlockNumber(3, kFirstEnd);
    ASSERT_EQ(step_blocks, 33u);
    std::vector<int> fa_ids, swa_ids;
    std::vector<size_t> offsets;
    int mamba_id = -1;
    const Status status = manager->AllocateRequestBlocks(3, step_blocks, fa_ids, swa_ids, offsets, mamba_id);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
    ASSERT_EQ(fa_ids.size(), 44u);   // 11 shared + 32 data + 1 next-token reserve.
    ASSERT_EQ(swa_ids.size(), 34u);  // One shared window block + 33 newly allocated blocks.
    ASSERT_EQ(offsets.size(), swa_ids.size());
    ASSERT_EQ(manager->cached_requests_.at(3)->cached_blocks.size(), fa_ids.size());
    EXPECT_EQ(swa_group->GetDeviceBlockAllocator()->GetUsedBlockNumber(), 44u);  // 11 seed + 33 new.
    EXPECT_EQ(swa_group->GetDeviceBlockAllocator()->GetFreeBlockNumber(), kSwaCapacity - 44);
    EXPECT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), kSwaCapacity - 34);
    EXPECT_EQ(manager->GetUsableBlockNumber(), kFaCapacity - kDummyReserve - 44);
    EXPECT_EQ(mamba_id, -1);
    for (size_t i = 0; i < swa_ids.size(); ++i) {
      const size_t index = 10 + i;
      EXPECT_EQ(offsets[i], index);
      const auto* fa_block = manager->cached_requests_.at(3)->cached_blocks[index];
      EXPECT_EQ(fa_ids[index], fa_block->memory_block_id);
      EXPECT_EQ(swa_ids[i], manager->swa_cache_manager_->GetSWAMemoryBlockId(fa_block->block_id));
      EXPECT_EQ(manager->swa_cache_manager_->IsSWABlockValid(fa_block->block_id), i == 0);
    }
    // Indices 11..42 cover every split token; index 43 reserves the next model token.
    EXPECT_EQ(offsets.front(), 10u);
    EXPECT_EQ(offsets.back(), kFirstEnd / kBlockTokens);
    EXPECT_EQ(manager->GetRequestStepBlockNumber(3, kFirstEnd), 0u);
  }
  EXPECT_EQ(manager->GetUsableBlockNumber(), kFaCapacity - kDummyReserve);
  EXPECT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), kSwaCapacity);

  // Keep another request alive to test the exact usable-SWA threshold after reserving the shared tail.
  for (size_t held_blocks : {285u, 284u}) {
    const int64_t holder_id = static_cast<int64_t>(held_blocks);
    const int64_t target_id = holder_id + 1000;
    const std::vector<int> holder_tokens(held_blocks * kBlockTokens, -1);
    size_t shared = 0, unique = 0, shared_tokens = 0;
    Status query = manager->GetRequestPrefixBlockNumber(holder_id, holder_tokens, holder_tokens.size(), shared, unique,
                                                        shared_tokens);
    ScopedPrefixTestRequest holder(manager.get(), holder_id);
    ASSERT_TRUE(query.OK()) << query.GetMessage();
    ASSERT_EQ(shared, 0u);
    ASSERT_EQ(unique, held_blocks);
    std::vector<int> holder_fa, holder_swa;
    std::vector<size_t> holder_offsets;
    int holder_mamba = -1;
    Status status =
        manager->AllocateRequestBlocks(holder_id, held_blocks, holder_fa, holder_swa, holder_offsets, holder_mamba);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
    ASSERT_EQ(holder_swa.size(), held_blocks);

    query = manager->GetRequestPrefixBlockNumber(target_id, tokens, tokens.size(), shared, unique, shared_tokens);
    ScopedPrefixTestRequest target(manager.get(), target_id);
    ASSERT_TRUE(query.OK()) << query.GetMessage();
    ASSERT_EQ(shared, kPrefixBlocks);
    ASSERT_EQ(shared_tokens, kPrefixTokens);
    const auto& reserved = manager->cached_requests_.at(target_id)->swa_window_fa_block_ids;
    ASSERT_EQ(reserved.size(), 1u);
    EXPECT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), kSwaCapacity - held_blocks);
    EXPECT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(reserved), kSwaCapacity - held_blocks - 1);
    const size_t step_blocks = manager->GetRequestStepBlockNumber(target_id, kFirstEnd);
    ASSERT_EQ(step_blocks, 33u);
    std::vector<int> target_fa, target_swa;
    std::vector<size_t> target_offsets;
    int target_mamba = -1;
    status =
        manager->AllocateRequestBlocks(target_id, step_blocks, target_fa, target_swa, target_offsets, target_mamba);
    if (held_blocks == 285) {
      EXPECT_EQ(status.GetCode(), RET_OUT_OF_DEVICE_MEMORY);  // 32 after excluding the reserved tail.
      EXPECT_TRUE(target_fa.empty());
      EXPECT_TRUE(target_swa.empty());
      EXPECT_TRUE(target_offsets.empty());
    } else {
      ASSERT_TRUE(status.OK()) << status.GetMessage();  // Exactly 33 after excluding the reserved tail.
      EXPECT_EQ(target_fa.size(), 44u);
      ASSERT_EQ(target_swa.size(), 34u);
      ASSERT_EQ(target_offsets.size(), 34u);
      EXPECT_EQ(target_offsets.front(), 10u);
      EXPECT_EQ(target_offsets.back(), 43u);
      EXPECT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), 0u);
    }
  }
  EXPECT_EQ(manager->GetUsableBlockNumber(), kFaCapacity - kDummyReserve);
  EXPECT_EQ(manager->swa_cache_manager_->GetAvailableBlockCount(), kSwaCapacity);
}

// Test: SWA blocks are allocated alongside FA blocks and reported in swa_req_block_ids.
// After UpdateRequestTokens the SWA blocks become shareable.
// After DestroyFinishedRequest the SWA blocks become reclaimable.
TEST_F(PrefixCacheManagerSWATest, SWABlockAllocatedWithFABlock) {
  // 5 full blocks = 80 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 80}}, token_ids);

  int64_t req_id = 1;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                              shared_token_num);

  // No prefix cache yet.
  EXPECT_EQ(shared_block_num, 0u);
  EXPECT_EQ(unique_block_num, 5u);  // 80/16 = 5

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  Status status = cache_manager_->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                        swa_block_idx_offset, mamba_kv_cache_block_id);
  EXPECT_TRUE(status.OK());

  // FA blocks allocated.
  EXPECT_EQ(req_block_ids.size(), 5u);

  // SWA blocks should be allocated for all 5 new FA blocks.
  // swa_window_fa_block_ids covers all 5 blocks (window = 2, but all are new).
  EXPECT_EQ(swa_req_block_ids.size(), 5u);

  // swa_block_idx_offset should point to the first SWA window block (index 0).
  EXPECT_EQ(swa_block_idx_offset[0], 0u);

  // Fill all blocks.
  bool block_merged = false;
  status = cache_manager_->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                               swa_req_block_ids, swa_block_idx_offset);
  EXPECT_TRUE(status.OK());

  // After UpdateRequestTokens the SWA blocks for blocks 0-2 (outside window) should
  // have been marked reclaimable (window covers last 2 blocks: indices 3 and 4).
  // swa_req_block_ids should now contain only the 2 window blocks.
  EXPECT_EQ(swa_req_block_ids.size(), 2u);
  EXPECT_EQ(swa_block_idx_offset[0], 3u);  // window starts at block index 3

  // Verify SWA manager state via the public accessor on the cache manager.
  // All 5 FA blocks should have valid (shareable) SWA blocks.
  for (size_t i = 0; i < 5; ++i) {
    size_t fa_block_id = cache_manager_->cached_requests_[req_id]->cached_blocks[i]->block_id;
    EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(fa_block_id));
  }

  cache_manager_->DestroyFinishedRequest(req_id);
}

// DropUnbacked 清空 SWA 窗口后，FA 仍在；decode 再 Allocate(0) 不能因 SWA 缺口 abort。
TEST_F(PrefixCacheManagerSWATest, AllocateZeroBlocksAfterSwaDropDoesNotAbort) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 80}}, token_ids);  // 5 FA blocks

  int64_t req_id = 1;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                          swa_block_idx_offset, mamba_kv_cache_block_id)
                  .OK());
  bool block_merged = false;
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                        swa_req_block_ids, swa_block_idx_offset)
                  .OK());

  // keep_start 超过全部 SWA 下标 → 窗口清空，FA 仍保留。
  ASSERT_TRUE(cache_manager_
                  ->DropUnbackedSwaBlocks(req_id, /*keep_start_block_idx=*/100, swa_req_block_ids, swa_block_idx_offset)
                  .OK());
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->swa_window_fa_block_ids.empty());
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->cached_blocks.size(), 5u);

  // 模拟 decode 步：FA 已够，req_step_block_num=0。修复前会 CHECK abort。
  Status status = cache_manager_->AllocateRequestBlocks(req_id, /*block_num=*/0, req_block_ids, swa_req_block_ids,
                                                        swa_block_idx_offset, mamba_kv_cache_block_id);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->cached_blocks.size(), 5u);

  cache_manager_->DestroyFinishedRequest(req_id);
}

// Test: Normal prefix cache hit with SWA enabled (design doc §5.1).
// Request A fills 8 blocks; Request B 同 token，查询硬上限 seq-1 → shared=7。
TEST_F(PrefixCacheManagerSWATest, NormalPrefixCacheHitWithSWA) {
  // 8 full blocks = 128 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 128}}, token_ids);

  // Request A: fill the prefix tree.
  RunFullRequest(1, token_ids);

  // Request B: same tokens，命中受 check-1 限制。
  int64_t req_id_b = 2;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id_b, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                              shared_token_num);

  const size_t total_blocks = token_ids.size() / block_token_num;
  const size_t expected_shared = total_blocks - kBlockAlignedSeqMinusOneShortfall;
  EXPECT_EQ(shared_block_num, expected_shared);
  EXPECT_EQ(unique_block_num, kBlockAlignedSeqMinusOneShortfall);
  EXPECT_EQ(shared_token_num, expected_shared * block_token_num);

  // 窗口仅覆盖 sliding_window_blocks 个 block。
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_b]->swa_window_fa_block_ids.size(), sliding_window_blocks);
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_b]->swa_window_block_idxs.front(),
            expected_shared - sliding_window_blocks);

  cache_manager_->DestroyFinishedRequest(req_id_b);
}

// Test: SWA block eviction causes prefix cache truncation (design doc §5.2).
// After Request A fills 8 blocks, we manually evict the SWA block for block 5
// (index 5, 0-based) by calling FreeSWABlock.  Request C should then see
// shared_block_num = 5 (blocks 0-4 form a valid window ending at index 5).
TEST_F(PrefixCacheManagerSWATest, SWABlockEvictionTruncatesPrefixCache) {
  // 8 full blocks = 128 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 128}}, token_ids);

  // Request A: fill the prefix tree.
  RunFullRequest(1, token_ids);

  // Probe with 120 tokens (7 blocks)，与 length-1 后满 128 可命中的 block 数一致，再在可见范围内驱逐 SWA。
  int64_t req_id_probe = 99;
  size_t sb = 0, ub = 0, st = 0;
  constexpr size_t k_probe_tokens = 120;  // 7 * block_token_num
  cache_manager_->GetRequestPrefixBlockNumber(req_id_probe, token_ids, k_probe_tokens, sb, ub, st);
  ASSERT_EQ(sb, 7u);

  // Evict the SWA block for block index 5.
  size_t evict_fa_block_id = cache_manager_->cached_requests_[req_id_probe]->cached_blocks[5]->block_id;
  cache_manager_->swa_cache_manager_->SetReclaimable(req_id_probe, evict_fa_block_id);
  cache_manager_->swa_cache_manager_->FreeSWABlock(evict_fa_block_id);

  // Evict block index 6 (probe 仅匹配 7 个 block，无 index 7)。
  size_t evict_fa_block_id_6 = cache_manager_->cached_requests_[req_id_probe]->cached_blocks[6]->block_id;
  cache_manager_->swa_cache_manager_->SetReclaimable(req_id_probe, evict_fa_block_id_6);
  cache_manager_->swa_cache_manager_->FreeSWABlock(evict_fa_block_id_6);

  cache_manager_->DestroyFinishedRequest(req_id_probe);

  // Request C: same tokens (128). 块 5/6 的 SWA 已驱逐，last_swa_valid_idx 停在 5。
  int64_t req_id_c = 3;
  cache_manager_->GetRequestPrefixBlockNumber(req_id_c, token_ids, token_ids.size(), sb, ub, st);

  EXPECT_EQ(sb, 5u);
  EXPECT_EQ(ub, 3u);

  EXPECT_EQ(cache_manager_->cached_requests_[req_id_c]->swa_window_fa_block_ids.size(), sliding_window_blocks);
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_c]->swa_window_block_idxs.front(), 3u);

  cache_manager_->DestroyFinishedRequest(req_id_c);
}

// Test: SWA window slides as tokens are generated (design doc §4.5).
// After allocating 6 blocks (96 tokens), UpdateRequestTokens is called with
// increasing shareable_kvcache_token_num values to simulate token generation.
// Blocks that slide out of the window should become reclaimable.
TEST_F(PrefixCacheManagerSWATest, SWAWindowSlides) {
  // 6 full blocks = 96 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 96}}, token_ids);

  int64_t req_id = 1;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                              shared_token_num);
  EXPECT_EQ(shared_block_num, 0u);
  EXPECT_EQ(unique_block_num, 6u);

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  Status status = cache_manager_->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                        swa_block_idx_offset, mamba_kv_cache_block_id);
  EXPECT_TRUE(status.OK());

  // All 6 SWA blocks allocated.
  EXPECT_EQ(swa_req_block_ids.size(), 6u);

  // Simulate filling 2 blocks (32 tokens).  Window = 32 tokens = 2 blocks.
  // swa_left_block = (32 - 32) / 16 = 0 → no blocks slide out yet.
  bool block_merged = false;
  status = cache_manager_->UpdateRequestTokens(req_id, token_ids, 32, req_block_ids, block_merged, swa_req_block_ids,
                                               swa_block_idx_offset);
  EXPECT_TRUE(status.OK());
  // Window covers blocks 0-1; no blocks have slid out.
  EXPECT_EQ(swa_req_block_ids.size(), 6u);
  EXPECT_EQ(swa_block_idx_offset[0], 0u);

  // Simulate filling 4 blocks (64 tokens).
  // swa_left_block = (64 - 32) / 16 = 2 → blocks 0 and 1 slide out.
  status = cache_manager_->UpdateRequestTokens(req_id, token_ids, 64, req_block_ids, block_merged, swa_req_block_ids,
                                               swa_block_idx_offset);
  EXPECT_TRUE(status.OK());
  // Window now covers blocks 2-3; blocks 0 and 1 have slid out.
  EXPECT_EQ(swa_req_block_ids.size(), 4u);
  EXPECT_EQ(swa_block_idx_offset[0], 2u);

  // Simulate filling 6 blocks (96 tokens).
  // swa_left_block = (96 - 32) / 16 = 4 → blocks 2 and 3 also slide out.
  cache_manager_->BeginSwaPutHold(req_id);
  status = cache_manager_->UpdateRequestTokens(req_id, token_ids, 96, req_block_ids, block_merged, swa_req_block_ids,
                                               swa_block_idx_offset);
  EXPECT_TRUE(status.OK());
  // The put still reads blocks 2 and 3, so keep them until completion.
  EXPECT_EQ(swa_req_block_ids.size(), 4u);
  EXPECT_EQ(swa_block_idx_offset, (std::vector<size_t>{2, 3, 4, 5}));
  cache_manager_->EndSwaPutHold(req_id);
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->swa_window_block_idxs, (std::vector<size_t>{4, 5}));
  // Refresh the caller's output arrays after the deferred window trim.
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_id, token_ids, 96, req_block_ids, block_merged, swa_req_block_ids,
                                        swa_block_idx_offset)
                  .OK());
  // Window now covers blocks 4-5; blocks 0-3 have slid out.
  EXPECT_EQ(swa_req_block_ids.size(), 2u);
  EXPECT_EQ(swa_block_idx_offset[0], 4u);

  // Verify that the SWA blocks for blocks 0-3 are now reclaimable (valid but reclaimable).
  // We check via IsSWABlockValid: shareable blocks remain valid even when reclaimable.
  for (size_t i = 0; i < 4; ++i) {
    size_t fa_block_id = cache_manager_->cached_requests_[req_id]->cached_blocks[i]->block_id;
    EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(fa_block_id));
  }

  cache_manager_->DestroyFinishedRequest(req_id);
}

TEST_F(PrefixCacheManagerSWATest, SWAWindowSlidesWithFewerBlockIndicesThanIds) {
  for (size_t idx_count : {3u, 0u, 5u}) {
    SCOPED_TRACE(testing::Message() << "idx_count=" << idx_count);
    const int64_t req_id = 100 + idx_count;
    std::vector<int> token_ids;
    faked_token_generator_->GeneratePromptTokens({{static_cast<int>(req_id), 96}}, token_ids);
    size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
    cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num);
    ScopedPrefixTestRequest request_guard(cache_manager_, req_id);
    ASSERT_EQ(unique_block_num, 6u);

    std::vector<int> req_block_ids, swa_req_block_ids;
    std::vector<size_t> swa_block_idx_offsets;
    int mamba_kv_cache_block_id = -1;
    ASSERT_TRUE(cache_manager_
                    ->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                            swa_block_idx_offsets, mamba_kv_cache_block_id)
                    .OK());
    auto* request = cache_manager_->cached_requests_.at(req_id).get();
    const auto original_ids = request->swa_window_fa_block_ids;
    const auto original_idxs = request->swa_window_block_idxs;
    ASSERT_EQ(original_ids.size(), 6u);
    ASSERT_EQ(original_idxs, (std::vector<size_t>{0, 1, 2, 3, 4, 5}));
    // Give the shorter array its own allocation so stale capacity cannot hide an out-of-bounds read.
    std::vector<size_t>(original_idxs.begin(), original_idxs.begin() + idx_count).swap(request->swa_window_block_idxs);
    const size_t available_before = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();

    bool block_merged = false;
    ASSERT_TRUE(cache_manager_
                    ->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                          swa_req_block_ids, swa_block_idx_offsets)
                    .OK());

    // At 96 tokens the left boundary is block 4. Release only expired entries with known indices;
    // unmatched IDs stay held, and only complete pairs may appear in the rebuilt output arrays.
    const size_t released = std::min(idx_count, size_t{4});
    const std::vector<size_t> expected_ids(original_ids.begin() + released, original_ids.end());
    const std::vector<size_t> expected_idxs(original_idxs.begin() + released, original_idxs.begin() + idx_count);
    EXPECT_EQ(request->swa_window_fa_block_ids, expected_ids);
    EXPECT_EQ(request->swa_window_block_idxs, expected_idxs);
    EXPECT_EQ(swa_block_idx_offsets, expected_idxs);
    std::vector<int> expected_memory_ids;
    for (size_t i = 0; i < expected_idxs.size(); ++i) {
      expected_memory_ids.push_back(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(req_id, expected_ids[i]));
    }
    EXPECT_EQ(swa_req_block_ids, expected_memory_ids);
    EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), available_before + released);
  }
}

// Test: DestroyFinishedRequest marks all SWA window blocks as reclaimable.
TEST_F(PrefixCacheManagerSWATest, DestroyFinishedRequestReleasesSWAWindow) {
  // 4 full blocks = 64 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 64}}, token_ids);

  int64_t req_id = 1;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                              shared_token_num);

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  Status status = cache_manager_->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                                        swa_block_idx_offset, mamba_kv_cache_block_id);
  EXPECT_TRUE(status.OK());

  bool block_merged = false;
  status = cache_manager_->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                               swa_req_block_ids, swa_block_idx_offset);
  EXPECT_TRUE(status.OK());

  // After UpdateRequestTokens with 64 tokens and window=32:
  // swa_left_block = (64-32)/16 = 2 → blocks 0 and 1 slid out.
  // swa_window_fa_block_ids should contain blocks 2 and 3.
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->swa_window_fa_block_ids.size(), 2u);

  // Collect the FA block ids still in the window before destroy.
  std::vector<size_t> window_ids = cache_manager_->cached_requests_[req_id]->swa_window_fa_block_ids;

  cache_manager_->DestroyFinishedRequest(req_id);

  // After destroy, the SWA blocks for the window blocks should still be valid
  // (shareable) but now reclaimable.  IsSWABlockValid returns true for shareable
  // blocks regardless of reclaimable state.
  for (size_t fa_block_id : window_ids) {
    EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(fa_block_id));
  }

  // The available count should have increased (reclaimable blocks are counted).
  size_t available = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();
  EXPECT_GE(available, 2u);
}

// Scenario 1: Request A fills the prefix tree; Request B 同 token，length-1 → shared=3/ub=1，
// 前 3 个 FA block 共享，第 4 个需新分配。
// Scenario 2: merge source 分别覆盖即时回收和 inflight 延迟回收。
TEST_F(PrefixCacheManagerSWATest, SWABlockFreedOnFABlockMerge) {
  // 4 full blocks = 64 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 64}}, token_ids);

  // -----------------------------------------------------------------------
  // Scenario 1: Request A fills the prefix tree first; Request B hits prefix
  // cache（shared=3, unique=1，由 check-1 硬上限决定）。
  // -----------------------------------------------------------------------

  // Request A fills the prefix tree.
  {
    std::vector<int> rbi_a, srbi_a;
    std::vector<size_t> sbo_a;
    RunRequestUntilUpdate(1, token_ids, rbi_a, srbi_a, sbo_a);
    std::vector<PrefixCachedBlock*> blocks_a = cache_manager_->cached_requests_[1]->cached_blocks;
    cache_manager_->DestroyFinishedRequest(1);

    size_t swa_free_before_b = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();

    int64_t req_id_b = 2;
    size_t sb = 0, ub = 0, st = 0;
    cache_manager_->GetRequestPrefixBlockNumber(req_id_b, token_ids, token_ids.size(), sb, ub, st);
    const size_t total_blocks = token_ids.size() / block_token_num;
    const size_t expected_shared = total_blocks - kBlockAlignedSeqMinusOneShortfall;
    EXPECT_EQ(sb, expected_shared);
    EXPECT_EQ(ub, kBlockAlignedSeqMinusOneShortfall);

    std::vector<int> req_block_ids_b;
    std::vector<int> swa_req_block_ids_b;
    std::vector<size_t> swa_block_idx_offset_b;
    int mamba_kv_cache_block_id_b = -1;
    Status status = cache_manager_->AllocateRequestBlocks(req_id_b, ub, req_block_ids_b, swa_req_block_ids_b,
                                                          swa_block_idx_offset_b, mamba_kv_cache_block_id_b);
    EXPECT_TRUE(status.OK());

    // 需为最后 1 个 block 新分配 1 个 SWA block。
    size_t swa_free_after_b = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();
    EXPECT_EQ(swa_free_before_b, swa_free_after_b + 1);

    // 前 expected_shared 个 FA block 与 Request A 相同；最后一个为新分配。
    ASSERT_EQ(cache_manager_->cached_requests_[req_id_b]->cached_blocks.size(), total_blocks);
    for (size_t i = 0; i < expected_shared; ++i) {
      EXPECT_EQ(cache_manager_->cached_requests_[req_id_b]->cached_blocks[i], blocks_a[i])
          << "FA block mismatch at index " << i;
    }
    EXPECT_NE(cache_manager_->cached_requests_[req_id_b]->cached_blocks[total_blocks - 1], blocks_a[total_blocks - 1]);

    // Phase 2 窗口 2 个 block；Allocate 为第 4 个 FA block 再追加 1 个 SWA → 共 3 个。
    EXPECT_EQ(cache_manager_->cached_requests_[req_id_b]->swa_window_fa_block_ids.size(), sliding_window_blocks + 1);
    EXPECT_EQ(cache_manager_->cached_requests_[req_id_b]->swa_window_block_idxs.front(),
              expected_shared - sliding_window_blocks);

    cache_manager_->DestroyFinishedRequest(req_id_b);
  }

  // -----------------------------------------------------------------------
  // Scenario 2: Two independent requests (C and D) are created with the same
  // tokens before either is committed to the prefix tree.  Both allocate their
  // own unique FA and SWA blocks. D merges one block immediately, then keeps
  // the remaining sources alive for its already-issued successor.
  // -----------------------------------------------------------------------
  {
    // Use a fresh set of tokens so there is no prefix cache hit from Scenario 1.
    std::vector<int> token_ids_cd;
    faked_token_generator_->GeneratePromptTokens({{2, 64}}, token_ids_cd);

    int64_t req_id_c = 3;
    int64_t req_id_d = 4;

    // Both requests call GetRequestPrefixBlockNumber before either is committed.
    // Neither should see any shared blocks.
    size_t sb_c = 0, ub_c = 0, st_c = 0;
    cache_manager_->GetRequestPrefixBlockNumber(req_id_c, token_ids_cd, token_ids_cd.size(), sb_c, ub_c, st_c);
    EXPECT_EQ(sb_c, 0u);
    EXPECT_EQ(ub_c, 4u);

    size_t sb_d = 0, ub_d = 0, st_d = 0;
    cache_manager_->GetRequestPrefixBlockNumber(req_id_d, token_ids_cd, token_ids_cd.size(), sb_d, ub_d, st_d);
    EXPECT_EQ(sb_d, 0u);
    EXPECT_EQ(ub_d, 4u);

    // Both requests allocate their own unique FA and SWA blocks.
    std::vector<int> req_block_ids_c, swa_req_block_ids_c;
    std::vector<size_t> swa_block_idx_offset_c;
    int mamba_kv_cache_block_id_c = -1;
    Status status = cache_manager_->AllocateRequestBlocks(req_id_c, ub_c, req_block_ids_c, swa_req_block_ids_c,
                                                          swa_block_idx_offset_c, mamba_kv_cache_block_id_c);
    EXPECT_TRUE(status.OK());
    EXPECT_EQ(req_block_ids_c.size(), 4u);
    EXPECT_EQ(swa_req_block_ids_c.size(), 4u);

    std::vector<int> req_block_ids_d, swa_req_block_ids_d;
    std::vector<size_t> swa_block_idx_offset_d;
    int mamba_kv_cache_block_id_d = -1;
    status = cache_manager_->AllocateRequestBlocks(req_id_d, ub_d, req_block_ids_d, swa_req_block_ids_d,
                                                   swa_block_idx_offset_d, mamba_kv_cache_block_id_d);
    EXPECT_TRUE(status.OK());
    EXPECT_EQ(req_block_ids_d.size(), 4u);
    EXPECT_EQ(swa_req_block_ids_d.size(), 4u);

    // Before UpdateRequestTokens the last blocks are distinct (each request owns its own).
    EXPECT_NE(cache_manager_->cached_requests_[req_id_c]->cached_blocks.back(),
              cache_manager_->cached_requests_[req_id_d]->cached_blocks.back());
    const std::vector<PrefixCachedBlock*> request_d_original_blocks =
        cache_manager_->cached_requests_[req_id_d]->cached_blocks;

    // Request C calls UpdateRequestTokens first — its last block is appended to the tree.
    bool block_merged_c = false;
    status = cache_manager_->UpdateRequestTokens(req_id_c, token_ids_cd, token_ids_cd.size(), req_block_ids_c,
                                                 block_merged_c, swa_req_block_ids_c, swa_block_idx_offset_c);
    EXPECT_TRUE(status.OK());

    // Without a successor, keep the original immediate-recycle behavior.
    const size_t swa_free_before_immediate =
        swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();
    bool block_merged_d = false;
    status = cache_manager_->UpdateRequestTokens(req_id_d, token_ids_cd, block_token_num, req_block_ids_d,
                                                 block_merged_d, swa_req_block_ids_d, swa_block_idx_offset_d);
    EXPECT_TRUE(status.OK());
    EXPECT_TRUE(block_merged_d);
    EXPECT_TRUE(cache_manager_->cached_requests_[req_id_d]->deferred_recycle_blocks.empty());
    EXPECT_EQ(swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber(),
              swa_free_before_immediate + 1);

    // C's second SWA block has slid out of its live window and is reclaimable. Evict it so
    // the deferred update covers transfer-to-dst as well as dst-already-present.
    const size_t merged_destination_fa_block_id =
        cache_manager_->cached_requests_[req_id_c]->cached_blocks[1]->block_id;
    const size_t merged_source_fa_block_id = request_d_original_blocks[1]->block_id;
    const int source_swa_memory_block_id =
        cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(merged_source_fa_block_id);
    ASSERT_GE(source_swa_memory_block_id, 0);
    cache_manager_->swa_cache_manager_->FreeSWABlock(merged_destination_fa_block_id);
    ASSERT_LT(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(merged_destination_fa_block_id), 0);
    const size_t swa_free_before_update = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();
    const size_t fa_free_before_update = cache_manager_->free_cached_blocks_.size();

    // The remaining sources are still referenced by an already-issued successor.
    block_merged_d = false;
    status = cache_manager_->UpdateRequestTokens(req_id_d, token_ids_cd, token_ids_cd.size(), req_block_ids_d,
                                                 block_merged_d, swa_req_block_ids_d, swa_block_idx_offset_d,
                                                 /*defer_merged_block_recycle=*/true);
    EXPECT_TRUE(status.OK());
    EXPECT_TRUE(block_merged_d);

    // After merge: C and D must share the same last FA block pointer.
    EXPECT_EQ(cache_manager_->cached_requests_[req_id_c]->cached_blocks.back(),
              cache_manager_->cached_requests_[req_id_d]->cached_blocks.back())
        << "Expected last FA block to be merged (same pointer) after both UpdateRequestTokens calls";

    // After merge: C and D must share the same SWA window FA block ids.
    EXPECT_EQ(cache_manager_->cached_requests_[req_id_c]->swa_window_fa_block_ids,
              cache_manager_->cached_requests_[req_id_d]->swa_window_fa_block_ids)
        << "Expected SWA window FA block ids to match after merge";

    // D's already-issued successor still references its original FA/SWA metadata.
    // Keep all merge sources out of both free pools until that successor retires.
    const auto& deferred_recycle_blocks = cache_manager_->cached_requests_[req_id_d]->deferred_recycle_blocks;
    const size_t expected_deferred_block_count = request_d_original_blocks.size() - 1;
    ASSERT_EQ(deferred_recycle_blocks.size(), expected_deferred_block_count);
    for (size_t i = 0; i < deferred_recycle_blocks.size(); ++i) {
      EXPECT_EQ(deferred_recycle_blocks[i], request_d_original_blocks[i + 1]);
    }
    EXPECT_EQ(cache_manager_->free_cached_blocks_.size(), fa_free_before_update);
    const size_t swa_free_after_update = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();
    EXPECT_EQ(swa_free_after_update, swa_free_before_update);
    EXPECT_LT(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(merged_source_fa_block_id), 0);
    EXPECT_EQ(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(merged_destination_fa_block_id),
              source_swa_memory_block_id);

    cache_manager_->DestroyFinishedRequest(req_id_d);
    EXPECT_EQ(cache_manager_->free_cached_blocks_.size(), fa_free_before_update + expected_deferred_block_count);
    EXPECT_EQ(swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber(),
              swa_free_before_update + expected_deferred_block_count - 1);
    EXPECT_EQ(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(merged_destination_fa_block_id),
              source_swa_memory_block_id);
    cache_manager_->DestroyFinishedRequest(req_id_c);
  }
}

// Test: Two independent requests merge blocks in two UpdateRequestTokens steps.
// After the first step the SWA window has already slid forward, so the second
// merge only partially overlaps the window (swa_window_block_idxs.front() > 0).
// Verifies that AppendFilledCachedBlock correctly updates swa_window_fa_block_ids
// only for the blocks that are still inside the window.
//
// Setup (block_token_num=16, sliding_window_size=32 → window=2 blocks):
//   6 blocks = 96 tokens.
//   Request C fills all 6 blocks in one shot.
//   Request D allocates 6 independent blocks, then calls UpdateRequestTokens twice:
//     Step 1: 64 tokens → fills blocks 0-3, window slides to start_idx=2.
//     Step 2: 96 tokens → fills blocks 4-5 (merge with C), window slides to start_idx=4.
//   After both steps D's swa_window_fa_block_ids must equal C's {c_b4, c_b5}.
TEST_F(PrefixCacheManagerSWATest, SWAMergePartialWindowHit) {
  // 6 full blocks = 96 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{3, 96}}, token_ids);

  int64_t req_id_c = 10;
  int64_t req_id_d = 11;

  // Both requests call GetRequestPrefixBlockNumber before either commits to the
  // tree, so both see sb=0, ub=6 and allocate independent blocks.
  size_t sb_c = 0, ub_c = 0, st_c = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id_c, token_ids, token_ids.size(), sb_c, ub_c, st_c);
  EXPECT_EQ(sb_c, 0u);
  EXPECT_EQ(ub_c, 6u);

  size_t sb_d = 0, ub_d = 0, st_d = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id_d, token_ids, token_ids.size(), sb_d, ub_d, st_d);
  EXPECT_EQ(sb_d, 0u);
  EXPECT_EQ(ub_d, 6u);

  std::vector<int> req_block_ids_c, swa_req_block_ids_c;
  std::vector<size_t> swa_block_idx_offset_c;
  int mamba_kv_cache_block_id_c = -1;
  EXPECT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_id_c, ub_c, req_block_ids_c, swa_req_block_ids_c, swa_block_idx_offset_c,
                                          mamba_kv_cache_block_id_c)
                  .OK());

  std::vector<int> req_block_ids_d, swa_req_block_ids_d;
  std::vector<size_t> swa_block_idx_offset_d;
  int mamba_kv_cache_block_id_d = -1;
  EXPECT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_id_d, ub_d, req_block_ids_d, swa_req_block_ids_d, swa_block_idx_offset_d,
                                          mamba_kv_cache_block_id_d)
                  .OK());
  EXPECT_EQ(req_block_ids_d.size(), 6u);
  EXPECT_EQ(swa_req_block_ids_d.size(), 6u);

  // Before any UpdateRequestTokens: C and D own distinct blocks.
  EXPECT_NE(cache_manager_->cached_requests_[req_id_c]->cached_blocks.back(),
            cache_manager_->cached_requests_[req_id_d]->cached_blocks.back());

  // ── Request C: fill all 6 blocks in one shot ──────────────────────────────
  bool block_merged_c = false;
  EXPECT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_id_c, token_ids, token_ids.size(), req_block_ids_c, block_merged_c,
                                        swa_req_block_ids_c, swa_block_idx_offset_c)
                  .OK());
  // After C's update: window slides to start_idx=4, ids=[c_b4, c_b5].
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_c]->swa_window_block_idxs.front(), 4u);
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_c]->swa_window_fa_block_ids.size(), 2u);
  std::vector<size_t> swa_window_c = cache_manager_->cached_requests_[req_id_c]->swa_window_fa_block_ids;

  // ── Step 1: D fills blocks 0-3 (64 tokens) ───────────────────────────────
  // After this call the SWA window slides: swa_left_block=(64-32)/16=2,
  // so blocks 0-1 slide out → start_idx=2, ids=[c_b2, c_b3, d_b4, d_b5].
  bool block_merged_d = false;
  EXPECT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_id_d, token_ids, 64, req_block_ids_d, block_merged_d, swa_req_block_ids_d,
                                        swa_block_idx_offset_d)
                  .OK());
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_d]->swa_window_block_idxs.front(), 2u);
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_d]->swa_window_fa_block_ids.size(), 4u);

  // The first two entries in D's window must now be C's block ids (merged).
  const auto& ids_d_after_step1 = cache_manager_->cached_requests_[req_id_d]->swa_window_fa_block_ids;
  EXPECT_EQ(ids_d_after_step1[0], cache_manager_->cached_requests_[req_id_c]->cached_blocks[2]->block_id)
      << "D's window[0] should be C's block 2 after merge";
  EXPECT_EQ(ids_d_after_step1[1], cache_manager_->cached_requests_[req_id_c]->cached_blocks[3]->block_id)
      << "D's window[1] should be C's block 3 after merge";

  // ── Step 2: D fills blocks 4-5 (96 tokens) ───────────────────────────────
  // Blocks 4-5 are still in D's window (start_idx=2, positions 2 and 3).
  // After merge: ids[2]=c_b4, ids[3]=c_b5.
  // Then window slides: swa_left_block=(96-32)/16=4 → blocks 2-3 slide out.
  // Final: start_idx=4, ids=[c_b4, c_b5].
  block_merged_d = false;
  EXPECT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_id_d, token_ids, token_ids.size(), req_block_ids_d, block_merged_d,
                                        swa_req_block_ids_d, swa_block_idx_offset_d)
                  .OK());

  // D's window must now match C's exactly.
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_d]->swa_window_block_idxs.front(), 4u);
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_d]->swa_window_fa_block_ids, swa_window_c)
      << "D's SWA window must equal C's after two-step merge";

  // The last FA block pointer must be shared (merged).
  EXPECT_EQ(cache_manager_->cached_requests_[req_id_c]->cached_blocks.back(),
            cache_manager_->cached_requests_[req_id_d]->cached_blocks.back())
      << "Last FA block must be merged after two-step UpdateRequestTokens";

  cache_manager_->DestroyFinishedRequest(req_id_c);
  cache_manager_->DestroyFinishedRequest(req_id_d);
}

// Test: SWA disabled (swa_block_allocator_group = nullptr) — PrefixCacheManager
// behaves exactly as before: swa_req_block_ids is empty, no SWA state changes.
TEST_F(PrefixCacheManagerSWATest, SWADisabledWhenNoAllocatorGroup) {
  // Create a PrefixCacheManager without SWA.
  CacheManagerConfig no_swa_config = cache_manager_config_;
  no_swa_config.sliding_window_size = 0;

  BlockAllocatorGroupConfig fa_group_config;
  fa_group_config.devices = {0, 1};
  fa_group_config.device_block_num = fa_device_block_num;
  fa_group_config.host_block_num = fa_host_block_num;
  fa_group_config.block_size = block_token_num * 1024 * 1024;

  auto fa_group = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                             block_allocator_creation_fn_);

  PrefixCacheManager* no_swa_mgr = NewPrefixCacheManager(no_swa_config, fa_group, nullptr);
  no_swa_mgr->InitializeCachedBlocks();

  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 64}}, token_ids);

  int64_t req_id = 1;
  size_t sb = 0, ub = 0, st = 0;
  no_swa_mgr->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), sb, ub, st);
  EXPECT_EQ(sb, 0u);
  EXPECT_EQ(ub, 4u);

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  Status status = no_swa_mgr->AllocateRequestBlocks(req_id, ub, req_block_ids, swa_req_block_ids, swa_block_idx_offset,
                                                    mamba_kv_cache_block_id);
  EXPECT_TRUE(status.OK());

  // No SWA blocks should be allocated.
  EXPECT_TRUE(swa_req_block_ids.empty());
  EXPECT_TRUE(swa_block_idx_offset.empty());

  bool block_merged = false;
  status = no_swa_mgr->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                           swa_req_block_ids, swa_block_idx_offset);
  EXPECT_TRUE(status.OK());
  EXPECT_TRUE(swa_req_block_ids.empty());

  no_swa_mgr->DestroyFinishedRequest(req_id);
  delete no_swa_mgr;
}

// Test: GetAvailableBlockCount reflects free + reclaimable SWA blocks.
// After a request finishes, its window blocks become reclaimable and the
// available count should increase accordingly.
TEST_F(PrefixCacheManagerSWATest, GetAvailableBlockCountReflectsReclaimable) {
  size_t initial_available = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();
  EXPECT_EQ(initial_available, swa_device_block_num);

  // 4 full blocks = 64 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 64}}, token_ids);

  int64_t req_id = 1;
  size_t sb = 0, ub = 0, st = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), sb, ub, st);

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  cache_manager_->AllocateRequestBlocks(req_id, ub, req_block_ids, swa_req_block_ids, swa_block_idx_offset,
                                        mamba_kv_cache_block_id);

  // After allocation, 4 SWA blocks are in use (non-reclaimable).
  size_t after_alloc = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();
  EXPECT_EQ(after_alloc, swa_device_block_num - 4u);

  bool block_merged = false;
  cache_manager_->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                      swa_req_block_ids, swa_block_idx_offset);

  // After UpdateRequestTokens with 64 tokens and window=32:
  // blocks 0-1 slid out (reclaimable), blocks 2-3 still in window (non-reclaimable).
  // Available = free_pool (swa_device_block_num - 4) + reclaimable (2) = swa_device_block_num - 2.
  size_t after_update = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();
  EXPECT_EQ(after_update, swa_device_block_num - 2u);

  cache_manager_->DestroyFinishedRequest(req_id);

  // After destroy, blocks 2-3 also become reclaimable.
  // Available = free_pool (swa_device_block_num - 4) + reclaimable (4) = swa_device_block_num.
  size_t after_destroy = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();
  EXPECT_EQ(after_destroy, swa_device_block_num);
}

// Test: Two requests share the same prefix; the second request's Phase 2
// increments hit_count for the shared SWA blocks.
TEST_F(PrefixCacheManagerSWATest, HitCountIncrementedOnPrefixCacheHit) {
  // 4 full blocks = 64 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 64}}, token_ids);

  // Request A fills the prefix tree.
  RunFullRequest(1, token_ids);

  // Collect FA block ids for SWA 窗口 [1,2]（check-1 后 shared=3）。
  int64_t req_id_probe = 99;
  size_t sb = 0, ub = 0, st = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id_probe, token_ids, token_ids.size(), sb, ub, st);
  const size_t total_blocks = token_ids.size() / block_token_num;
  const size_t expected_shared = total_blocks - kBlockAlignedSeqMinusOneShortfall;
  ASSERT_EQ(sb, expected_shared);

  size_t fa_id_1 = cache_manager_->cached_requests_[req_id_probe]->cached_blocks[1]->block_id;
  size_t fa_id_2 = cache_manager_->cached_requests_[req_id_probe]->cached_blocks[2]->block_id;

  // hit_count should be 1 after the first GetRequestPrefixBlockNumber call
  // (Phase 2 of req_id_probe incremented it).
  EXPECT_EQ(cache_manager_->swa_cache_manager_->swa_blocks_.at(fa_id_1)->hit_count, 1u);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->swa_blocks_.at(fa_id_2)->hit_count, 1u);

  cache_manager_->DestroyFinishedRequest(req_id_probe);

  // Request B: same tokens again（仍受 check-1 限制，shared=3）。
  int64_t req_id_b = 2;
  cache_manager_->GetRequestPrefixBlockNumber(req_id_b, token_ids, token_ids.size(), sb, ub, st);
  ASSERT_EQ(sb, expected_shared);

  // hit_count should now be 2.
  EXPECT_EQ(cache_manager_->swa_cache_manager_->swa_blocks_.at(fa_id_1)->hit_count, 2u);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->swa_blocks_.at(fa_id_2)->hit_count, 2u);

  cache_manager_->DestroyFinishedRequest(req_id_b);
}

// ============================================================================
// DropUnbackedSwaBlocks：全局 cache 命中范围内未写入的 SWA block 必须在 forward 之前
// 释放，否则 UpdateRequestTokens → AppendFilledCachedBlock 会把垃圾内容标记为有效。
// ============================================================================

// 本请求自己新分配的 SWA block（未进树、非 shareable）应被彻底释放，配额还给 SWA 池。
TEST_F(PrefixCacheManagerSWATest, DropUnbackedSwaBlocksFreesNewBlocks) {
  // 5 full blocks = 80 tokens，无前缀命中，5 个 FA block 全新分配。
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 80}}, token_ids);

  int64_t req_id = 1;
  size_t sb = 0, ub = 0, st = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), sb, ub, st);

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_id, ub, req_block_ids, swa_req_block_ids, swa_block_idx_offset,
                                          mamba_kv_cache_block_id)
                  .OK());
  ASSERT_EQ(swa_req_block_ids.size(), 5u);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), swa_device_block_num - 5u);

  // 模拟全局命中 L = 5 个 block、窗口 W = 1：只保留最后 1 个 block 的 SWA。
  ASSERT_TRUE(
      cache_manager_->DropUnbackedSwaBlocks(req_id, /*keep_start_block_idx=*/4, swa_req_block_ids, swa_block_idx_offset)
          .OK());

  // 回写给 InferRequest 的列表只剩窗口内那一块，且下标已重建。
  ASSERT_EQ(swa_req_block_ids.size(), 1u);
  ASSERT_EQ(swa_block_idx_offset.size(), 1u);
  EXPECT_EQ(swa_block_idx_offset[0], 4u);

  // 前 4 块被 Free 回池，占用只剩 1 块。
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), swa_device_block_num - 1u);
  for (size_t i = 0; i < 4; ++i) {
    const size_t fa_block_id = cache_manager_->cached_requests_[req_id]->cached_blocks[i]->block_id;
    EXPECT_LT(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(fa_block_id), 0);
  }
  const size_t kept_fa_block_id = cache_manager_->cached_requests_[req_id]->cached_blocks[4]->block_id;
  EXPECT_GE(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(kept_fa_block_id), 0);

  cache_manager_->DestroyFinishedRequest(req_id);
}

// drop 之后紧接着 UpdateRequestTokens 不能 abort：AppendFilledCachedBlock 合并到树上
// 已有节点时，src 已无 SWA 绑定，必须跳过 Transfer 而不是 KLLM_CHECK 失败。
TEST_F(PrefixCacheManagerSWATest, UpdateRequestTokensAfterDropDoesNotAbort) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 80}}, token_ids);

  // 请求 A 先把 5 个 block 填进前缀树。
  RunFullRequest(1, token_ids);

  // 请求 B 同 token：命中的 block 直接复用树上节点，未命中的新分配。
  int64_t req_id_b = 2;
  size_t sb = 0, ub = 0, st = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id_b, token_ids, token_ids.size(), sb, ub, st);

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_id_b, ub, req_block_ids, swa_req_block_ids, swa_block_idx_offset,
                                          mamba_kv_cache_block_id)
                  .OK());

  // 只保留最后 1 个 block 的 SWA，其余（含树上共享的）全部摘掉。
  const size_t total_blocks = token_ids.size() / block_token_num;
  ASSERT_TRUE(cache_manager_
                  ->DropUnbackedSwaBlocks(req_id_b, /*keep_start_block_idx=*/total_blocks - 1, swa_req_block_ids,
                                          swa_block_idx_offset)
                  .OK());

  bool block_merged = false;
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_id_b, token_ids, token_ids.size(), req_block_ids, block_merged,
                                        swa_req_block_ids, swa_block_idx_offset)
                  .OK());

  cache_manager_->DestroyFinishedRequest(req_id_b);
}

// keep_start 为 0 时全部保留，等价于没有全局命中扩展。
TEST_F(PrefixCacheManagerSWATest, DropUnbackedSwaBlocksKeepAllWhenStartIsZero) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 48}}, token_ids);

  int64_t req_id = 1;
  size_t sb = 0, ub = 0, st = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), sb, ub, st);

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_id, ub, req_block_ids, swa_req_block_ids, swa_block_idx_offset,
                                          mamba_kv_cache_block_id)
                  .OK());
  const size_t swa_num_before = swa_req_block_ids.size();
  ASSERT_EQ(swa_num_before, 3u);

  ASSERT_TRUE(
      cache_manager_->DropUnbackedSwaBlocks(req_id, /*keep_start_block_idx=*/0, swa_req_block_ids, swa_block_idx_offset)
          .OK());
  EXPECT_EQ(swa_req_block_ids.size(), swa_num_before);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), swa_device_block_num - swa_num_before);

  cache_manager_->DestroyFinishedRequest(req_id);
}

TEST_F(PrefixCacheManagerSWATest, DropUnbackedSwaBlocksUnknownRequestFails) {
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  EXPECT_FALSE(
      cache_manager_
          ->DropUnbackedSwaBlocks(/*req_id=*/12345, /*keep_start_block_idx=*/0, swa_req_block_ids, swa_block_idx_offset)
          .OK());
}

// ============================================================================
// Remote Cache Loading tests (AllocateRequestBlocksInternal,
// AllocateBlocksForRemoteCache, ConfirmRemoteCacheLoadingResult)
// ============================================================================
//
// Test fixture configuration:
//   block_token_num = 16
//   sliding_window_size = 16  →  sliding_window_blocks = 1
//   FA blocks: fa_device_block_num = 100
//   SWA blocks: swa_device_block_num = 50
//
// The sliding window is intentionally set to exactly 1 block so that
// matched_remote_swa_block_indexs.size() <= 1 is always satisfied (plan §3.4).
class PrefixCacheManagerRemoteCacheTest : public testing::Test {
 protected:
  void SetUp() override {
    block_allocator_creation_fn_ = [](MemoryLocation location, size_t block_num, size_t block_size, int rank,
                                      std::shared_ptr<MemoryAllocatorInterface> memory_allocator,
                                      std::shared_ptr<Context> context) {
      return std::make_shared<FakedBlockAllocator>(location, block_num, block_size, rank, memory_allocator, context);
    };

    context_ = std::make_shared<Context>();
    memory_allocator_ = std::make_shared<FakedMemoryAllocator>();

    // FA block allocator group.
    BlockAllocatorGroupConfig fa_group_config;
    fa_group_config.devices = {0, 1};
    fa_group_config.device_block_num = fa_device_block_num;
    fa_group_config.host_block_num = fa_host_block_num;
    fa_group_config.block_size = block_token_num * 1024 * 1024;

    fa_block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                                           block_allocator_creation_fn_);

    // SWA block allocator group (device-only).
    BlockAllocatorGroupConfig swa_group_config;
    swa_group_config.devices = {0};
    swa_group_config.device_block_num = swa_device_block_num;
    swa_group_config.host_block_num = 0;
    swa_group_config.block_size = block_token_num * 1024 * 1024;

    swa_block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(swa_group_config, memory_allocator_,
                                                                            context_, block_allocator_creation_fn_);

    cache_manager_config_.block_token_num = block_token_num;
    cache_manager_config_.tensor_para_size = 2;
    cache_manager_config_.enable_prefix_caching = true;
    cache_manager_config_.sliding_window_size = sliding_window_size;

    cache_manager_ =
        NewPrefixCacheManager(cache_manager_config_, fa_block_allocator_group_, swa_block_allocator_group_);
    cache_manager_->InitializeCachedBlocks();

    faked_token_generator_ = new FakedTokenGenerator();
  }

  void TearDown() override {
    delete faked_token_generator_;
    delete cache_manager_;
  }

  // Helper: put req_id into kRemoteLoading state with fa_prefix_block_num FA blocks
  // already matched in the prefix tree (by running a "seed" request first).
  // seed_token_num controls how many tokens the seed request fills into the prefix tree;
  // it must be a multiple of block_token_num and <= token_ids.size().
  // Returns the fa_shared_block_num reported by GetRequestPrefixBlockNumberBeforeRemoteCacheLoading.
  size_t PrepareRemoteLoadingRequest(int64_t seed_req_id, int64_t req_id, const std::vector<int>& token_ids,
                                     size_t& fa_unique_block_num, size_t& swa_unique_block_num,
                                     size_t seed_token_num = 0) {
    // Default: seed fills all tokens (backward-compatible).
    if (seed_token_num == 0) {
      seed_token_num = token_ids.size();
    }
    // Run a seed request to populate the prefix tree with only the first seed_token_num tokens.
    {
      std::vector<int> seed_tokens(token_ids.begin(), token_ids.begin() + seed_token_num);
      size_t sb = 0, ub = 0, st = 0;
      cache_manager_->GetRequestPrefixBlockNumber(seed_req_id, seed_tokens, seed_tokens.size(), sb, ub, st);
      std::vector<int> rbi, srbi;
      std::vector<size_t> sbo;
      int mamba_kv_cache_block_id = -1;
      EXPECT_TRUE(cache_manager_->AllocateRequestBlocks(seed_req_id, ub, rbi, srbi, sbo, mamba_kv_cache_block_id).OK());
      bool bm = false;
      EXPECT_TRUE(
          cache_manager_->UpdateRequestTokens(seed_req_id, seed_tokens, seed_tokens.size(), rbi, bm, srbi, sbo).OK());
      cache_manager_->DestroyFinishedRequest(seed_req_id);
    }

    // Now call the "before remote cache loading" variant for the real request.
    size_t fa_sb = 0, fa_ub = 0, fa_st = 0;
    size_t swa_sb = 0, swa_ub = 0, swa_st = 0;
    Status s = cache_manager_->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(
        req_id, token_ids, token_ids.size(), fa_sb, fa_ub, fa_st, swa_sb, swa_ub, swa_st);
    EXPECT_TRUE(s.OK());
    EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->is_remote_loading);

    fa_unique_block_num = fa_ub;
    swa_unique_block_num = swa_ub;
    return fa_sb;
  }

 protected:
  CacheManagerConfig cache_manager_config_;
  PrefixCacheManager* cache_manager_ = nullptr;
  FakedTokenGenerator* faked_token_generator_ = nullptr;

  std::shared_ptr<Context> context_ = nullptr;
  std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = nullptr;
  BlockAllocatorCreationFunc block_allocator_creation_fn_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> fa_block_allocator_group_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group_ = nullptr;

  // block_token_num=16, sliding_window_size=16 → sliding_window_blocks=1
  const size_t block_token_num = 16;
  const size_t sliding_window_size = 16;
  const size_t sliding_window_blocks = 1;

  const size_t fa_device_block_num = 100;
  const size_t fa_host_block_num = 100;
  const size_t swa_device_block_num = 50;
};

// ============================================================================
// §6.1 — FA block consumption correctness
// AllocateBlocksForRemoteCache(fa_block_num=5, swa_block_num=3) must consume
// exactly 5 FA blocks from free_cached_blocks_, not 8.
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, AllocateBlocksForRemoteCache_FAConsumptionCorrect) {
  // 3 full blocks = 48 tokens → seed fills 3 blocks into the prefix tree.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 48}}, token_ids);

  // Extend to 8 blocks = 128 tokens for the remote-loading request.
  faked_token_generator_->GeneratePromptTokens({{2, 80}}, token_ids);  // 48 + 80 = 128 tokens

  int64_t seed_req_id = 1;
  int64_t req_id = 2;
  size_t fa_ub = 0, swa_ub = 0;
  // Seed only the first 48 tokens (3 blocks) into the prefix tree.
  size_t fa_sb = PrepareRemoteLoadingRequest(seed_req_id, req_id, token_ids, fa_ub, swa_ub, /*seed_token_num=*/48);

  // After seeding 3 blocks, fa_sb should be 3; fa_ub = 8 - 3 = 5.
  ASSERT_EQ(fa_sb, 3u);
  ASSERT_EQ(fa_ub, 5u);

  // Record free FA block count before allocation.
  size_t fa_free_before = cache_manager_->GetUsableBlockNumber();

  // Allocate 5 FA blocks and 3 SWA blocks for remote loading.
  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  Status s =
      cache_manager_->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/5,
                                                   /*swa_block_num=*/3, remote_fa_block_ids, remote_swa_block_ids);
  ASSERT_TRUE(s.OK());

  // §6.1.1 — GetUsableBlockNumber() (= free + reusable) decreased by 8:
  //   • 3 already-matched shared blocks move from reusable→active (§4.0.4 registration).
  //   • 5 new FA blocks taken from free_cached_blocks_.
  size_t fa_free_after = cache_manager_->GetUsableBlockNumber();
  EXPECT_EQ(fa_free_before - fa_free_after, 8u);

  // §6.1.2 — cached_blocks grew by exactly 5 entries (no placeholder blocks).
  // Before allocation cached_blocks had fa_sb=3 entries; now it should have 3+5=8.
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->cached_blocks.size(), 8u);

  // remote_fa_block_ids must have exactly 5 entries.
  EXPECT_EQ(remote_fa_block_ids.size(), 5u);

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// §6.2 — SWA binding correctness
// After AllocateBlocksForRemoteCache(fa_block_num=5, swa_block_num=3):
//   • remote_swa_block_ids.size() == 3
//   • remote_cache_swa_fa_block_ids.size() == 3
//   • remote_cache_swa_fa_block_ids[k] == cached_blocks[fa_prefix_block_num + k]->block_id
//   • GetSWAMemoryBlockId(remote_cache_swa_fa_block_ids[k]) == remote_swa_block_ids[k]
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, AllocateBlocksForRemoteCache_SWABindingCorrect) {
  // 3 full blocks = 48 tokens seed.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 48}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{2, 80}}, token_ids);  // total 128 tokens = 8 blocks

  int64_t seed_req_id = 1;
  int64_t req_id = 2;
  size_t fa_ub = 0, swa_ub = 0;
  // Seed only the first 48 tokens (3 blocks) into the prefix tree.
  size_t fa_sb = PrepareRemoteLoadingRequest(seed_req_id, req_id, token_ids, fa_ub, swa_ub, /*seed_token_num=*/48);
  ASSERT_EQ(fa_sb, 3u);

  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  Status s =
      cache_manager_->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/5,
                                                   /*swa_block_num=*/3, remote_fa_block_ids, remote_swa_block_ids);
  ASSERT_TRUE(s.OK());

  // §6.2.1 — remote_swa_block_ids has exactly 3 entries.
  EXPECT_EQ(remote_swa_block_ids.size(), 3u);

  // §6.2.2 — remote_cache_swa_fa_block_ids has exactly 3 entries.
  const auto& swa_fa_ids = cache_manager_->cached_requests_[req_id]->remote_cache_swa_fa_block_ids;
  EXPECT_EQ(swa_fa_ids.size(), 3u);

  // §6.2.2 — each entry equals the block_id of the corresponding newly allocated FA block.
  // fa_prefix_block_num == fa_sb == 3; new FA blocks start at cached_blocks[3].
  // swa_block_idx corresponds to last 3 fa blocks, which are at indices 5,6,7 in cached_blocks.
  size_t fa_prefix_block_num = cache_manager_->cached_requests_[req_id]->fa_prefix_block_num;
  EXPECT_EQ(fa_prefix_block_num, 3u);
  size_t swa_fa_block_idx =
      cache_manager_->cached_requests_[req_id]->cached_blocks.size() - remote_swa_block_ids.size();  // should be 5
  for (size_t k = 0; k < 3; ++k) {
    size_t expected_fa_block_id =
        cache_manager_->cached_requests_[req_id]->cached_blocks[swa_fa_block_idx + k]->block_id;
    EXPECT_EQ(swa_fa_ids[k], expected_fa_block_id);
  }

  // §6.2.3 — GetSWAMemoryBlockId(swa_fa_ids[k]) == remote_swa_block_ids[k].
  for (size_t k = 0; k < 3; ++k) {
    int mem_id = cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(swa_fa_ids[k]);
    EXPECT_EQ(mem_id, remote_swa_block_ids[k]);
  }

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// §6.3 — AllocateRequestBlocks behavior unchanged after refactor
// A normal (non-remote-loading) request must still get the correct
// req_block_ids, swa_req_block_ids, and swa_block_idx_offset.
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, AllocateRequestBlocks_BehaviorUnchanged) {
  // 5 full blocks = 80 tokens, no prefix cache hit.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{3, 80}}, token_ids);

  int64_t req_id = 10;
  size_t sb = 0, ub = 0, st = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), sb, ub, st);
  EXPECT_EQ(sb, 0u);
  EXPECT_EQ(ub, 5u);

  std::vector<int> req_block_ids;
  std::vector<int> swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  Status s = cache_manager_->AllocateRequestBlocks(req_id, ub, req_block_ids, swa_req_block_ids, swa_block_idx_offset,
                                                   mamba_kv_cache_block_id);
  ASSERT_TRUE(s.OK());

  // 5 FA blocks allocated.
  EXPECT_EQ(req_block_ids.size(), 5u);

  // SWA enabled: 5 SWA blocks allocated (one per FA block, window=1 block).
  EXPECT_EQ(swa_req_block_ids.size(), 5u);

  // swa_block_idx_offset starts at 0 (no shared prefix).
  EXPECT_EQ(swa_block_idx_offset[0], 0u);

  // All 5 FA blocks have SWA blocks bound.
  for (size_t i = 0; i < 5; ++i) {
    size_t fa_block_id = cache_manager_->cached_requests_[req_id]->cached_blocks[i]->block_id;
    EXPECT_GE(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(fa_block_id), 0);
  }

  // Fill all blocks.
  bool block_merged = false;
  s = cache_manager_->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                          swa_req_block_ids, swa_block_idx_offset);
  ASSERT_TRUE(s.OK());

  // After UpdateRequestTokens with window=1: only the last block stays in the window.
  // swa_req_block_ids should contain exactly 1 entry (the last block).
  EXPECT_EQ(swa_req_block_ids.size(), 1u);
  EXPECT_EQ(swa_block_idx_offset[0], 4u);  // window starts at block index 4

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// §6.4' pre-check — shareable_kvcache_token_num must not reduce coverage
// ============================================================================

// §6.4'.1 — SWA enabled: shareable_kvcache_token_num < swa_window right boundary → RET_RUNTIME_FAILED.
TEST_F(PrefixCacheManagerRemoteCacheTest, ConfirmRemoteCache_PreCheck_SWAEnabled_TooSmall) {
  // 4 full blocks = 64 tokens seed; request targets 5 blocks = 80 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 64}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{2, 16}}, token_ids);  // total 80 tokens = 5 blocks

  int64_t seed_req_id = 1;
  int64_t req_id = 2;
  size_t fa_ub = 0, swa_ub = 0;
  // Seed only the first 64 tokens (4 blocks) into the prefix tree.
  PrepareRemoteLoadingRequest(seed_req_id, req_id, token_ids, fa_ub, swa_ub, /*seed_token_num=*/64);

  // Allocate remote blocks: fa_block_num=1, swa_block_num=1 (window=1).
  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  ASSERT_TRUE(cache_manager_
                  ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/1,
                                                 /*swa_block_num=*/1, remote_fa_block_ids, remote_swa_block_ids)
                  .OK());

  // swa_window_fa_block_ids covers the last 1 block of the 4 already-matched blocks.
  // swa_window right boundary = (swa_window_block_idxs.front() + 1) * block_token_num = 4 * 16 = 64.
  // Passing shareable_kvcache_token_num = 48 (< 64) must fail.
  std::vector<int> kvcached_token_ids(48, 0);
  Status s = cache_manager_->ConfirmRemoteCacheLoadingResult(req_id, kvcached_token_ids,
                                                             /*shareable_kvcache_token_num=*/48,
                                                             /*matched_remote_swa_block_indexs=*/{});
  EXPECT_EQ(s.GetCode(), RET_RUNTIME_FAILED);

  cache_manager_->DestroyFinishedRequest(req_id);
}

// §6.4'.2 — SWA disabled: shareable_kvcache_token_num < fa_prefix_block_num * block_token_num → RET_RUNTIME_FAILED.
TEST_F(PrefixCacheManagerRemoteCacheTest, ConfirmRemoteCache_PreCheck_NoSWA_TooSmall) {
  // Create a no-SWA cache manager.
  CacheManagerConfig no_swa_config = cache_manager_config_;
  no_swa_config.sliding_window_size = 0;

  BlockAllocatorGroupConfig fa_group_config;
  fa_group_config.devices = {0, 1};
  fa_group_config.device_block_num = fa_device_block_num;
  fa_group_config.host_block_num = fa_host_block_num;
  fa_group_config.block_size = block_token_num * 1024 * 1024;
  auto fa_group = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                             block_allocator_creation_fn_);

  PrefixCacheManager* no_swa_mgr = NewPrefixCacheManager(no_swa_config, fa_group, nullptr);
  no_swa_mgr->InitializeCachedBlocks();

  // Seed 3 blocks = 48 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 48}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{2, 32}}, token_ids);  // total 80 tokens = 5 blocks

  // Seed request: only the first 48 tokens (3 blocks) so that the remote-loading
  // request sees fa_sb=3 (not 5).
  {
    std::vector<int> seed_tokens(token_ids.begin(), token_ids.begin() + 48);
    size_t sb = 0, ub = 0, st = 0;
    no_swa_mgr->GetRequestPrefixBlockNumber(1, seed_tokens, seed_tokens.size(), sb, ub, st);
    std::vector<int> rbi, srbi;
    std::vector<size_t> sbo;
    int mamba_kv_cache_block_id = -1;
    EXPECT_TRUE(no_swa_mgr->AllocateRequestBlocks(1, ub, rbi, srbi, sbo, mamba_kv_cache_block_id).OK());
    bool bm = false;
    EXPECT_TRUE(no_swa_mgr->UpdateRequestTokens(1, seed_tokens, seed_tokens.size(), rbi, bm, srbi, sbo).OK());
    no_swa_mgr->DestroyFinishedRequest(1);
  }

  // Remote-loading request: full 80 tokens; only 3 blocks are in the prefix tree.
  int64_t req_id = 2;
  size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
  ASSERT_TRUE(no_swa_mgr
                  ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                        fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                  .OK());
  ASSERT_EQ(fa_sb, 3u);  // only 3 blocks in tree

  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  ASSERT_TRUE(no_swa_mgr
                  ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/2,
                                                 /*swa_block_num=*/0, remote_fa_block_ids, remote_swa_block_ids)
                  .OK());

  // fa_prefix_block_num == 3; minimum shareable_kvcache_token_num = 3 * 16 = 48.
  // Passing 32 (< 48) must fail.
  std::vector<int> kvcached_token_ids(32, 0);
  Status s = no_swa_mgr->ConfirmRemoteCacheLoadingResult(req_id, kvcached_token_ids,
                                                         /*shareable_kvcache_token_num=*/32,
                                                         /*matched_remote_swa_block_indexs=*/{});
  EXPECT_EQ(s.GetCode(), RET_RUNTIME_FAILED);

  no_swa_mgr->DestroyFinishedRequest(req_id);
  delete no_swa_mgr;
}

// ============================================================================
// §6.4' no-SWA path
// ============================================================================

// §6.4'.3 — cached_blocks.size() == shareable_block_num after truncation.
// §6.4'.4 — UpdateRequestTokens called when shareable_block_num > fa_prefix_block_num.
// §6.4'.5 — UpdateRequestTokens NOT called when shareable_block_num == fa_prefix_block_num.
TEST_F(PrefixCacheManagerRemoteCacheTest, ConfirmRemoteCache_NoSWA_TruncationAndUpdateTokens) {
  // No-SWA cache manager.
  CacheManagerConfig no_swa_config = cache_manager_config_;
  no_swa_config.sliding_window_size = 0;

  BlockAllocatorGroupConfig fa_group_config;
  fa_group_config.devices = {0, 1};
  fa_group_config.device_block_num = fa_device_block_num;
  fa_group_config.host_block_num = fa_host_block_num;
  fa_group_config.block_size = block_token_num * 1024 * 1024;
  auto fa_group = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                             block_allocator_creation_fn_);

  PrefixCacheManager* no_swa_mgr = NewPrefixCacheManager(no_swa_config, fa_group, nullptr);
  no_swa_mgr->InitializeCachedBlocks();

  // Build token_ids: first 48 tokens (3 blocks) seeded into tree; last 32 tokens (2 blocks) are remote.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 48}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{2, 32}}, token_ids);  // total 80 tokens = 5 blocks

  // Seed request: only the first 48 tokens (3 blocks) so that the remote-loading
  // request sees fa_sb=3 (not 5).
  {
    std::vector<int> seed_tokens(token_ids.begin(), token_ids.begin() + 48);
    size_t sb = 0, ub = 0, st = 0;
    no_swa_mgr->GetRequestPrefixBlockNumber(1, seed_tokens, seed_tokens.size(), sb, ub, st);
    std::vector<int> rbi, srbi;
    std::vector<size_t> sbo;
    int mamba_kv_cache_block_id = -1;
    EXPECT_TRUE(no_swa_mgr->AllocateRequestBlocks(1, ub, rbi, srbi, sbo, mamba_kv_cache_block_id).OK());
    bool bm = false;
    EXPECT_TRUE(no_swa_mgr->UpdateRequestTokens(1, seed_tokens, seed_tokens.size(), rbi, bm, srbi, sbo).OK());
    no_swa_mgr->DestroyFinishedRequest(1);
  }

  // -----------------------------------------------------------------------
  // Sub-case A: shareable_block_num > fa_prefix_block_num (new blocks loaded).
  // -----------------------------------------------------------------------
  {
    int64_t req_id = 2;
    size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
    ASSERT_TRUE(no_swa_mgr
                    ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                          fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                    .OK());
    ASSERT_EQ(fa_sb, 3u);

    std::vector<int> req_block_ids;
    std::vector<int> remote_fa_block_ids;
    std::vector<int> remote_swa_block_ids;
    ASSERT_TRUE(no_swa_mgr
                    ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/2,
                                                   /*swa_block_num=*/0, remote_fa_block_ids, remote_swa_block_ids)
                    .OK());
    // cached_blocks now has 5 entries.
    ASSERT_EQ(no_swa_mgr->cached_requests_[req_id]->cached_blocks.size(), 5u);

    // Confirm: shareable_kvcache_token_num = 5 * 16 = 80 → shareable_block_num = 5.
    // 5 > fa_prefix_block_num(3) → UpdateRequestTokens should be called.
    std::vector<int> kvcached_token_ids(token_ids.begin(), token_ids.end());
    Status s = no_swa_mgr->ConfirmRemoteCacheLoadingResult(req_id, kvcached_token_ids,
                                                           /*shareable_kvcache_token_num=*/80,
                                                           /*matched_remote_swa_block_indexs=*/{});
    ASSERT_TRUE(s.OK());

    // §6.4'.3 — cached_blocks.size() == shareable_block_num == 5.
    EXPECT_EQ(no_swa_mgr->cached_requests_[req_id]->cached_blocks.size(), 5u);

    // Request should no longer be in remote loading state; is_remote_loading_block_allocated reset.
    EXPECT_FALSE(no_swa_mgr->cached_requests_[req_id]->is_remote_loading);
    EXPECT_FALSE(no_swa_mgr->cached_requests_[req_id]->is_remote_loading_block_allocated);

    // G4a: req_state must be kRunning (blocks were allocated before Confirm).
    EXPECT_EQ(no_swa_mgr->cached_requests_[req_id]->req_state, RequestState::kRunning);

    no_swa_mgr->DestroyFinishedRequest(req_id);
  }

  // -----------------------------------------------------------------------
  // Sub-case B: shareable_block_num == fa_prefix_block_num (no new blocks).
  // -----------------------------------------------------------------------
  {
    int64_t req_id = 3;
    size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
    ASSERT_TRUE(no_swa_mgr
                    ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                          fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                    .OK());
    // 查询硬上限 check-1：80 tokens 最多匹配 4 个完整 block（即使树中已有 5 个）。
    ASSERT_EQ(fa_sb, 4u);

    std::vector<int> req_block_ids;
    std::vector<int> remote_fa_block_ids;
    std::vector<int> remote_swa_block_ids;
    ASSERT_TRUE(no_swa_mgr
                    ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/0,
                                                   /*swa_block_num=*/0, remote_fa_block_ids, remote_swa_block_ids)
                    .OK());

    // Confirm: shareable = 4 blocks == fa_prefix_block_num → 不调用 UpdateRequestTokens。
    std::vector<int> kvcached_token_ids(token_ids.begin(), token_ids.end());
    Status s = no_swa_mgr->ConfirmRemoteCacheLoadingResult(req_id, kvcached_token_ids,
                                                           /*shareable_kvcache_token_num=*/64,
                                                           /*matched_remote_swa_block_indexs=*/{});
    ASSERT_TRUE(s.OK());

    // §6.4'.5 — cached_blocks.size() == fa_prefix_block_num == 4。
    EXPECT_EQ(no_swa_mgr->cached_requests_[req_id]->cached_blocks.size(), 4u);
    EXPECT_FALSE(no_swa_mgr->cached_requests_[req_id]->is_remote_loading);
    EXPECT_FALSE(no_swa_mgr->cached_requests_[req_id]->is_remote_loading_block_allocated);

    // G4a: fa_block_num=0 → is_remote_loading_block_allocated was set to true by AllocateBlocksForRemoteCache
    // (even with 0 new FA blocks, the function still sets the flag). req_state must be kRunning.
    EXPECT_EQ(no_swa_mgr->cached_requests_[req_id]->req_state, RequestState::kRunning);

    no_swa_mgr->DestroyFinishedRequest(req_id);
  }

  delete no_swa_mgr;
}

// ============================================================================
// §6.4' SWA path — Case 1: no matched remote SWA block
// ============================================================================

// §6.4'.6 — remote_cache_swa_fa_block_ids cleared (FreeSWABlock called for each entry, G7).
// §6.4'.7 — cached_blocks.size() == swa_aligned_block_num == shareable_block_num.
// §6.4'.8 — UpdateRequestTokens not called (cached_blocks.size() <= fa_prefix_block_num).
// G7 fix: SWA blocks freed before clear; SWA allocator count restored.
TEST_F(PrefixCacheManagerRemoteCacheTest, ConfirmRemoteCache_SWA_Case1_NoMatch) {
  // Seed 4 full blocks = 64 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 64}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{2, 16}}, token_ids);  // total 80 tokens = 5 blocks

  int64_t seed_req_id = 1;
  int64_t req_id = 2;
  size_t fa_ub = 0, swa_ub = 0;
  // Seed only the first 64 tokens (4 blocks) into the prefix tree.
  size_t fa_sb = PrepareRemoteLoadingRequest(seed_req_id, req_id, token_ids, fa_ub, swa_ub, /*seed_token_num=*/64);
  // With window=1: swa_sb == fa_sb - 1 (last block of fa_sb has no valid SWA yet after seed).
  // Actually after seed all 4 blocks have valid SWA; swa_sb == 4, fa_sb == 4.
  ASSERT_EQ(fa_sb, 4u);

  // Allocate 1 FA block and 1 SWA block for remote loading.
  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  ASSERT_TRUE(cache_manager_
                  ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/1,
                                                 /*swa_block_num=*/1, remote_fa_block_ids, remote_swa_block_ids)
                  .OK());
  ASSERT_EQ(cache_manager_->cached_requests_[req_id]->cached_blocks.size(), 5u);
  ASSERT_EQ(cache_manager_->cached_requests_[req_id]->remote_cache_swa_fa_block_ids.size(), 1u);

  // swa_window_fa_block_ids covers the last 1 block of the 4 matched blocks (index 3).
  // swa_aligned_block_num = swa_window_block_idxs.back() + 1 = 3 + 1 = 4.
  ASSERT_FALSE(cache_manager_->cached_requests_[req_id]->swa_window_block_idxs.empty());
  size_t swa_aligned_block_num = cache_manager_->cached_requests_[req_id]->swa_window_block_idxs.back() + 1;
  ASSERT_EQ(swa_aligned_block_num, 4u);

  // Confirm with no match: shareable_kvcache_token_num = swa_aligned_block_num * block_token_num = 64.
  std::vector<int> kvcached_token_ids(64, 0);
  Status s = cache_manager_->ConfirmRemoteCacheLoadingResult(req_id, kvcached_token_ids,
                                                             /*shareable_kvcache_token_num=*/64,
                                                             /*matched_remote_swa_block_indexs=*/{});
  ASSERT_TRUE(s.OK());

  // §6.4'.6 — remote_cache_swa_fa_block_ids cleared.
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->remote_cache_swa_fa_block_ids.empty());

  // §6.4'.7 — cached_blocks.size() == swa_aligned_block_num == 4.
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->cached_blocks.size(), 4u);

  // Request no longer in remote loading state; is_remote_loading_block_allocated reset.
  EXPECT_FALSE(cache_manager_->cached_requests_[req_id]->is_remote_loading);
  EXPECT_FALSE(cache_manager_->cached_requests_[req_id]->is_remote_loading_block_allocated);

  // G4b: req_state must be kRunning (blocks were allocated before Confirm).
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->req_state, RequestState::kRunning);

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// §6.4' SWA path — Case 2: matched remote SWA block
// ============================================================================

// §6.4'.9  — old SWA window released via SetReclaimable; swa_window_fa_block_ids cleared.
// §6.4'.10 — unmatched remote SWA blocks freed via FreeSWABlock.
// §6.4'.11 — matched SWA block transferred to cached_blocks[shareable_block_num-1].
// §6.4'.12 — swa_window_fa_block_ids updated to [cached_blocks[shareable_block_num-1]->block_id].
// §6.4'.13 — swa_window_block_idxs.front() updated to shareable_block_num - 1.
// §6.4'.14 — cached_blocks.size() == shareable_block_num.
// §6.4'.15 — remote_cache_swa_fa_block_ids cleared.
// §6.4'.16 — UpdateRequestTokens called when shareable_block_num > fa_prefix_block_num.
TEST_F(PrefixCacheManagerRemoteCacheTest, ConfirmRemoteCache_SWA_Case2_Matched) {
  // Seed 4 full blocks = 64 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 64}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{2, 16}}, token_ids);  // total 80 tokens = 5 blocks

  int64_t seed_req_id = 1;
  int64_t req_id = 2;
  size_t fa_ub = 0, swa_ub = 0;
  // Seed only the first 64 tokens (4 blocks) into the prefix tree.
  size_t fa_sb = PrepareRemoteLoadingRequest(seed_req_id, req_id, token_ids, fa_ub, swa_ub, /*seed_token_num=*/64);
  ASSERT_EQ(fa_sb, 4u);

  // Allocate 1 FA block and 1 SWA block for remote loading.
  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  ASSERT_TRUE(cache_manager_
                  ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/1,
                                                 /*swa_block_num=*/1, remote_fa_block_ids, remote_swa_block_ids)
                  .OK());
  ASSERT_EQ(cache_manager_->cached_requests_[req_id]->cached_blocks.size(), 5u);
  ASSERT_EQ(cache_manager_->cached_requests_[req_id]->remote_cache_swa_fa_block_ids.size(), 1u);

  // Record the old SWA window FA block ids (window size is now 2, see fixture's
  // sliding_window_blocks comment; ConfirmRemoteCacheLoadingResult's Case 2 path still assumes
  // (and hardcodes) a window of exactly 1 after the call -- see new_window checks below).
  std::vector<size_t> old_window_ids = cache_manager_->cached_requests_[req_id]->swa_window_fa_block_ids;
  ASSERT_EQ(old_window_ids.size(), 1u);

  // Record the destination FA block id: cached_blocks[shareable_block_num - 1] = cached_blocks[4].
  // shareable_block_num = 5 * 16 / 16 = 5.
  size_t dst_fa_block_id = cache_manager_->cached_requests_[req_id]->cached_blocks[4]->block_id;

  // Confirm with match at index 0: matched_remote_swa_block_indexs = {0}.
  // shareable_kvcache_token_num = 5 * 16 = 80.
  std::vector<int> kvcached_token_ids(token_ids.begin(), token_ids.end());
  Status s = cache_manager_->ConfirmRemoteCacheLoadingResult(req_id, kvcached_token_ids,
                                                             /*shareable_kvcache_token_num=*/80,
                                                             /*matched_remote_swa_block_indexs=*/{0});
  ASSERT_TRUE(s.OK());

  // §6.4'.9 — old SWA window released; swa_window_fa_block_ids no longer contains old_window_ids[0].
  // (After the call, swa_window_fa_block_ids should contain only dst_fa_block_id.)
  const auto& new_window = cache_manager_->cached_requests_[req_id]->swa_window_fa_block_ids;
  EXPECT_EQ(new_window.size(), 1u);
  if (!new_window.empty()) {
    EXPECT_NE(new_window[0], old_window_ids[0]);
  }

  // §6.4'.11 — matched SWA block is now bound to dst_fa_block_id (Transfer or SetFixed).
  // The SWA block for dst_fa_block_id must be valid.
  EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(dst_fa_block_id));

  // §6.4'.12 — swa_window_fa_block_ids == [dst_fa_block_id].
  EXPECT_EQ(new_window[0], dst_fa_block_id);

  // §6.4'.13 — swa_window_block_idxs.front() == shareable_block_num - 1 == 4.
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->swa_window_block_idxs.front(), 4u);

  // §6.4'.14 — cached_blocks.size() == shareable_block_num == 5.
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->cached_blocks.size(), 5u);

  // §6.4'.15 — remote_cache_swa_fa_block_ids cleared.
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->remote_cache_swa_fa_block_ids.empty());

  // Request no longer in remote loading state; is_remote_loading_block_allocated reset.
  EXPECT_FALSE(cache_manager_->cached_requests_[req_id]->is_remote_loading);
  EXPECT_FALSE(cache_manager_->cached_requests_[req_id]->is_remote_loading_block_allocated);

  // G4b: req_state must be kRunning (blocks were allocated before Confirm).
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->req_state, RequestState::kRunning);

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// §6.5 — No memory leak on AllocateBlocksForRemoteCache OOM
// When the SWA allocator runs out of blocks mid-allocation, already-allocated
// FA blocks must be rolled back (returned to free_cached_blocks_).
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, AllocateBlocksForRemoteCache_OOMRollback) {
  // Create a cache manager with only 2 SWA blocks available.
  CacheManagerConfig tight_swa_config = cache_manager_config_;

  BlockAllocatorGroupConfig fa_group_config;
  fa_group_config.devices = {0, 1};
  fa_group_config.device_block_num = fa_device_block_num;
  fa_group_config.host_block_num = fa_host_block_num;
  fa_group_config.block_size = block_token_num * 1024 * 1024;
  auto fa_group = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                             block_allocator_creation_fn_);

  // Only 2 SWA blocks total.
  BlockAllocatorGroupConfig tight_swa_group_config;
  tight_swa_group_config.devices = {0};
  tight_swa_group_config.device_block_num = 2;
  tight_swa_group_config.host_block_num = 0;
  tight_swa_group_config.block_size = block_token_num * 1024 * 1024;
  auto tight_swa_group = std::make_shared<FakedBlockAllocatorGroup>(tight_swa_group_config, memory_allocator_, context_,
                                                                    block_allocator_creation_fn_);

  PrefixCacheManager* tight_mgr = NewPrefixCacheManager(tight_swa_config, fa_group, tight_swa_group);
  tight_mgr->InitializeCachedBlocks();

  // No prefix cache; request directly enters remote loading with 0 matched blocks.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{5, 80}}, token_ids);  // 5 blocks

  int64_t req_id = 1;
  size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
  ASSERT_TRUE(tight_mgr
                  ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                        fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                  .OK());

  size_t fa_free_before = tight_mgr->GetUsableBlockNumber();

  // Request 5 FA blocks and 5 SWA blocks, but only 2 SWA blocks are available → OOM.
  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  Status s = tight_mgr->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/5,
                                                     /*swa_block_num=*/5, remote_fa_block_ids, remote_swa_block_ids);
  // Allocation must fail.
  EXPECT_FALSE(s.OK());

  // §6.5 — FA blocks must be rolled back: usable count unchanged.
  size_t fa_free_after = tight_mgr->GetUsableBlockNumber();
  EXPECT_EQ(fa_free_before, fa_free_after);

  // cached_blocks must not have grown (rollback restored the original size).
  size_t expected_cached_blocks = fa_sb;  // only the matched prefix blocks
  EXPECT_EQ(tight_mgr->cached_requests_[req_id]->cached_blocks.size(), expected_cached_blocks);

  tight_mgr->DestroyFinishedRequest(req_id);
  delete tight_mgr;
}

// ============================================================================
// §6.2 (extended) — AllocateBlocksForRemoteCache with swa_block_num=0
// When swa_block_num=0, no SWA blocks are allocated and
// remote_cache_swa_fa_block_ids remains empty.
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, AllocateBlocksForRemoteCache_NoSWABlocks) {
  // 3 full blocks = 48 tokens seed.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 48}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{2, 32}}, token_ids);  // total 80 tokens = 5 blocks

  int64_t seed_req_id = 1;
  int64_t req_id = 2;
  size_t fa_ub = 0, swa_ub = 0;
  // Seed only the first 48 tokens (3 blocks) into the prefix tree.
  PrepareRemoteLoadingRequest(seed_req_id, req_id, token_ids, fa_ub, swa_ub, /*seed_token_num=*/48);

  size_t fa_free_before = cache_manager_->GetUsableBlockNumber();
  size_t swa_free_before = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();

  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  Status s =
      cache_manager_->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/2,
                                                   /*swa_block_num=*/0, remote_fa_block_ids, remote_swa_block_ids);
  ASSERT_TRUE(s.OK());

  // GetUsableBlockNumber() (= free + reusable) decreased by 5:
  //   • 3 already-matched shared blocks move from reusable→active (§4.0.4 registration).
  //   • 2 new FA blocks taken from free_cached_blocks_.
  EXPECT_EQ(fa_free_before - cache_manager_->GetUsableBlockNumber(), 5u);

  // No SWA blocks consumed.
  size_t swa_free_after = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();
  EXPECT_EQ(swa_free_before, swa_free_after);

  // remote_swa_block_ids is empty.
  EXPECT_TRUE(remote_swa_block_ids.empty());

  // remote_cache_swa_fa_block_ids is empty.
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->remote_cache_swa_fa_block_ids.empty());

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// §6.1 / §6.2 (extended) — Binding rule: only the FIRST swa_block_num FA blocks
// get SWA blocks; the remaining (fa_block_num - swa_block_num) FA blocks do not.
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, AllocateBlocksForRemoteCache_BindingRuleFirstN) {
  // No prefix cache; request directly enters remote loading.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{6, 80}}, token_ids);  // 5 blocks

  int64_t req_id = 1;
  size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                        fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                  .OK());
  ASSERT_EQ(fa_sb, 0u);

  // Allocate fa_block_num=5, swa_block_num=3.
  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  Status s =
      cache_manager_->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/5,
                                                   /*swa_block_num=*/3, remote_fa_block_ids, remote_swa_block_ids);
  ASSERT_TRUE(s.OK());

  // remote_fa_block_ids has 5 entries; remote_swa_block_ids has 3 entries.
  ASSERT_EQ(remote_fa_block_ids.size(), 5u);
  ASSERT_EQ(remote_swa_block_ids.size(), 3u);

  // The first 3 FA blocks (indices 0-2) have SWA blocks bound.
  const auto& swa_fa_ids = cache_manager_->cached_requests_[req_id]->remote_cache_swa_fa_block_ids;
  ASSERT_EQ(swa_fa_ids.size(), 3u);

  // swa_fa_ids must correspond to the FA blocks for which SWA blocks were allocated (the last 3 FA blocks).
  size_t swa_fa_block_idx =
      cache_manager_->cached_requests_[req_id]->cached_blocks.size() - remote_swa_block_ids.size();
  for (size_t k = 0; k < 3; ++k) {
    // swa_fa_ids[k] must equal cached_blocks[swa_fa_block_idx + k]->block_id.
    size_t expected_fa_id = cache_manager_->cached_requests_[req_id]->cached_blocks[swa_fa_block_idx + k]->block_id;
    EXPECT_EQ(swa_fa_ids[k], expected_fa_id);

    // SWA block is bound.
    EXPECT_GE(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(swa_fa_ids[k]), 0);
  }

  // The first 2 FA blocks (indices 0-1) must NOT have SWA blocks bound.
  for (size_t k = 3; k < 5; ++k) {
    size_t fa_prefix = cache_manager_->cached_requests_[req_id]->fa_prefix_block_num;
    size_t fa_id = cache_manager_->cached_requests_[req_id]->cached_blocks[fa_prefix + k - 3]->block_id;
    EXPECT_EQ(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(fa_id), -1);
  }

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// New tests for G1/G2/G3/G4/G5/G6/G7/G8 fixes
// ============================================================================

// ============================================================================
// T1 (G2): AllocateBlocksForRemoteCache sets is_remote_loading_block_allocated=true.
// T2 (G3): AllocateRequestBlocksInternal does NOT set req_state=kRunning when
//          is_remote_loading=true.
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, AllocateBlocksForRemoteCache_SetsBlockAllocatedFlag) {
  // No prefix cache; request directly enters remote loading.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{7, 80}}, token_ids);  // 5 blocks

  int64_t req_id = 1;
  size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                        fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                  .OK());

  // After GetRequestPrefixBlockNumberBeforeRemoteCacheLoading:
  // is_remote_loading=true, is_remote_loading_block_allocated=false (kRemoteLoading).
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->is_remote_loading);
  EXPECT_FALSE(cache_manager_->cached_requests_[req_id]->is_remote_loading_block_allocated);
  // G3: req_state must still be kWaiting (not kRunning) because is_remote_loading=true.
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->req_state, RequestState::kWaiting);

  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  ASSERT_TRUE(cache_manager_
                  ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/3,
                                                 /*swa_block_num=*/1, remote_fa_block_ids, remote_swa_block_ids)
                  .OK());

  // After AllocateBlocksForRemoteCache:
  // is_remote_loading=true, is_remote_loading_block_allocated=true (kRemoteLoadingBlockAllocated).
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->is_remote_loading);
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->is_remote_loading_block_allocated);
  // req_state must still be kWaiting (G3 guard prevents kRunning transition).
  EXPECT_EQ(cache_manager_->cached_requests_[req_id]->req_state, RequestState::kWaiting);

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// T3 (G4a): ConfirmRemoteCacheLoadingResult (no-SWA) without prior
//           AllocateBlocksForRemoteCache → req_state stays kWaiting.
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, ConfirmRemoteCache_NoSWA_NoBlockAllocated_StaysWaiting) {
  // Create a no-SWA cache manager.
  CacheManagerConfig no_swa_config = cache_manager_config_;
  no_swa_config.sliding_window_size = 0;

  BlockAllocatorGroupConfig fa_group_config;
  fa_group_config.devices = {0, 1};
  fa_group_config.device_block_num = fa_device_block_num;
  fa_group_config.host_block_num = fa_host_block_num;
  fa_group_config.block_size = block_token_num * 1024 * 1024;
  auto fa_group = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                             block_allocator_creation_fn_);
  PrefixCacheManager* no_swa_mgr = NewPrefixCacheManager(no_swa_config, fa_group, nullptr);
  no_swa_mgr->InitializeCachedBlocks();

  // Build token_ids: first 48 tokens (3 blocks) seeded into tree; last 32 tokens (2 blocks) are remote.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{8, 48}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{9, 32}}, token_ids);  // total 80 tokens = 5 blocks

  // Seed request: only the first 48 tokens (3 blocks) so that the remote-loading
  // request sees fa_sb=3 (not 5).
  {
    std::vector<int> seed_tokens(token_ids.begin(), token_ids.begin() + 48);
    size_t sb = 0, ub = 0, st = 0;
    no_swa_mgr->GetRequestPrefixBlockNumber(1, seed_tokens, seed_tokens.size(), sb, ub, st);
    std::vector<int> rbi, srbi;
    std::vector<size_t> sbo;
    int mamba_kv_cache_block_id = -1;
    EXPECT_TRUE(no_swa_mgr->AllocateRequestBlocks(1, ub, rbi, srbi, sbo, mamba_kv_cache_block_id).OK());
    bool bm = false;
    EXPECT_TRUE(no_swa_mgr->UpdateRequestTokens(1, seed_tokens, seed_tokens.size(), rbi, bm, srbi, sbo).OK());
    no_swa_mgr->DestroyFinishedRequest(1);
  }

  int64_t req_id = 2;
  size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
  ASSERT_TRUE(no_swa_mgr
                  ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                        fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                  .OK());
  ASSERT_EQ(fa_sb, 3u);  // only 3 blocks in tree

  // Confirm WITHOUT calling AllocateBlocksForRemoteCache first.
  // is_remote_loading_block_allocated remains false → req_state must stay kWaiting.
  std::vector<int> kvcached_token_ids(48, 0);
  Status s = no_swa_mgr->ConfirmRemoteCacheLoadingResult(req_id, kvcached_token_ids,
                                                         /*shareable_kvcache_token_num=*/48,
                                                         /*matched_remote_swa_block_indexs=*/{});
  ASSERT_TRUE(s.OK());

  EXPECT_FALSE(no_swa_mgr->cached_requests_[req_id]->is_remote_loading);
  EXPECT_FALSE(no_swa_mgr->cached_requests_[req_id]->is_remote_loading_block_allocated);
  // G4a: no blocks allocated → kWaiting.
  EXPECT_EQ(no_swa_mgr->cached_requests_[req_id]->req_state, RequestState::kWaiting);

  no_swa_mgr->DestroyFinishedRequest(req_id);
  delete no_swa_mgr;
}

// ============================================================================
// T4 (G7): ConfirmRemoteCacheLoadingResult SWA Case 1 (no match) frees the
//          remote SWA block via FreeSWABlock; SWA allocator count is restored.
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, ConfirmRemoteCache_SWA_Case1_FreeSWABlockCalled) {
  // Seed 4 full blocks = 64 tokens.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{10, 64}}, token_ids);
  faked_token_generator_->GeneratePromptTokens({{11, 16}}, token_ids);  // total 80 tokens = 5 blocks

  int64_t seed_req_id = 1;
  int64_t req_id = 2;
  size_t fa_ub = 0, swa_ub = 0;
  PrepareRemoteLoadingRequest(seed_req_id, req_id, token_ids, fa_ub, swa_ub, /*seed_token_num=*/64);

  // Record SWA free count before allocating the remote SWA block.
  size_t swa_free_before = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();

  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  ASSERT_TRUE(cache_manager_
                  ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/1,
                                                 /*swa_block_num=*/1, remote_fa_block_ids, remote_swa_block_ids)
                  .OK());

  // One SWA block consumed.
  size_t swa_free_after_alloc = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();
  EXPECT_EQ(swa_free_before - swa_free_after_alloc, 1u);

  // Confirm with no match (Case 1): the remote SWA block must be freed.
  ASSERT_FALSE(cache_manager_->cached_requests_[req_id]->swa_window_block_idxs.empty());
  size_t swa_aligned_block_num = cache_manager_->cached_requests_[req_id]->swa_window_block_idxs.back() + 1;
  std::vector<int> kvcached_token_ids(swa_aligned_block_num * block_token_num, 0);
  Status s = cache_manager_->ConfirmRemoteCacheLoadingResult(
      req_id, kvcached_token_ids,
      /*shareable_kvcache_token_num=*/swa_aligned_block_num * block_token_num,
      /*matched_remote_swa_block_indexs=*/{});
  ASSERT_TRUE(s.OK());

  // G7: SWA block freed → count restored to swa_free_before (the window SWA blocks
  // are still held by the request, so only the remote SWA block is freed here).
  // The swa_window_fa_block_ids blocks are released by DestroyFinishedRequest.
  size_t swa_free_after_confirm = swa_block_allocator_group_->GetDeviceBlockAllocator(0)->GetFreeBlockNumber();
  // The remote SWA block (1 block) must have been freed back.
  EXPECT_EQ(swa_free_after_confirm, swa_free_after_alloc + 1u);

  // remote_cache_swa_fa_block_ids cleared.
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->remote_cache_swa_fa_block_ids.empty());

  cache_manager_->DestroyFinishedRequest(req_id);
}

// ============================================================================
// T5 (G5): DestroyFinishedRequest in kRemoteLoadingBlockAllocated sub-state
//          correctly calls TruncateRequestBlocks (FA blocks returned to free pool).
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, DestroyFinishedRequest_kRemoteLoadingBlockAllocated_FreesBlocks) {
  // No prefix cache; request directly enters remote loading.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{12, 80}}, token_ids);  // 5 blocks

  int64_t req_id = 1;
  size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                        fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                  .OK());

  size_t fa_free_before = cache_manager_->GetUsableBlockNumber();

  std::vector<int> req_block_ids;
  std::vector<int> remote_fa_block_ids;
  std::vector<int> remote_swa_block_ids;
  ASSERT_TRUE(cache_manager_
                  ->AllocateBlocksForRemoteCache(req_id, req_block_ids, /*fa_block_num=*/5,
                                                 /*swa_block_num=*/1, remote_fa_block_ids, remote_swa_block_ids)
                  .OK());

  // Verify kRemoteLoadingBlockAllocated sub-state.
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->is_remote_loading);
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->is_remote_loading_block_allocated);

  size_t fa_free_after_alloc = cache_manager_->GetUsableBlockNumber();
  EXPECT_LT(fa_free_after_alloc, fa_free_before);  // blocks consumed

  // Destroy while in kRemoteLoadingBlockAllocated state.
  cache_manager_->DestroyFinishedRequest(req_id);

  // G5: FA blocks must be returned to the free pool (TruncateRequestBlocks called).
  size_t fa_free_after_destroy = cache_manager_->GetUsableBlockNumber();
  EXPECT_EQ(fa_free_after_destroy, fa_free_before);
}

// ============================================================================
// T6 (G5): DestroyFinishedRequest in kRemoteLoading sub-state (no blocks
//          allocated) does NOT call TruncateRequestBlocks; FA pool unchanged.
// ============================================================================
TEST_F(PrefixCacheManagerRemoteCacheTest, DestroyFinishedRequest_kRemoteLoading_NoBlocksFreed) {
  // No prefix cache; request directly enters remote loading.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{13, 80}}, token_ids);  // 5 blocks

  int64_t req_id = 1;
  size_t fa_sb = 0, fa_ub = 0, fa_st = 0, swa_sb = 0, swa_ub = 0, swa_st = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(req_id, token_ids, token_ids.size(), fa_sb,
                                                                        fa_ub, fa_st, swa_sb, swa_ub, swa_st)
                  .OK());

  // Verify kRemoteLoading sub-state (no AllocateBlocksForRemoteCache called).
  EXPECT_TRUE(cache_manager_->cached_requests_[req_id]->is_remote_loading);
  EXPECT_FALSE(cache_manager_->cached_requests_[req_id]->is_remote_loading_block_allocated);

  size_t fa_free_before_destroy = cache_manager_->GetUsableBlockNumber();

  // Destroy while in kRemoteLoading state (no blocks allocated).
  cache_manager_->DestroyFinishedRequest(req_id);

  // G5: No TruncateRequestBlocks called; FA pool unchanged.
  size_t fa_free_after_destroy = cache_manager_->GetUsableBlockNumber();
  EXPECT_EQ(fa_free_after_destroy, fa_free_before_destroy);
}

// ============================================================================
// SWA encoder replay
// ============================================================================

class PrefixCacheManagerEncoderReplayTest : public testing::Test {
 protected:
  void SetUp() override {
    block_allocator_creation_fn_ = [](MemoryLocation location, size_t block_num, size_t block_size, int rank,
                                      std::shared_ptr<MemoryAllocatorInterface> memory_allocator,
                                      std::shared_ptr<Context> context) {
      return std::make_shared<FakedBlockAllocator>(location, block_num, block_size, rank, memory_allocator, context);
    };
    context_ = std::make_shared<Context>();
    memory_allocator_ = std::make_shared<FakedMemoryAllocator>();

    BlockAllocatorGroupConfig fa_group_config;
    fa_group_config.devices = {0, 1};
    fa_group_config.device_block_num = 100;
    fa_group_config.host_block_num = 100;
    fa_group_config.block_size = block_token_num * 1024 * 1024;
    fa_block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                                           block_allocator_creation_fn_);

    BlockAllocatorGroupConfig swa_group_config;
    swa_group_config.devices = {0};
    swa_group_config.device_block_num = 50;
    swa_group_config.host_block_num = 0;
    swa_group_config.block_size = block_token_num * 1024 * 1024;
    swa_block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(swa_group_config, memory_allocator_,
                                                                            context_, block_allocator_creation_fn_);

    cache_manager_config_.block_token_num = block_token_num;
    cache_manager_config_.tensor_para_size = 2;
    cache_manager_config_.enable_prefix_caching = true;
    cache_manager_config_.sliding_window_size = sliding_window_size;
    cache_manager_config_.enable_swa_encoder_replay = true;
    cache_manager_ =
        NewPrefixCacheManager(cache_manager_config_, fa_block_allocator_group_, swa_block_allocator_group_);
    cache_manager_->InitializeCachedBlocks();
    faked_token_generator_ = new FakedTokenGenerator();
  }

  void TearDown() override {
    delete faked_token_generator_;
    delete cache_manager_;
  }

  const size_t block_token_num = 256;
  const size_t sliding_window_size = 128;
  CacheManagerConfig cache_manager_config_;
  PrefixCacheManager* cache_manager_ = nullptr;
  FakedTokenGenerator* faked_token_generator_ = nullptr;
  std::shared_ptr<Context> context_ = nullptr;
  std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = nullptr;
  BlockAllocatorCreationFunc block_allocator_creation_fn_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> fa_block_allocator_group_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group_ = nullptr;
};

TEST_F(PrefixCacheManagerEncoderReplayTest, PreallocatedFaExtendsSwaAcrossPrefillChunks) {
  for (const size_t hit_tokens : {0u, 1024u}) {
    const int64_t req_id = hit_tokens + 1;
    const std::vector<int> tokens(2000, 1);
    size_t shared_blocks = 0, unique_blocks = 0, shared_tokens = 0;
    ASSERT_TRUE(
        cache_manager_
            ->GetRequestPrefixBlockNumber(req_id, tokens, tokens.size(), shared_blocks, unique_blocks, shared_tokens)
            .OK());
    std::vector<int> fa_ids, swa_ids;
    std::vector<size_t> offsets;
    int mamba_id = -1;
    const size_t fa_blocks = cache_manager_->GetRequestStepBlockNumber(req_id, tokens.size());
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocksWithoutSwa(req_id, fa_blocks, fa_ids, mamba_id).OK());
    ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, hit_tokens, swa_ids, offsets).OK());
    const size_t replay_start = hit_tokens == 0 ? 0 : 768;
    for (size_t start = replay_start; start < tokens.size(); start += 512) {
      const size_t end = std::min(start + 512, tokens.size());
      EXPECT_EQ(cache_manager_->GetRequestStepBlockNumber(req_id, end), 0u);
      ASSERT_TRUE(cache_manager_->ExtendSwaForEncoderReplay(req_id, start, end, 0, swa_ids, offsets).OK());
      ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_id, 0, fa_ids, swa_ids, offsets, mamba_id).OK());
      ASSERT_FALSE(offsets.empty());
      ASSERT_EQ(swa_ids.size(), offsets.size());
      EXPECT_LE(offsets.front(), start / block_token_num);
      EXPECT_GE(offsets.back(), (end - 1) / block_token_num);
      for (size_t i = 0; i < offsets.size(); ++i) {
        EXPECT_EQ(offsets[i], offsets.front() + i);
        EXPECT_GE(swa_ids[i], 0);
      }
    }
    cache_manager_->DestroyFinishedRequest(req_id);
  }
}

TEST_F(PrefixCacheManagerEncoderReplayTest, FailedSwaExtensionLeavesWindowUnchanged) {
  const int64_t req_id = 1;
  const std::vector<int> tokens(64 * block_token_num, 1);
  size_t shared_blocks = 0, unique_blocks = 0, shared_tokens = 0;
  ASSERT_TRUE(
      cache_manager_
          ->GetRequestPrefixBlockNumber(req_id, tokens, tokens.size(), shared_blocks, unique_blocks, shared_tokens)
          .OK());
  std::vector<int> fa_ids, swa_ids;
  std::vector<size_t> offsets;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocksWithoutSwa(req_id, unique_blocks, fa_ids, mamba_id).OK());
  ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, block_token_num, swa_ids, offsets).OK());
  const auto original_swa_ids = swa_ids;
  const auto original_offsets = offsets;
  const size_t available = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();
  const Status status = cache_manager_->ExtendSwaForEncoderReplay(req_id, 0, tokens.size(), 0, swa_ids, offsets);
  EXPECT_EQ(status.GetCode(), RET_OUT_OF_DEVICE_MEMORY);
  EXPECT_EQ(swa_ids, original_swa_ids);
  EXPECT_EQ(offsets, original_offsets);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), available);
  ASSERT_TRUE(cache_manager_->ExtendSwaForEncoderReplay(req_id, 0, block_token_num, 0, swa_ids, offsets).OK());
  EXPECT_EQ(offsets, (std::vector<size_t>{0, 1}));
  cache_manager_->DestroyFinishedRequest(req_id);
}

TEST_F(PrefixCacheManagerSWATest, EncoderReplayOffKeepsSwaAlignedSkip) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{7, 80}}, token_ids);
  int64_t req_a = 1;
  RunFullRequest(req_a, token_ids);

  int64_t req_b = 2;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  EXPECT_EQ(shared_token_num, shared_block_num * block_token_num);
}

// T01：关开关时 FA 树上有命中，但复用终点 SWA 全无效 → 截断到 last_swa=0，与现网一致。
TEST_F(PrefixCacheManagerSWATest, EncoderReplayOffInvalidSwaEndpointDropsSkipToZero) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{7, 80}}, token_ids);
  RunFullRequest(1, token_ids);

  int64_t probe = 99;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(probe, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  ASSERT_GT(shared_block_num, 0u);
  const auto cached_blocks = cache_manager_->cached_requests_[probe]->cached_blocks;
  for (const PrefixCachedBlock* block : cached_blocks) {
    cache_manager_->swa_cache_manager_->SetReclaimable(probe, block->block_id);
    cache_manager_->swa_cache_manager_->FreeSWABlock(block->block_id);
  }
  cache_manager_->DestroyFinishedRequest(probe);

  int64_t req_b = 2;
  shared_block_num = 0;
  unique_block_num = 0;
  shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  EXPECT_EQ(shared_block_num, 0u);
  EXPECT_EQ(shared_token_num, 0u);
  cache_manager_->DestroyFinishedRequest(req_b);
}

TEST_F(PrefixCacheManagerEncoderReplayTest, SkipIsOneBlockLessThanFaHit) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{11, 600}}, token_ids);
  int64_t req_a = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_a, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> req_block_ids, swa_ids;
  std::vector<size_t> swa_off;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_a, ub, req_block_ids, swa_ids, swa_off, mamba_id).OK());
  std::vector<uint8_t> persist(cache_manager_->cached_requests_[req_a]->cached_blocks.size(), 0);
  cache_manager_->SetSwaBlockPersist(req_a, persist);
  bool merged = false;
  ASSERT_TRUE(
      cache_manager_->UpdateRequestTokens(req_a, token_ids, token_ids.size(), req_block_ids, merged, swa_ids, swa_off)
          .OK());
  cache_manager_->DestroyFinishedRequest(req_a);

  int64_t req_b = 2;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  ASSERT_GE(shared_block_num, 1u);
  EXPECT_EQ(shared_token_num, (shared_block_num - 1) * block_token_num);
  EXPECT_EQ(cache_manager_->cached_requests_[req_b]->cached_blocks.size(), shared_block_num);
  EXPECT_NE(shared_token_num, shared_block_num * block_token_num);
}

TEST_F(PrefixCacheManagerEncoderReplayTest, SuccessorHitsFaWithoutPersistedSwa) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{13, 600}}, token_ids);
  int64_t req_a = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_a, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> req_block_ids, swa_ids;
  std::vector<size_t> swa_off;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_a, ub, req_block_ids, swa_ids, swa_off, mamba_id).OK());
  std::vector<uint8_t> persist(cache_manager_->cached_requests_[req_a]->cached_blocks.size(), 0);
  cache_manager_->SetSwaBlockPersist(req_a, persist);
  bool merged = false;
  ASSERT_TRUE(
      cache_manager_->UpdateRequestTokens(req_a, token_ids, token_ids.size(), req_block_ids, merged, swa_ids, swa_off)
          .OK());
  std::vector<size_t> fa_ids;
  for (auto* block : cache_manager_->cached_requests_[req_a]->cached_blocks) {
    fa_ids.push_back(block->block_id);
    EXPECT_FALSE(cache_manager_->swa_cache_manager_->IsSWABlockValid(block->block_id));
  }
  cache_manager_->DestroyFinishedRequest(req_a);

  int64_t req_b = 2;
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  EXPECT_GE(shared_block_num, 1u);
  EXPECT_GT(shared_token_num, 0u);
}

// encoder replay 未打 persist 掩码时不得 SetSWABlockContentFixed。
TEST_F(PrefixCacheManagerEncoderReplayTest, EmptyPersistMaskDoesNotFixSwa) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{11, 600}}, token_ids);
  int64_t req_a = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_a, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> req_block_ids, swa_ids;
  std::vector<size_t> swa_off;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_a, ub, req_block_ids, swa_ids, swa_off, mamba_id).OK());
  bool merged = false;
  ASSERT_TRUE(
      cache_manager_->UpdateRequestTokens(req_a, token_ids, token_ids.size(), req_block_ids, merged, swa_ids, swa_off)
          .OK());
  for (auto* block : cache_manager_->cached_requests_[req_a]->cached_blocks) {
    EXPECT_FALSE(cache_manager_->swa_cache_manager_->IsSWABlockValid(block->block_id));
  }
  cache_manager_->DestroyFinishedRequest(req_a);
}
// ── GDN（linear attn）：SWA 块 = state 快照槽 -------------------------------
// use_linear_attn_ 在构造时读 Environment 的模型配置 ⇒ 先注入 linear-attn 配置再建 manager。
class PrefixCacheManagerGdnTest : public PrefixCacheManagerSWATest {
 protected:
  void SetUp() override {
    const auto& env = Singleton<Environment>::GetInstance();
    prev_model_cfg_ = env->GetBaseModelConfig();
    // manager 只消费 use_linear_attn 一个字段（几何/层数走调用方），无需模型专属 config。
    gdn_cfg_ = std::make_shared<BaseModelConfig>();
    gdn_cfg_->use_linear_attn = true;
    env->SetBaseModelConfig(gdn_cfg_);
    PrefixCacheManagerSWATest::SetUp();
  }
  void TearDown() override {
    PrefixCacheManagerSWATest::TearDown();
    Singleton<Environment>::GetInstance()->SetBaseModelConfig(prev_model_cfg_);
  }
  std::shared_ptr<BaseModelConfig> prev_model_cfg_;
  std::shared_ptr<BaseModelConfig> gdn_cfg_;
};

// 盖章判据：提交长度"跨过"块边界（4*block_token_num + 1）时，最末新满块也要盖 content-fixed 章。
TEST_F(PrefixCacheManagerGdnTest, CrossingBoundaryStampsLastFilledBlock) {
  const int64_t req_id = 77;
  std::vector<int> token_ids(static_cast<size_t>(block_token_num) * 6, 7);
  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared_block_num, unique_block_num,
                                              shared_token_num);
  std::vector<int> req_block_ids, swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_id, unique_block_num, req_block_ids, swa_req_block_ids,
                                          swa_block_idx_offset, mamba_kv_cache_block_id)
                  .OK());

  bool block_merged = false;
  const size_t shareable = static_cast<size_t>(block_token_num) * 4 + 1;  // 跨过第 4 块末端
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_id, token_ids, shareable, req_block_ids, block_merged, swa_req_block_ids,
                                        swa_block_idx_offset)
                  .OK());

  auto* swa = cache_manager_->swa_cache_manager_.get();
  ASSERT_NE(swa, nullptr);
  auto* cached_req = cache_manager_->cached_requests_[req_id].get();
  ASSERT_NE(cached_req, nullptr);
  const size_t last_filled = shareable / static_cast<size_t>(block_token_num) - 1;
  // 先确认 GDN 分支真的生效：否则（use_linear_attn_=false）盖章退化为无条件语义，本用例假绿。
  EXPECT_TRUE(cache_manager_->use_linear_attn_);
  EXPECT_TRUE(swa->IsSWABlockValid(cached_req->cached_blocks[last_filled]->block_id));
  // 反向锁定：非末块没有快照，不得盖章（无条件语义下这条会红）。
  EXPECT_FALSE(swa->IsSWABlockValid(cached_req->cached_blocks[last_filled - 1]->block_id));
}

// linear-attn 的 SWA 窗口 = 1 块：命中终点只要求"末块"有效。单步一次提交跨过两个块时，只有末块被
// 盖 content-fixed 章（见上一个用例），中间块虽然也进了树、也有 SWA 绑定，但它不是合法命中终点 ——
// 所以"只命中中间块"的查询必须 0 命中，不会有人去读一份从没写过的 state 快照。
class PrefixCacheManagerGdnWindow1Test : public PrefixCacheManagerGdnTest {
 protected:
  void SetUp() override {
    sliding_window_size = 1;  // 与 linear-attn 的 parser 取值一致
    PrefixCacheManagerGdnTest::SetUp();
  }
};

TEST_F(PrefixCacheManagerGdnWindow1Test, MiddleBlockIsNotAHitEndpoint) {
  const int64_t req_a = 91;
  const int64_t req_b = 92;
  const size_t block = static_cast<size_t>(block_token_num);
  const std::vector<int> token_ids(3 * block, 5);

  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_a, token_ids, 2 * block, shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  ASSERT_EQ(shared_block_num, 0u);
  std::vector<int> req_block_ids, swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_a, unique_block_num, req_block_ids, swa_req_block_ids,
                                          swa_block_idx_offset, mamba_kv_cache_block_id)
                  .OK());
  bool block_merged = false;
  // 一次提交跨过两个块：只有末块有快照（快照发布点是 end_state_pos = 2*block）。
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_a, token_ids, 2 * block, req_block_ids, block_merged, swa_req_block_ids,
                                        swa_block_idx_offset)
                  .OK());

  auto* swa = cache_manager_->swa_cache_manager_.get();
  ASSERT_NE(swa, nullptr);
  auto* cached_req = cache_manager_->cached_requests_[req_a].get();
  ASSERT_NE(cached_req, nullptr);
  // 末块盖章；中间块只有 SWA 绑定、没有快照。
  EXPECT_TRUE(swa->IsSWABlockValid(cached_req->cached_blocks[1]->block_id));
  EXPECT_FALSE(swa->IsSWABlockValid(cached_req->cached_blocks[0]->block_id));

  // B 只覆盖中间块（查询按 check-1 匹配，block+1 个 token 才够命中 1 块）：0 命中。
  // 中间块不是合法终点，所以不会有人拿它去恢复一份没写过的 state。
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, block + 1, shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  EXPECT_EQ(shared_block_num, 0u);
  cache_manager_->DestroyFinishedRequest(req_b);

  // B 覆盖到末块（2*block+1 个 token 命中 2 块）：终点块的快照发布过，可以命中。
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, 2 * block + 1, shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  EXPECT_EQ(shared_block_num, 2u);
  EXPECT_EQ(shared_token_num, 2 * block);
  cache_manager_->DestroyFinishedRequest(req_b);
  cache_manager_->DestroyFinishedRequest(req_a);
}

// KDA (stride > 0): the hit endpoint must be a block that actually carries a published
// state snapshot. The flag is set where the state is published (each prefill step end, plus
// the request's final block after the tail chunk is cut to a block boundary), so the hit
// side accepts stride points AND the tail block - neither more nor less. With granularity
// now being the block size (not split_fuse_token_num), this is what stops a hit from landing
// on a block whose state was never written.
// The snapshot-flag cases are driven by snapshot_ready_block, not by split fuse: the old fixture tuned
// split_fuse_token_num to shape a "stride" that no longer exists.
class PrefixCacheManagerGdnSnapshotFlagTest : public PrefixCacheManagerGdnWindow1Test {};

TEST_F(PrefixCacheManagerGdnSnapshotFlagTest, OnlyPublishedBlocksAreHitEndpoints) {
  const int64_t req_a = 311;
  const int64_t req_b = 312;
  const size_t block = static_cast<size_t>(block_token_num);
  const std::vector<int> token_ids(8 * block, 9);
  auto env = Singleton<Environment>::GetInstance();

  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_a, token_ids, 5 * block, shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  ASSERT_EQ(shared_block_num, 0u);
  std::vector<int> req_block_ids, swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_a, unique_block_num, req_block_ids, swa_req_block_ids,
                                          swa_block_idx_offset, mamba_kv_cache_block_id)
                  .OK());

  // Three prefill steps: 2 blocks, 2 blocks, then the final 1 block. Each step end publishes
  // one snapshot, so blocks 1, 3 and 4 (index) carry it; 0 and 2 do not.
  bool block_merged = false;
  for (size_t upto : {2 * block, 4 * block, 5 * block}) {
    ASSERT_TRUE(cache_manager_
                    ->UpdateRequestTokens(req_a, token_ids, upto, req_block_ids, block_merged, swa_req_block_ids,
                                          swa_block_idx_offset)
                    .OK());
  }
  auto* cached_req = cache_manager_->cached_requests_[req_a].get();
  ASSERT_NE(cached_req, nullptr);
  ASSERT_GE(cached_req->cached_blocks.size(), 5u);
  const bool flags[5] = {
      cached_req->cached_blocks[0]->has_linear_attn_snapshot, cached_req->cached_blocks[1]->has_linear_attn_snapshot,
      cached_req->cached_blocks[2]->has_linear_attn_snapshot, cached_req->cached_blocks[3]->has_linear_attn_snapshot,
      cached_req->cached_blocks[4]->has_linear_attn_snapshot,
  };
  EXPECT_FALSE(flags[0]);
  EXPECT_TRUE(flags[1]);
  EXPECT_FALSE(flags[2]);
  EXPECT_TRUE(flags[3]);
  EXPECT_TRUE(flags[4]) << "the request's final block is an endpoint even though it is off-stride";

  // A query that matches 3 blocks must stop at block 1 (the deepest published snapshot).
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, 3 * block + 1, shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  EXPECT_EQ(shared_block_num, 2u) << "block 2 has no snapshot, so the hit must not end there";
  cache_manager_->DestroyFinishedRequest(req_b);

  // A query matching 5 blocks lands on the final block, which does have one.
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, 5 * block + 1, shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  EXPECT_EQ(shared_block_num, 5u) << "the request's last block is a legal endpoint";
  cache_manager_->DestroyFinishedRequest(req_b);
  cache_manager_->DestroyFinishedRequest(req_a);
}

// P0-1 regression: a block whose snapshot slot was evicted must not be a hit endpoint.
//
// has_linear_attn_snapshot is only a semantic marker ("a prefill step ended here"). It is not
// cleared when the SWA slot is released, because SWACacheManager holds no handle on the
// PrefixCachedBlock. Accepting the flag alone therefore re-binds an EMPTY slot in
// AllocateRequestBlocksInternal (that path rebuilds the binding, never the state bytes) and the
// model restores uninitialised KDA state -- a silent false hit.
TEST_F(PrefixCacheManagerGdnSnapshotFlagTest, EvictedSnapshotSlotIsNotAHitEndpoint) {
  const int64_t req_a = 321;
  const int64_t req_b = 322;
  const size_t block = static_cast<size_t>(block_token_num);
  const std::vector<int> token_ids(8 * block, 9);

  size_t shared_block_num = 0, unique_block_num = 0, shared_token_num = 0;
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_a, token_ids, 5 * block, shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  ASSERT_EQ(shared_block_num, 0u);
  std::vector<int> req_block_ids, swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_a, unique_block_num, req_block_ids, swa_req_block_ids,
                                          swa_block_idx_offset, mamba_kv_cache_block_id)
                  .OK());
  bool block_merged = false;
  for (size_t upto : {2 * block, 4 * block, 5 * block}) {
    ASSERT_TRUE(cache_manager_
                    ->UpdateRequestTokens(req_a, token_ids, upto, req_block_ids, block_merged, swa_req_block_ids,
                                          swa_block_idx_offset)
                    .OK());
  }
  auto* cached_req = cache_manager_->cached_requests_[req_a].get();
  ASSERT_NE(cached_req, nullptr);
  ASSERT_GE(cached_req->cached_blocks.size(), 5u);

  // Blocks 1, 3 and 4 carry a snapshot; 0 and 2 do not.
  ASSERT_TRUE(cached_req->cached_blocks[4]->has_linear_attn_snapshot);

  // Evict ONLY the SWA slot of block 4 (the off-stride tail endpoint). The FA tree node stays.
  const size_t tail_id = cached_req->cached_blocks[4]->block_id;
  ASSERT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(tail_id));
  cache_manager_->swa_cache_manager_->SetReclaimable(req_a, tail_id);
  cache_manager_->swa_cache_manager_->FreeSWABlock(tail_id);
  ASSERT_FALSE(cache_manager_->swa_cache_manager_->IsSWABlockValid(tail_id));
  EXPECT_TRUE(cached_req->cached_blocks[4]->has_linear_attn_snapshot)
      << "eviction must not be expected to clear the semantic marker";

  // The deepest endpoint whose slot is still valid is block 3, so a 5-block match stops there.
  ASSERT_TRUE(cache_manager_
                  ->GetRequestPrefixBlockNumber(req_b, token_ids, 5 * block + 1, shared_block_num, unique_block_num,
                                                shared_token_num)
                  .OK());
  EXPECT_EQ(shared_block_num, 4u) << "block 4's slot was evicted; the hit must fall back to block 3";

  cache_manager_->DestroyFinishedRequest(req_b);
  cache_manager_->DestroyFinishedRequest(req_a);
}

TEST_F(PrefixCacheManagerTest, FaLruTouchesMatchedPathAndEvictsOnlyLeaves) {
  cache_manager->InitializeCachedBlocks();
  std::vector<int> prompt_a(33, 1);
  std::fill(prompt_a.begin() + 16, prompt_a.begin() + 32, 2);
  prompt_a.back() = 3;
  std::vector<int> prompt_b(33, 1);
  std::fill(prompt_b.begin() + 16, prompt_b.begin() + 32, 4);
  prompt_b.back() = 5;
  std::vector<int> prompt_c(33, 1);
  std::fill(prompt_c.begin() + 16, prompt_c.begin() + 32, 6);
  prompt_c.back() = 7;

  // Three branches share the first block. After touching the oldest branch A,
  // LRU must evict B; scanning from either end without touch picks A or C.
  for (const auto& [req_id, prompt] :
       std::vector<std::pair<int64_t, std::vector<int>>>{{1, prompt_a}, {2, prompt_b}, {3, prompt_c}}) {
    size_t shared_blocks = 0, unique_blocks = 0, shared_tokens = 0;
    ASSERT_TRUE(
        cache_manager
            ->GetRequestPrefixBlockNumber(req_id, prompt, prompt.size(), shared_blocks, unique_blocks, shared_tokens)
            .OK());
    std::vector<int> fa_ids, swa_ids;
    std::vector<size_t> swa_offsets;
    int mamba_id = -1;
    ASSERT_TRUE(
        cache_manager->AllocateRequestBlocks(req_id, unique_blocks, fa_ids, swa_ids, swa_offsets, mamba_id).OK());
    bool merged = false;
    ASSERT_TRUE(
        cache_manager->UpdateRequestTokens(req_id, prompt, prompt.size(), fa_ids, merged, swa_ids, swa_offsets).OK());
    cache_manager->DestroyFinishedRequest(req_id);
  }

  size_t shared_blocks = 0, unique_blocks = 0, shared_tokens = 0;
  ASSERT_TRUE(
      cache_manager
          ->GetRequestPrefixBlockNumber(4, prompt_a, prompt_a.size(), shared_blocks, unique_blocks, shared_tokens)
          .OK());
  ASSERT_EQ(shared_blocks, 2);
  cache_manager->DestroyFinishedRequest(4);

  size_t freed = 0;
  EXPECT_TRUE(cache_manager->FreeCachedBlocks(1, freed));
  EXPECT_EQ(freed, 1);
  // A was touched, so the older B leaf is evicted first. Its common
  // ancestor must survive even though only one block was requested.
  ASSERT_TRUE(
      cache_manager
          ->GetRequestPrefixBlockNumber(5, prompt_b, prompt_b.size(), shared_blocks, unique_blocks, shared_tokens)
          .OK());
  EXPECT_EQ(shared_blocks, 1);
  cache_manager->DestroyFinishedRequest(5);
  ASSERT_TRUE(
      cache_manager
          ->GetRequestPrefixBlockNumber(6, prompt_a, prompt_a.size(), shared_blocks, unique_blocks, shared_tokens)
          .OK());
  EXPECT_EQ(shared_blocks, 2);
  cache_manager->DestroyFinishedRequest(6);
  ASSERT_TRUE(
      cache_manager
          ->GetRequestPrefixBlockNumber(7, prompt_c, prompt_c.size(), shared_blocks, unique_blocks, shared_tokens)
          .OK());
  EXPECT_EQ(shared_blocks, 2);
  cache_manager->DestroyFinishedRequest(7);

  // An admitted request pins its matched prefix. Its leaf becomes reclaimable
  // again only after the request releases that path.
  ASSERT_TRUE(
      cache_manager
          ->GetRequestPrefixBlockNumber(8, prompt_a, prompt_a.size(), shared_blocks, unique_blocks, shared_tokens)
          .OK());
  ASSERT_EQ(shared_blocks, 2);
  std::vector<int> pinned_fa_ids, pinned_swa_ids;
  std::vector<size_t> pinned_swa_offsets;
  int pinned_mamba_id = -1;
  ASSERT_TRUE(
      cache_manager
          ->AllocateRequestBlocks(8, unique_blocks, pinned_fa_ids, pinned_swa_ids, pinned_swa_offsets, pinned_mamba_id)
          .OK());
  EXPECT_TRUE(cache_manager->FreeCachedBlocks(1, freed));
  EXPECT_EQ(freed, 1);
  // With C gone, A is the only leaf and remains pinned by request 8.
  EXPECT_FALSE(cache_manager->FreeCachedBlocks(1, freed));
  EXPECT_EQ(freed, 0);
  cache_manager->DestroyFinishedRequest(8);

  EXPECT_TRUE(cache_manager->FreeCachedBlocks(1, freed));
  EXPECT_EQ(freed, 1);
  ASSERT_TRUE(
      cache_manager
          ->GetRequestPrefixBlockNumber(9, prompt_a, prompt_a.size(), shared_blocks, unique_blocks, shared_tokens)
          .OK());
  EXPECT_EQ(shared_blocks, 1);
  cache_manager->DestroyFinishedRequest(9);

  EXPECT_TRUE(cache_manager->FreeCachedBlocks(1, freed));
  EXPECT_EQ(freed, 1);
  EXPECT_TRUE(cache_manager->root_cached_block_->children.empty());
}

TEST_F(PrefixCacheManagerTest, FaLruSingleBlockReclaimSkipsReservedOldestLeaf) {
  cache_manager->InitializeCachedBlocks();
  auto cache_prompt = [this](int64_t req_id, int token) {
    std::vector<int> prompt(17, token);
    prompt.back() = token + 10;
    size_t shared = 0, unique = 0, shared_tokens = 0;
    ASSERT_TRUE(
        cache_manager->GetRequestPrefixBlockNumber(req_id, prompt, prompt.size(), shared, unique, shared_tokens).OK());
    std::vector<int> fa_ids, swa_ids;
    std::vector<size_t> swa_offsets;
    int mamba_id = -1;
    ASSERT_TRUE(cache_manager->AllocateRequestBlocks(req_id, unique, fa_ids, swa_ids, swa_offsets, mamba_id).OK());
    bool merged = false;
    ASSERT_TRUE(
        cache_manager->UpdateRequestTokens(req_id, prompt, prompt.size(), fa_ids, merged, swa_ids, swa_offsets).OK());
    cache_manager->DestroyFinishedRequest(req_id);
  };
  cache_prompt(1, 1);
  cache_prompt(2, 2);

  const std::vector<int> oldest_key(16, 1);
  const std::vector<int> newer_key(16, 2);
  PrefixCachedBlock* reserved = cache_manager->root_cached_block_->children.at(oldest_key);
  size_t freed = 0;
  EXPECT_TRUE(cache_manager->FreeCachedBlocks(1, freed, {reserved}));
  EXPECT_EQ(freed, 1);
  EXPECT_EQ(cache_manager->root_cached_block_->children.count(oldest_key), 1);
  EXPECT_EQ(cache_manager->root_cached_block_->children.count(newer_key), 0);

  EXPECT_FALSE(cache_manager->FreeCachedBlocks(1, freed, {reserved}));
  EXPECT_EQ(freed, 0);
  EXPECT_TRUE(cache_manager->FreeCachedBlocks(1, freed));
  EXPECT_EQ(freed, 1);
  EXPECT_TRUE(cache_manager->root_cached_block_->children.empty());
}

// Builds a prompt whose first two blocks are distinct: tokens[0..15] = head,
// tokens[16..31] = body, then a trailing partial block that stays off the tree.
static std::vector<int> MakeFaBranchPrompt(int head, int body, int tail) {
  std::vector<int> prompt(33, head);
  std::fill(prompt.begin() + 16, prompt.begin() + 32, body);
  prompt.back() = tail;
  return prompt;
}

// Caches one two-block branch: the first two blocks land on the tree, the trailing
// partial block does not.
static void CacheFaBranch(PrefixCacheManager* cache_manager, int64_t req_id, const std::vector<int>& prompt) {
  size_t shared = 0, unique = 0, shared_tokens = 0;
  ASSERT_TRUE(
      cache_manager->GetRequestPrefixBlockNumber(req_id, prompt, prompt.size(), shared, unique, shared_tokens).OK());
  std::vector<int> fa_ids, swa_ids;
  std::vector<size_t> swa_offsets;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager->AllocateRequestBlocks(req_id, unique, fa_ids, swa_ids, swa_offsets, mamba_id).OK());
  bool merged = false;
  ASSERT_TRUE(
      cache_manager->UpdateRequestTokens(req_id, prompt, prompt.size(), fa_ids, merged, swa_ids, swa_offsets).OK());
  cache_manager->DestroyFinishedRequest(req_id);
}

TEST_F(PrefixCacheManagerTest, FaLruMultiBlockReclaimPromotesParentInSeqOrder) {
  cache_manager->InitializeCachedBlocks();
  // A and B share their first block; C is a separate branch. Caching in A, B, C
  // order makes the leaf ages A2 < B2 < C2, and B's match re-touches the shared A1.
  const std::vector<int> prompt_a = MakeFaBranchPrompt(1, 2, 3);
  const std::vector<int> prompt_c = MakeFaBranchPrompt(6, 7, 8);
  CacheFaBranch(cache_manager, 1, prompt_a);
  CacheFaBranch(cache_manager, 2, MakeFaBranchPrompt(1, 4, 5));
  CacheFaBranch(cache_manager, 3, prompt_c);

  const std::vector<int> branch_a_key(16, 1);
  const std::vector<int> branch_c_key(16, 6);
  ASSERT_EQ(cache_manager->root_cached_block_->children.count(branch_a_key), 1);
  ASSERT_EQ(cache_manager->root_cached_block_->children.count(branch_c_key), 1);

  // Reclaim three blocks in one call. The heap path must take A2 and B2 by age,
  // then promote A1 once its last child is gone and still take it ahead of the
  // younger C2: a candidate list that appended the promoted parent instead would
  // reach the target on C2 and leave A1 behind.
  size_t freed = 0;
  EXPECT_TRUE(cache_manager->FreeCachedBlocks(3, freed));
  EXPECT_EQ(freed, 3);
  EXPECT_EQ(cache_manager->root_cached_block_->children.count(branch_a_key), 0);
  EXPECT_EQ(cache_manager->root_cached_block_->children.count(branch_c_key), 1);

  size_t shared = 0, unique = 0, shared_tokens = 0;
  ASSERT_TRUE(
      cache_manager->GetRequestPrefixBlockNumber(4, prompt_c, prompt_c.size(), shared, unique, shared_tokens).OK());
  EXPECT_EQ(shared, 2);
  cache_manager->DestroyFinishedRequest(4);

  ASSERT_TRUE(
      cache_manager->GetRequestPrefixBlockNumber(5, prompt_a, prompt_a.size(), shared, unique, shared_tokens).OK());
  EXPECT_EQ(shared, 0);
  cache_manager->DestroyFinishedRequest(5);

  // C2 is the only leaf left, so the next single-block call takes it and stops:
  // the promoted C1 must not be released past the requested count.
  EXPECT_TRUE(cache_manager->FreeCachedBlocks(1, freed));
  EXPECT_EQ(freed, 1);
  EXPECT_EQ(cache_manager->root_cached_block_->children.count(branch_c_key), 1);
  ASSERT_TRUE(
      cache_manager->GetRequestPrefixBlockNumber(6, prompt_c, prompt_c.size(), shared, unique, shared_tokens).OK());
  EXPECT_EQ(shared, 1);
  cache_manager->DestroyFinishedRequest(6);
}

TEST_F(PrefixCacheManagerTest, FaLruMultiBlockReclaimKeepsReservedParentInTree) {
  cache_manager->InitializeCachedBlocks();
  const std::vector<int> prompt_a = MakeFaBranchPrompt(1, 2, 3);
  const std::vector<int> prompt_c = MakeFaBranchPrompt(6, 7, 8);
  CacheFaBranch(cache_manager, 1, prompt_a);
  CacheFaBranch(cache_manager, 2, MakeFaBranchPrompt(1, 4, 5));
  CacheFaBranch(cache_manager, 3, prompt_c);

  const std::vector<int> branch_a_key(16, 1);
  const std::vector<int> branch_c_key(16, 6);
  PrefixCachedBlock* reserved_parent = cache_manager->root_cached_block_->children.at(branch_a_key);

  // A1 becomes a reclaimable leaf once both children are gone, but it sits on the
  // requesting request's path for this call. The loop must not push it back onto
  // the heap: the third block has to come from the younger C2 instead. A missing
  // reserved check would free A1 and leave C2 behind, so the pair of queries below
  // tells the two apart (A1 alive with its child gone, C1 alive with its child gone).
  size_t freed = 0;
  EXPECT_TRUE(cache_manager->FreeCachedBlocks(3, freed, {reserved_parent}));
  EXPECT_EQ(freed, 3);
  EXPECT_EQ(cache_manager->root_cached_block_->children.count(branch_a_key), 1);
  EXPECT_EQ(cache_manager->root_cached_block_->children.count(branch_c_key), 1);

  size_t shared = 0, unique = 0, shared_tokens = 0;
  ASSERT_TRUE(
      cache_manager->GetRequestPrefixBlockNumber(4, prompt_a, prompt_a.size(), shared, unique, shared_tokens).OK());
  EXPECT_EQ(shared, 1);
  cache_manager->DestroyFinishedRequest(4);

  ASSERT_TRUE(
      cache_manager->GetRequestPrefixBlockNumber(5, prompt_c, prompt_c.size(), shared, unique, shared_tokens).OK());
  EXPECT_EQ(shared, 1);
  cache_manager->DestroyFinishedRequest(5);
}
// T11: the replay window [skip, fa_cached) sits in shared prefix blocks, so the request must bind an
// SWA block to that tail block or the replayed rows have nowhere to land. The binding is prepended so
// that swa_block_idx_offsets[0] == skip_block, which is what puts the window floor at the replay start.
TEST_F(PrefixCacheManagerEncoderReplayTest, ReplayWindowBindsSharedTailBlock) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{13, 600}}, token_ids);

  int64_t req_a = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_a, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> a_req_blocks, a_swa_ids;
  std::vector<size_t> a_swa_off;
  int a_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_a, ub, a_req_blocks, a_swa_ids, a_swa_off, a_mamba).OK());
  std::vector<uint8_t> persist(cache_manager_->cached_requests_[req_a]->cached_blocks.size(), 0);
  cache_manager_->SetSwaBlockPersist(req_a, persist);
  bool merged = false;
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_a, token_ids, token_ids.size(), a_req_blocks, merged, a_swa_ids, a_swa_off)
                  .OK());
  cache_manager_->DestroyFinishedRequest(req_a);

  int64_t req_b = 2;
  size_t sb_b = 0, ub_b = 0, st_b = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), sb_b, ub_b, st_b).OK());
  ASSERT_GE(sb_b, 1u);
  const size_t expected_skip_block = (sb_b * block_token_num <= sliding_window_size) ? 0 : (sb_b - 1);

  std::vector<int> b_req_blocks, b_swa_ids;
  std::vector<size_t> b_swa_off;
  int b_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_b, ub_b, b_req_blocks, b_swa_ids, b_swa_off, b_mamba).OK());
  ASSERT_FALSE(b_swa_off.empty());
  // Leading entry is the replayed tail block; the remaining entries stay ascending.
  EXPECT_EQ(b_swa_off[0], expected_skip_block);
  EXPECT_EQ(b_swa_ids.size(), b_swa_off.size());
  for (size_t i = 1; i < b_swa_off.size(); ++i) {
    EXPECT_LT(b_swa_off[i - 1], b_swa_off[i]);
  }

  const size_t tail_fa_id = cache_manager_->cached_requests_[req_b]->cached_blocks[expected_skip_block]->block_id;
  EXPECT_GE(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(tail_fa_id), 0);
  // Never content-fixed: the binding must not become a cross-request SWA hit.
  EXPECT_FALSE(cache_manager_->swa_cache_manager_->IsSWABlockValid(tail_fa_id));

  // A second request with the same prefix shares the binding instead of hitting AllocateSWABlock's
  // "refusing to replace" path (which would fail the allocation).
  int64_t req_c = 3;
  size_t sb_c = 0, ub_c = 0, st_c = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_c, token_ids, token_ids.size(), sb_c, ub_c, st_c).OK());
  std::vector<int> c_req_blocks, c_swa_ids;
  std::vector<size_t> c_swa_off;
  int c_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_c, ub_c, c_req_blocks, c_swa_ids, c_swa_off, c_mamba).OK());
  ASSERT_FALSE(c_swa_off.empty());
  EXPECT_EQ(c_swa_off[0], expected_skip_block);
  EXPECT_EQ(c_swa_ids[0], b_swa_ids[0]);

  // Idempotent: a later step (decode, no new FA block) must not re-bind or drop the window entries.
  std::vector<int> d_req_blocks, d_swa_ids;
  std::vector<size_t> d_swa_off;
  int d_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_b, 0, d_req_blocks, d_swa_ids, d_swa_off, d_mamba).OK());
  EXPECT_EQ(d_swa_off.size(), b_swa_off.size());
  EXPECT_EQ(d_swa_ids.size(), b_swa_ids.size());
  ASSERT_FALSE(d_swa_off.empty());
  EXPECT_EQ(d_swa_off[0], expected_skip_block);

  cache_manager_->DestroyFinishedRequest(req_b);
  cache_manager_->DestroyFinishedRequest(req_c);
  // Reference counted release: the shared binding is reclaimable, not force-freed while req_c held it.
  EXPECT_GE(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(tail_fa_id), 0);
}

// T11b: encoder replay must not let the global-cache path drop the replay-window bindings, since they
// are not backed by remote SWA content.
TEST_F(PrefixCacheManagerEncoderReplayTest, DropUnbackedSwaBlocksKeepsReplayWindow) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{13, 600}}, token_ids);

  int64_t req_a = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_a, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> a_req_blocks, a_swa_ids;
  std::vector<size_t> a_swa_off;
  int a_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_a, ub, a_req_blocks, a_swa_ids, a_swa_off, a_mamba).OK());
  std::vector<uint8_t> persist(cache_manager_->cached_requests_[req_a]->cached_blocks.size(), 0);
  cache_manager_->SetSwaBlockPersist(req_a, persist);
  bool merged = false;
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_a, token_ids, token_ids.size(), a_req_blocks, merged, a_swa_ids, a_swa_off)
                  .OK());
  cache_manager_->DestroyFinishedRequest(req_a);

  int64_t req_b = 2;
  size_t sb_b = 0, ub_b = 0, st_b = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), sb_b, ub_b, st_b).OK());
  std::vector<int> b_req_blocks, b_swa_ids;
  std::vector<size_t> b_swa_off;
  int b_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_b, ub_b, b_req_blocks, b_swa_ids, b_swa_off, b_mamba).OK());
  ASSERT_FALSE(b_swa_off.empty());

  const std::vector<int> swa_ids_before = b_swa_ids;
  const std::vector<size_t> swa_off_before = b_swa_off;
  ASSERT_TRUE(
      cache_manager_->DropUnbackedSwaBlocks(req_b, /*keep_start_block_idx=*/b_swa_off.back() + 1, b_swa_ids, b_swa_off)
          .OK());
  EXPECT_EQ(b_swa_ids, swa_ids_before);
  EXPECT_EQ(b_swa_off, swa_off_before);

  cache_manager_->DestroyFinishedRequest(req_b);
}

// A request without a prefix hit has no replay window: the binding step must stay out of the way and
// leave the ordinary per-new-block SWA binding untouched.
TEST_F(PrefixCacheManagerEncoderReplayTest, FreshRequestBindsNoReplayWindow) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{13, 600}}, token_ids);

  int64_t req = 7;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req, token_ids, token_ids.size(), sb, ub, st).OK());
  EXPECT_EQ(sb, 0u);

  std::vector<int> req_blocks, swa_ids;
  std::vector<size_t> swa_off;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req, ub, req_blocks, swa_ids, swa_off, mamba_id).OK());
  EXPECT_FALSE(cache_manager_->cached_requests_[req]->replay_tail_swa_bound);
  ASSERT_FALSE(swa_off.empty());
  // Ordinary binding starts at the first new FA block.
  EXPECT_EQ(swa_off[0], 0u);
  for (size_t i = 1; i < swa_off.size(); ++i) {
    EXPECT_LT(swa_off[i - 1], swa_off[i]);
  }
  cache_manager_->DestroyFinishedRequest(req);
}

// With the switch off the replay-window binding must not run at all: the request keeps the legacy
// SWA-window behaviour.
TEST_F(PrefixCacheManagerSWATest, SwitchOffSkipsReplayWindowBinding) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{7, 600}}, token_ids);
  RunFullRequest(/*req_id=*/1, token_ids);

  int64_t req_b = 2;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), sb, ub, st).OK());
  ASSERT_GE(sb, 1u);
  std::vector<int> req_blocks, swa_ids;
  std::vector<size_t> swa_off;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_b, ub, req_blocks, swa_ids, swa_off, mamba_id).OK());
  EXPECT_FALSE(cache_manager_->cached_requests_[req_b]->replay_tail_swa_bound);
  cache_manager_->DestroyFinishedRequest(req_b);
}

// Regression for the switch-off path: DropUnbackedSwaBlocks must still trim the window as before
// (the encoder-replay early return is gated on the switch).
TEST_F(PrefixCacheManagerSWATest, SwitchOffDropUnbackedStillTrimsWindow) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{7, 600}}, token_ids);
  RunFullRequest(/*req_id=*/1, token_ids);

  int64_t req_b = 2;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> req_blocks, swa_ids;
  std::vector<size_t> swa_off;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_b, ub, req_blocks, swa_ids, swa_off, mamba_id).OK());

  const size_t expected_kept =
      static_cast<size_t>(std::count_if(swa_off.begin(), swa_off.end(), [](size_t idx) { return idx >= 1u; }));
  ASSERT_TRUE(cache_manager_->DropUnbackedSwaBlocks(req_b, /*keep_start_block_idx=*/1u, swa_ids, swa_off).OK());
  EXPECT_EQ(swa_off.size(), expected_kept);
  EXPECT_EQ(swa_ids.size(), swa_off.size());
  for (size_t idx : swa_off) {
    EXPECT_GE(idx, 1u);
  }
  cache_manager_->DestroyFinishedRequest(req_b);
}

// encoder replay with a window wider than one block (block_token_num=16, sliding_window=128): the
// binding must cover every shared block the window spans, not just the last one.
class PrefixCacheManagerEncoderReplaySmallBlockTest : public testing::Test {
 protected:
  void SetUp() override {
    block_allocator_creation_fn_ = [](MemoryLocation location, size_t block_num, size_t block_size, int rank,
                                      std::shared_ptr<MemoryAllocatorInterface> memory_allocator,
                                      std::shared_ptr<Context> context) {
      return std::make_shared<FakedBlockAllocator>(location, block_num, block_size, rank, memory_allocator, context);
    };
    context_ = std::make_shared<Context>();
    memory_allocator_ = std::make_shared<FakedMemoryAllocator>();

    BlockAllocatorGroupConfig fa_group_config;
    fa_group_config.devices = {0, 1};
    fa_group_config.device_block_num = 200;
    fa_group_config.host_block_num = 200;
    fa_group_config.block_size = block_token_num * 1024 * 1024;
    fa_block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(fa_group_config, memory_allocator_, context_,
                                                                           block_allocator_creation_fn_);

    BlockAllocatorGroupConfig swa_group_config;
    swa_group_config.devices = {0};
    swa_group_config.device_block_num = 200;
    swa_group_config.host_block_num = 0;
    swa_group_config.block_size = block_token_num * 1024 * 1024;
    swa_block_allocator_group_ = std::make_shared<FakedBlockAllocatorGroup>(swa_group_config, memory_allocator_,
                                                                            context_, block_allocator_creation_fn_);

    cache_manager_config_.block_token_num = block_token_num;
    cache_manager_config_.tensor_para_size = 2;
    cache_manager_config_.enable_prefix_caching = true;
    cache_manager_config_.sliding_window_size = sliding_window_size;
    cache_manager_config_.enable_swa_encoder_replay = true;
    cache_manager_ =
        NewPrefixCacheManager(cache_manager_config_, fa_block_allocator_group_, swa_block_allocator_group_);
    cache_manager_->InitializeCachedBlocks();
    faked_token_generator_ = new FakedTokenGenerator();
  }

  void TearDown() override {
    delete faked_token_generator_;
    delete cache_manager_;
  }

  const size_t block_token_num = 16;
  const size_t sliding_window_size = 128;
  CacheManagerConfig cache_manager_config_;
  PrefixCacheManager* cache_manager_ = nullptr;
  FakedTokenGenerator* faked_token_generator_ = nullptr;
  std::shared_ptr<Context> context_ = nullptr;
  std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = nullptr;
  BlockAllocatorCreationFunc block_allocator_creation_fn_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> fa_block_allocator_group_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group_ = nullptr;
};

TEST_F(PrefixCacheManagerEncoderReplaySmallBlockTest, ReplayWindowSpansMultipleBlocks) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{11, 600}}, token_ids);

  int64_t req_a = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_a, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> a_req_blocks, a_swa_ids;
  std::vector<size_t> a_swa_off;
  int a_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_a, ub, a_req_blocks, a_swa_ids, a_swa_off, a_mamba).OK());
  std::vector<uint8_t> persist(cache_manager_->cached_requests_[req_a]->cached_blocks.size(), 0);
  cache_manager_->SetSwaBlockPersist(req_a, persist);
  bool merged = false;
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_a, token_ids, token_ids.size(), a_req_blocks, merged, a_swa_ids, a_swa_off)
                  .OK());
  cache_manager_->DestroyFinishedRequest(req_a);

  int64_t req_b = 2;
  size_t sb_b = 0, ub_b = 0, st_b = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), sb_b, ub_b, st_b).OK());
  ASSERT_GT(sb_b, sliding_window_size / block_token_num);
  const size_t window_blocks = sliding_window_size / block_token_num;  // 8
  const size_t expected_skip_block = sb_b - window_blocks;

  std::vector<int> b_req_blocks, b_swa_ids;
  std::vector<size_t> b_swa_off;
  int b_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_b, ub_b, b_req_blocks, b_swa_ids, b_swa_off, b_mamba).OK());
  EXPECT_TRUE(cache_manager_->cached_requests_[req_b]->replay_tail_swa_bound);
  ASSERT_GE(b_swa_off.size(), window_blocks);
  EXPECT_EQ(b_swa_ids.size(), b_swa_off.size());
  // The whole replayed window is bound, ascending, and starts at the replay start.
  for (size_t i = 0; i < window_blocks; ++i) {
    EXPECT_EQ(b_swa_off[i], expected_skip_block + i);
  }
  for (size_t i = 1; i < b_swa_off.size(); ++i) {
    EXPECT_LT(b_swa_off[i - 1], b_swa_off[i]);
  }
  cache_manager_->DestroyFinishedRequest(req_b);
}

// Real decode-step sequence reproduced: the prefill step allocated without a prefix hit and filled the
// window with this request's own FA blocks (then UpdateRequestTokens trimmed it to the trailing SWA
// window), and a later step grows the FA boundary because the request now matches its own blocks. The
// binding must recognise the entries it already owns and merge instead of prepending a duplicate index —
// offsets are read back as offsets[0] + i by V41SwaPoolTokenPos, so a duplicate silently redirects a
// whole block of tokens to the wrong SWA row.
TEST_F(PrefixCacheManagerEncoderReplayTest, PrivateReplayBindingsRemainSeparateAfterPrefixMerge) {
  cache_manager_->swa_cache_manager_->SetRequestPrivateMode(true);
  const size_t before = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();
  std::vector<int> tokens;
  faked_token_generator_->GeneratePromptTokens({{17, 600}}, tokens);
  std::vector<int> fa_a, swa_a, fa_b, swa_b;
  std::vector<size_t> off_a, off_b;
  int mamba = -1;
  for (int64_t req : {int64_t{71}, int64_t{72}}) {
    size_t shared = 0, unique = 0, skip = 0;
    ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req, tokens, tokens.size(), shared, unique, skip).OK());
    auto& fa = req == 71 ? fa_a : fa_b;
    auto& swa = req == 71 ? swa_a : swa_b;
    auto& off = req == 71 ? off_a : off_b;
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req, unique, fa, swa, off, mamba).OK());
    bool merged = false;
    ASSERT_TRUE(cache_manager_->UpdateRequestTokens(req, tokens, tokens.size(), fa, merged, swa, off).OK());
  }
  ASSERT_FALSE(swa_a.empty());
  ASSERT_FALSE(swa_b.empty());
  for (const auto slot : swa_a) {
    EXPECT_EQ(std::find(swa_b.begin(), swa_b.end(), slot), swa_b.end());
  }
  const auto saved_b = swa_b;
  cache_manager_->DestroyFinishedRequest(71);
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(72, 0, fa_b, swa_b, off_b, mamba).OK());
  EXPECT_EQ(swa_b, saved_b);
  cache_manager_->DestroyFinishedRequest(72);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), before);
}

TEST_F(PrefixCacheManagerEncoderReplayTest, PrivateDecodeDoesNotRebindExpiredReplayBlocks) {
  cache_manager_->swa_cache_manager_->SetRequestPrivateMode(true);
  std::vector<int> tokens;
  faked_token_generator_->GeneratePromptTokens({{19, 1024}}, tokens);
  size_t shared = 0, unique = 0, skip = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(73, tokens, tokens.size(), shared, unique, skip).OK());
  std::vector<int> fa, swa;
  std::vector<size_t> offsets;
  int mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(73, unique, fa, swa, offsets, mamba).OK());
  bool merged = false;
  ASSERT_TRUE(cache_manager_->UpdateRequestTokens(73, tokens, tokens.size(), fa, merged, swa, offsets).OK());
  auto* request = cache_manager_->cached_requests_[73].get();
  ASSERT_TRUE(request->replay_tail_swa_bound);
  const auto saved_offsets = offsets;
  const auto saved_slots = swa;
  // A completed FA block boundary can lag the real sliding window during decode.
  request->shared_block_num = 1;
  const size_t available = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(73, 0, fa, swa, offsets, mamba).OK());
  EXPECT_EQ(offsets, saved_offsets);
  EXPECT_EQ(swa, saved_slots);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), available);
  cache_manager_->DestroyFinishedRequest(73);
}

TEST_F(PrefixCacheManagerEncoderReplayTest, ReplayWindowMergeKeepsAscendingOffsets) {
  const size_t available_before = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();

  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{17, 600}}, token_ids);

  int64_t req = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req, token_ids, token_ids.size(), sb, ub, st).OK());
  ASSERT_EQ(sb, 0u);
  std::vector<int> req_blocks, swa_ids;
  std::vector<size_t> swa_off;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req, ub, req_blocks, swa_ids, swa_off, mamba_id).OK());

  std::vector<uint8_t> persist(cache_manager_->cached_requests_[req]->cached_blocks.size(), 0);
  cache_manager_->SetSwaBlockPersist(req, persist);
  bool merged = false;
  ASSERT_TRUE(
      cache_manager_->UpdateRequestTokens(req, token_ids, token_ids.size(), req_blocks, merged, swa_ids, swa_off).OK());
  ASSERT_GE(swa_off.size(), 2u);
  const size_t window_back_idx = swa_off.back();
  ASSERT_LT(swa_off.front(), window_back_idx);

  // The decode-step fill advances the FA boundary without recomputing the window (this is what makes the
  // binding run again with replay_tail_swa_bound still false).
  cache_manager_->cached_requests_[req]->shared_block_num = window_back_idx + 1;

  std::vector<int> d_req_blocks, d_swa_ids;
  std::vector<size_t> d_swa_off;
  int d_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req, 0, d_req_blocks, d_swa_ids, d_swa_off, d_mamba).OK());

  // The replay floor is already inside the window: no duplicate entry, still strictly ascending.
  ASSERT_FALSE(d_swa_off.empty());
  EXPECT_TRUE(cache_manager_->cached_requests_[req]->replay_tail_swa_bound);
  for (size_t i = 1; i < d_swa_off.size(); ++i) {
    EXPECT_LT(d_swa_off[i - 1], d_swa_off[i]) << "offsets must stay strictly ascending at index " << i;
  }
  EXPECT_EQ(static_cast<size_t>(std::count(d_swa_off.begin(), d_swa_off.end(), window_back_idx)), 1u);

  // Repeating the same step must be idempotent: no extra entry, no re-acquire of the same block.
  std::vector<int> e_req_blocks, e_swa_ids;
  std::vector<size_t> e_swa_off;
  int e_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req, 0, e_req_blocks, e_swa_ids, e_swa_off, e_mamba).OK());
  EXPECT_EQ(e_swa_off, d_swa_off);

  // No holder leaked: after the request ends every bound block is reclaimable again.
  cache_manager_->DestroyFinishedRequest(req);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), available_before);
}

// The replay binding must survive the state a retracted/re-entered request is put back into: the window
// lists are released and cleared (retract path) and the flag is reset with them, so the next allocate has
// to rebuild the window instead of leaving the replay rows unbound. Re-querying a *running* request is
// rejected by the state guard, which is why this test reproduces the post-retract state directly.
TEST_F(PrefixCacheManagerEncoderReplayTest, ReplayWindowRebindsAfterWindowReset) {
  const size_t available_before = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();

  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{19, 600}}, token_ids);

  int64_t req = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> req_blocks, swa_ids;
  std::vector<size_t> swa_off;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req, ub, req_blocks, swa_ids, swa_off, mamba_id).OK());
  std::vector<uint8_t> persist(cache_manager_->cached_requests_[req]->cached_blocks.size(), 0);
  cache_manager_->SetSwaBlockPersist(req, persist);
  bool merged = false;
  ASSERT_TRUE(
      cache_manager_->UpdateRequestTokens(req, token_ids, token_ids.size(), req_blocks, merged, swa_ids, swa_off).OK());

  // The request now matches its own blocks: bind the replay window on the next step.
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req, 0, req_blocks, swa_ids, swa_off, mamba_id).OK());
  ASSERT_TRUE(cache_manager_->cached_requests_[req]->replay_tail_swa_bound);

  // Retract/re-entry state: release the holders, clear the window and reset the binding flag together.
  auto* cached_request = cache_manager_->cached_requests_[req].get();
  for (size_t fa_block_id : cached_request->swa_window_fa_block_ids) {
    cache_manager_->swa_cache_manager_->SetReclaimable(req, fa_block_id);
  }
  cached_request->swa_window_fa_block_ids.clear();
  cached_request->swa_window_block_idxs.clear();
  cached_request->replay_tail_swa_bound = false;

  std::vector<int> f_req_blocks, f_swa_ids;
  std::vector<size_t> f_swa_off;
  int f_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req, 0, f_req_blocks, f_swa_ids, f_swa_off, f_mamba).OK());
  EXPECT_TRUE(cache_manager_->cached_requests_[req]->replay_tail_swa_bound)
      << "an unbound request must re-bind the replay window instead of leaving the rows at -1";
  ASSERT_FALSE(f_swa_off.empty());
  for (size_t i = 1; i < f_swa_off.size(); ++i) {
    EXPECT_LT(f_swa_off[i - 1], f_swa_off[i]);
  }

  cache_manager_->DestroyFinishedRequest(req);
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), available_before);
}

// Binding OOM must fail closed: the request stays unbound (never silently degraded to -1 window rows,
// which would reopen the hole this feature closes) and no holder is leaked. The pool is exhausted through
// the manager itself so that only the replay-window binding cannot be satisfied — the request's FA side is
// a full prefix hit and needs at most one new block.
TEST_F(PrefixCacheManagerEncoderReplaySmallBlockTest, ReplayWindowOomKeepsWindowUnbound) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{23, 600}}, token_ids);

  // Fill the prefix tree with a first request, then release it so its SWA blocks turn reclaimable.
  int64_t req_a = 1;
  size_t sb = 0, ub = 0, st = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_a, token_ids, token_ids.size(), sb, ub, st).OK());
  std::vector<int> a_req_blocks, a_swa_ids;
  std::vector<size_t> a_swa_off;
  int a_mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_a, ub, a_req_blocks, a_swa_ids, a_swa_off, a_mamba).OK());
  std::vector<uint8_t> persist(cache_manager_->cached_requests_[req_a]->cached_blocks.size(), 0);
  cache_manager_->SetSwaBlockPersist(req_a, persist);
  bool merged = false;
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_a, token_ids, token_ids.size(), a_req_blocks, merged, a_swa_ids, a_swa_off)
                  .OK());
  cache_manager_->DestroyFinishedRequest(req_a);

  // Exhaust the pool through the manager (synthetic holders) until fewer than one replay window is free.
  const size_t window_blocks = sliding_window_size / block_token_num;
  ASSERT_GT(window_blocks, 0u);
  const int64_t synthetic_req = 9000;
  size_t synthetic_fa_id = 100000;
  while (cache_manager_->swa_cache_manager_->GetAvailableBlockCount() >= window_blocks) {
    if (cache_manager_->swa_cache_manager_->AllocateSWABlock(synthetic_req, synthetic_fa_id, 0) < 0) {
      break;
    }
    ++synthetic_fa_id;
  }
  ASSERT_LT(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), window_blocks);

  int64_t req_b = 2;
  size_t sb_b = 0, ub_b = 0, st_b = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), sb_b, ub_b, st_b).OK());
  ASSERT_GT(sb_b, window_blocks);

  std::vector<int> b_req_blocks, b_swa_ids;
  std::vector<size_t> b_swa_off;
  int b_mamba = -1;
  const Status status = cache_manager_->AllocateRequestBlocks(req_b, ub_b, b_req_blocks, b_swa_ids, b_swa_off, b_mamba);
  EXPECT_FALSE(status.OK()) << "a window that cannot be bound must fail instead of degrading to -1 rows";
  EXPECT_EQ(status.GetCode(), RET_OUT_OF_DEVICE_MEMORY);
  EXPECT_FALSE(cache_manager_->cached_requests_[req_b]->replay_tail_swa_bound);
  EXPECT_TRUE(cache_manager_->cached_requests_[req_b]->swa_window_fa_block_ids.empty());
  EXPECT_TRUE(cache_manager_->cached_requests_[req_b]->swa_window_block_idxs.empty());
  cache_manager_->DestroyFinishedRequest(req_b);

  // Release the synthetic holders (same order as the production cleanup paths).
  for (size_t fa_id = 100000; fa_id < synthetic_fa_id; ++fa_id) {
    cache_manager_->swa_cache_manager_->SetReclaimable(synthetic_req, fa_id);
    cache_manager_->swa_cache_manager_->FreeSWABlock(fa_id);
  }
}

// ===========================================================================
// ClearAllCachedBlocks（本地清理接口的底层实现）
// ===========================================================================

// 空 cache 上清理：三个计数都回填 0，且不访问空指针（swa_manager 存在）。
TEST_F(PrefixCacheManagerSWATest, ClearAllCachedBlocksOnEmptyCache) {
  size_t freed_fa = 123, freed_swa = 456, skipped = 789;
  cache_manager_->ClearAllCachedBlocks(freed_fa, freed_swa, skipped);
  EXPECT_EQ(freed_fa, 0u);
  EXPECT_EQ(freed_swa, 0u);
  EXPECT_EQ(skipped, 0u);
}

// 有在途请求时清理：计数按「释放 / 跳过」分别回填，且不抛异常。
TEST_F(PrefixCacheManagerSWATest, ClearAllCachedBlocksCountsFreedAndSkipped) {
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{1, 80}}, token_ids);
  int64_t req_id = 1;
  size_t shared = 0, unique = 0, shared_token = 0;
  cache_manager_->GetRequestPrefixBlockNumber(req_id, token_ids, token_ids.size(), shared, unique, shared_token);
  std::vector<int> req_block_ids, swa_req_block_ids;
  std::vector<size_t> swa_block_idx_offset;
  int mamba_kv_cache_block_id = -1;
  ASSERT_TRUE(cache_manager_
                  ->AllocateRequestBlocks(req_id, unique, req_block_ids, swa_req_block_ids, swa_block_idx_offset,
                                          mamba_kv_cache_block_id)
                  .OK());
  bool block_merged = false;
  ASSERT_TRUE(cache_manager_
                  ->UpdateRequestTokens(req_id, token_ids, token_ids.size(), req_block_ids, block_merged,
                                        swa_req_block_ids, swa_block_idx_offset)
                  .OK());

  size_t freed_fa = 0, freed_swa = 0, skipped = 0;
  EXPECT_NO_THROW(cache_manager_->ClearAllCachedBlocks(freed_fa, freed_swa, skipped));
  // 缓存里已有该请求的 FA/SWA 块：清理后计数必须有回填（释放 + 跳过 >= 1）。
  EXPECT_GE(freed_swa + skipped, 1u);
}

TEST_F(PrefixCacheManagerSWATest, SwaPoolDrainedRebindFailsWithoutLeakingHolders) {
  const size_t available_before = cache_manager_->swa_cache_manager_->GetAvailableBlockCount();

  // Seed the prefix tree so a later request re-binds a multi-block SWA window.
  std::vector<int> token_ids;
  faked_token_generator_->GeneratePromptTokens({{11, 600}}, token_ids);

  int64_t req_a = 1;
  {
    size_t sb = 0, ub = 0, st = 0;
    ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_a, token_ids, token_ids.size(), sb, ub, st).OK());
    std::vector<int> a_blocks, a_swa;
    std::vector<size_t> a_off;
    int a_mamba = -1;
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_a, ub, a_blocks, a_swa, a_off, a_mamba).OK());
    bool merged = false;
    ASSERT_TRUE(
        cache_manager_->UpdateRequestTokens(req_a, token_ids, token_ids.size(), a_blocks, merged, a_swa, a_off).OK());
    cache_manager_->DestroyFinishedRequest(req_a);
  }

  // Second request hits the same prefix; this query establishes its SWA window (the list is built
  // at query time from the matched content-fixed blocks, before any allocation).
  int64_t req_b = 2;
  size_t sb_b = 0, ub_b = 0, st_b = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_b, token_ids, token_ids.size(), sb_b, ub_b, st_b).OK());
  const size_t window_len = cache_manager_->cached_requests_[req_b]->swa_window_fa_block_ids.size();
  ASSERT_GE(window_len, 2u) << "test needs a multi-block SWA window for the partial-failure path";

  // The rebind loop only *allocates* (and can therefore fail) for window positions whose SWA block
  // is gone (GetSWAMemoryBlockId < 0) -- positions that still have a block just re-Acquire, which
  // never fails. Free the LAST window entry's SWA block while keeping its FA tree node matchable,
  // so that exactly one bind has to allocate from a pool we then drain.
  const std::vector<size_t> window_ids = cache_manager_->cached_requests_[req_b]->swa_window_fa_block_ids;
  ASSERT_FALSE(window_ids.empty());
  cache_manager_->swa_cache_manager_->FreeSWABlock(window_ids.back());
  ASSERT_LT(cache_manager_->swa_cache_manager_->GetSWAMemoryBlockId(window_ids.back()), 0)
      << "the last window position must be unbacked for this test to reach the allocate-failure path";

  // Drain every remaining free SWA block so that allocation for that position must fail.
  const int64_t synthetic_req = 9000;
  size_t synthetic_fa_id = 100000;
  while (cache_manager_->swa_cache_manager_->GetAvailableBlockCount() > 0) {
    if (cache_manager_->swa_cache_manager_->AllocateSWABlock(synthetic_req, synthetic_fa_id, 0) < 0) {
      break;
    }
    ++synthetic_fa_id;
  }
  ASSERT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), 0u)
      << "pool must be fully drained so the rebind cannot allocate";

  std::vector<int> b_blocks, b_swa;
  std::vector<size_t> b_off;
  int b_mamba = -1;
  const Status status = cache_manager_->AllocateRequestBlocks(req_b, ub_b, b_blocks, b_swa, b_off, b_mamba);
  EXPECT_FALSE(status.OK()) << "re-bind must fail once the pool cannot cover the whole window";

  // The invariant: a failed allocation must not permanently strand SWA blocks. Every holder the
  // request legitimately holds is released by DestroyFinishedRequest, so once the synthetic holders
  // are also freed the pool must return to its original watermark. A leak here is exactly what turns
  // a transient OOM into the scheduler livelock seen under sustained DCP+prefix+DSpark load.
  cache_manager_->DestroyFinishedRequest(req_b);

  // Release the synthetic holders.
  for (size_t fa_id = 100000; fa_id < synthetic_fa_id; ++fa_id) {
    cache_manager_->swa_cache_manager_->SetReclaimable(synthetic_req, fa_id);
    cache_manager_->swa_cache_manager_->FreeSWABlock(fa_id);
  }
  EXPECT_EQ(cache_manager_->swa_cache_manager_->GetAvailableBlockCount(), available_before)
      << "pool must be fully recoverable after the failed bind is rolled back";
}

// MTP copies the last hit block because NextN row N-1 depends on the first unmatched token.
// The private page stays out of the radix tree. An empty free pool leaves the shared page in
// place and records no source, so a later write cannot target it.
TEST_F(PrefixCacheManagerTest, NextnBoundaryCowKeepsSharedPage) {
  auto env = Singleton<Environment>::GetInstance();
  BatchSchedulerConfig saved;
  ASSERT_TRUE(env->GetBatchSchedulerConfig(saved).OK());
  struct RestoreBatchConfig {
    std::shared_ptr<Environment> env;
    BatchSchedulerConfig cfg;
    ~RestoreBatchConfig() { env->SetBatchSchedulerConfig(cfg); }
  } restore{env, saved};

  BatchSchedulerConfig mtp = saved;
  mtp.mtp_step_num = 5;
  env->SetBatchSchedulerConfig(mtp);

  delete cache_manager;
  cache_manager = NewPrefixCacheManager(cache_manager_config, block_allocator_group_);
  cache_manager->InitializeCachedBlocks();

  std::vector<int> prompt;
  faked_token_generator->GeneratePromptTokens({std::make_pair(21, 20)}, prompt);
  int64_t producer = 101;
  size_t shared_blocks = 0;
  size_t unique_blocks = 0;
  size_t shared_tokens = 0;
  cache_manager->GetRequestPrefixBlockNumber(producer, prompt, prompt.size(), shared_blocks, unique_blocks,
                                             shared_tokens);
  ASSERT_EQ(shared_blocks, 0u);
  ASSERT_EQ(unique_blocks, 2u);
  std::vector<int> producer_ids;
  std::vector<int> swa_ids;
  std::vector<size_t> swa_offsets;
  int mamba_block = -1;
  ASSERT_TRUE(
      cache_manager->AllocateRequestBlocks(producer, unique_blocks, producer_ids, swa_ids, swa_offsets, mamba_block)
          .OK());
  bool merged = false;
  ASSERT_TRUE(
      cache_manager->UpdateRequestTokens(producer, prompt, block_token_num, producer_ids, merged, swa_ids, swa_offsets)
          .OK());
  const int published = cache_manager->cached_requests_[producer]->cached_blocks[0]->memory_block_id;
  cache_manager->DestroyFinishedRequest(producer);
  ASSERT_TRUE(TreeHasMemory(cache_manager->root_cached_block_, published));

  const size_t free_after_publish = cache_manager->free_cached_blocks_.size();
  ASSERT_GT(free_after_publish, 1u);
  std::vector<int> filler_tokens;
  faked_token_generator->GeneratePromptTokens(
      {std::make_pair(99, static_cast<int>((free_after_publish - 1) * block_token_num))}, filler_tokens);
  int64_t filler = 102;
  cache_manager->GetRequestPrefixBlockNumber(filler, filler_tokens, filler_tokens.size(), shared_blocks, unique_blocks,
                                             shared_tokens);
  ASSERT_EQ(shared_blocks, 0u);
  ASSERT_EQ(unique_blocks, free_after_publish - 1);
  std::vector<int> filler_ids;
  ASSERT_TRUE(
      cache_manager->AllocateRequestBlocks(filler, unique_blocks, filler_ids, swa_ids, swa_offsets, mamba_block).OK());
  ASSERT_EQ(cache_manager->free_cached_blocks_.size(), 1u);

  std::vector<int> starved_tokens(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(block_token_num));
  starved_tokens.push_back(7);
  int64_t starved = 103;
  cache_manager->GetRequestPrefixBlockNumber(starved, starved_tokens, starved_tokens.size(), shared_blocks,
                                             unique_blocks, shared_tokens);
  ASSERT_EQ(shared_blocks, 1u);
  ASSERT_EQ(unique_blocks, 1u);
  // starved's own FA allocation consumes the last free block, so the NextN boundary COW has nothing to take.
  // Tolerant by design (same as upstream NoteNextnCacheWrite): the allocation succeeds, the request keeps its
  // hit without a private boundary block, and the shifted NextN row is simply not reused.
  std::vector<int> starved_ids;
  ASSERT_TRUE(
      cache_manager->AllocateRequestBlocks(starved, unique_blocks, starved_ids, swa_ids, swa_offsets, mamba_block)
          .OK());
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(starved), -1);
  ASSERT_EQ(starved_ids.size(), 2u);
  EXPECT_EQ(starved_ids[0], published);
  EXPECT_EQ(cache_manager->cached_requests_[starved]->nextn_boundary_block, nullptr);
  cache_manager->DestroyFinishedRequest(filler);
  cache_manager->DestroyFinishedRequest(starved);

  auto allocate_hit = [&](int64_t req_id, std::vector<int>* ids) {
    std::vector<int> tokens(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(block_token_num));
    tokens.push_back(static_cast<int>(9000 + req_id));
    tokens.push_back(9001);
    tokens.push_back(9002);
    tokens.push_back(9003);
    size_t shared = 0;
    size_t unique = 0;
    size_t shared_token_num = 0;
    cache_manager->GetRequestPrefixBlockNumber(req_id, tokens, tokens.size(), shared, unique, shared_token_num);
    EXPECT_EQ(shared, 1u);
    EXPECT_EQ(unique, 1u);
    std::vector<int> swa;
    std::vector<size_t> offsets;
    int mamba = -1;
    EXPECT_TRUE(cache_manager->AllocateRequestBlocks(req_id, unique, *ids, swa, offsets, mamba).OK());
  };

  std::vector<int> first_ids;
  std::vector<int> second_ids;
  allocate_hit(201, &first_ids);
  allocate_hit(202, &second_ids);
  ASSERT_EQ(first_ids.size(), 2u);
  ASSERT_EQ(second_ids.size(), 2u);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(201), published);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(202), published);
  EXPECT_NE(first_ids[0], published);
  EXPECT_NE(second_ids[0], published);
  EXPECT_NE(first_ids[0], second_ids[0]);
  EXPECT_EQ(cache_manager->cached_requests_[201]->cached_blocks[0]->memory_block_id, published);
  EXPECT_EQ(cache_manager->cached_requests_[201]->nextn_boundary_block->parent, nullptr);
  EXPECT_FALSE(TreeHasMemory(cache_manager->root_cached_block_, first_ids[0]));
  EXPECT_FALSE(TreeHasMemory(cache_manager->root_cached_block_, second_ids[0]));

  std::vector<int> extended(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(block_token_num));
  extended.resize(block_token_num * 2, 3);
  merged = false;
  ASSERT_TRUE(
      cache_manager->UpdateRequestTokens(201, extended, block_token_num * 2, first_ids, merged, swa_ids, swa_offsets)
          .OK());
  EXPECT_EQ(cache_manager->cached_requests_[201]->cached_blocks[0]->memory_block_id, published);
  EXPECT_EQ(cache_manager->cached_requests_[201]->cached_blocks[1]->memory_block_id, first_ids[1]);
  EXPECT_FALSE(TreeHasMemory(cache_manager->root_cached_block_, first_ids[0]));

  cache_manager->DestroyFinishedRequest(201);
  cache_manager->DestroyFinishedRequest(202);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(201), -1);

  std::vector<int> third_ids;
  allocate_hit(203, &third_ids);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(203), published);
  EXPECT_NE(third_ids[0], published);
  EXPECT_EQ(cache_manager->cached_requests_[203]->cached_blocks[0]->memory_block_id, published);
  EXPECT_FALSE(TreeHasMemory(cache_manager->root_cached_block_, third_ids[0]));
  cache_manager->DestroyFinishedRequest(203);
}

// A request that publishes its own blocks must keep those pages. shared_block_num
// advances as blocks fill, but that cursor is not an external prefix hit.
TEST_F(PrefixCacheManagerTest, OwnPublishedBlocksAreNotCowTargets) {
  auto env = Singleton<Environment>::GetInstance();
  BatchSchedulerConfig saved;
  ASSERT_TRUE(env->GetBatchSchedulerConfig(saved).OK());
  struct RestoreBatchConfig {
    std::shared_ptr<Environment> env;
    BatchSchedulerConfig cfg;
    ~RestoreBatchConfig() { env->SetBatchSchedulerConfig(cfg); }
  } restore{env, saved};
  BatchSchedulerConfig mtp = saved;
  mtp.mtp_step_num = 5;
  env->SetBatchSchedulerConfig(mtp);

  delete cache_manager;
  cache_manager = NewPrefixCacheManager(cache_manager_config, block_allocator_group_);
  cache_manager->InitializeCachedBlocks();

  std::vector<int> prompt;
  faked_token_generator->GeneratePromptTokens({{std::make_pair(51, static_cast<int>(block_token_num * 2 + 4))}},
                                              prompt);
  int64_t req = 601;
  size_t shared = 0;
  size_t unique = 0;
  size_t shared_tokens = 0;
  cache_manager->GetRequestPrefixBlockNumber(req, prompt, prompt.size(), shared, unique, shared_tokens);
  ASSERT_EQ(shared, 0u);
  EXPECT_EQ(cache_manager->cached_requests_[req]->nextn_hit_block_num, 0u);

  std::vector<int> ids;
  std::vector<int> swa_ids;
  std::vector<size_t> swa_offsets;
  int mamba = -1;
  ASSERT_TRUE(cache_manager->AllocateRequestBlocks(req, 1, ids, swa_ids, swa_offsets, mamba).OK());
  ASSERT_EQ(ids.size(), 1u);
  const int own_page = ids[0];
  bool merged = false;
  ASSERT_TRUE(cache_manager->UpdateRequestTokens(req, prompt, block_token_num, ids, merged, swa_ids, swa_offsets).OK());
  ASSERT_EQ(cache_manager->cached_requests_[req]->shared_block_num, 1u);
  EXPECT_EQ(cache_manager->cached_requests_[req]->nextn_hit_block_num, 0u);

  ASSERT_TRUE(cache_manager->AllocateRequestBlocks(req, 1, ids, swa_ids, swa_offsets, mamba).OK());
  ASSERT_EQ(ids.size(), 2u);
  EXPECT_EQ(ids[0], own_page);
  EXPECT_NE(ids[1], own_page);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(req), -1);
  EXPECT_EQ(cache_manager->cached_requests_[req]->nextn_boundary_block, nullptr);
  EXPECT_EQ(cache_manager->cached_requests_[req]->cached_blocks[0]->memory_block_id, own_page);
  cache_manager->DestroyFinishedRequest(req);

  std::vector<int> hit_tokens(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(block_token_num));
  hit_tokens.resize(block_token_num * 2 + 4, 8);
  int64_t hitter = 602;
  cache_manager->GetRequestPrefixBlockNumber(hitter, hit_tokens, hit_tokens.size(), shared, unique, shared_tokens);
  ASSERT_EQ(shared, 1u);
  EXPECT_EQ(cache_manager->cached_requests_[hitter]->nextn_hit_block_num, 1u);
  std::vector<int> hit_ids;
  ASSERT_TRUE(cache_manager->AllocateRequestBlocks(hitter, 1, hit_ids, swa_ids, swa_offsets, mamba).OK());
  ASSERT_EQ(hit_ids.size(), 2u);
  const int private_page = hit_ids[0];
  const int hitter_own = hit_ids[1];
  EXPECT_NE(private_page, own_page);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(hitter), own_page);
  merged = false;
  ASSERT_TRUE(
      cache_manager->UpdateRequestTokens(hitter, hit_tokens, block_token_num * 2, hit_ids, merged, swa_ids, swa_offsets)
          .OK());
  ASSERT_EQ(cache_manager->cached_requests_[hitter]->shared_block_num, 2u);
  EXPECT_EQ(cache_manager->cached_requests_[hitter]->nextn_hit_block_num, 1u);

  ASSERT_TRUE(cache_manager->AllocateRequestBlocks(hitter, 1, hit_ids, swa_ids, swa_offsets, mamba).OK());
  ASSERT_EQ(hit_ids.size(), 3u);
  EXPECT_EQ(hit_ids[0], private_page);
  EXPECT_EQ(hit_ids[1], hitter_own);
  EXPECT_EQ(cache_manager->cached_requests_[hitter]->cached_blocks[1]->memory_block_id, hitter_own);
  cache_manager->DestroyFinishedRequest(hitter);
}

// DSpark reuses mtp_step_num for its draft block size but never replays NextN boundary rows.
// Prefix hits must keep the shared page directly without allocating a private COW block.
TEST_F(PrefixCacheManagerTest, NextnBoundaryCowSkippedForDspark) {
  auto env = Singleton<Environment>::GetInstance();
  BatchSchedulerConfig saved;
  ASSERT_TRUE(env->GetBatchSchedulerConfig(saved).OK());
  struct RestoreBatchConfig {
    std::shared_ptr<Environment> env;
    BatchSchedulerConfig cfg;
    ~RestoreBatchConfig() { env->SetBatchSchedulerConfig(cfg); }
  } restore{env, saved};

  BatchSchedulerConfig dspark = saved;
  dspark.mtp_step_num = 5;
  dspark.dspark_block_size = 5;
  env->SetBatchSchedulerConfig(dspark);

  delete cache_manager;
  cache_manager = NewPrefixCacheManager(cache_manager_config, block_allocator_group_);
  cache_manager->InitializeCachedBlocks();

  std::vector<int> prompt;
  faked_token_generator->GeneratePromptTokens({std::make_pair(71, 20)}, prompt);
  int64_t producer = 701;
  size_t shared = 0;
  size_t unique = 0;
  size_t shared_tokens = 0;
  cache_manager->GetRequestPrefixBlockNumber(producer, prompt, prompt.size(), shared, unique, shared_tokens);
  ASSERT_EQ(unique, 2u);
  std::vector<int> producer_ids;
  std::vector<int> swa_ids;
  std::vector<size_t> swa_offsets;
  int mamba = -1;
  ASSERT_TRUE(cache_manager->AllocateRequestBlocks(producer, unique, producer_ids, swa_ids, swa_offsets, mamba).OK());
  bool merged = false;
  ASSERT_TRUE(
      cache_manager->UpdateRequestTokens(producer, prompt, block_token_num, producer_ids, merged, swa_ids, swa_offsets)
          .OK());
  const int published = cache_manager->cached_requests_[producer]->cached_blocks[0]->memory_block_id;
  cache_manager->DestroyFinishedRequest(producer);

  std::vector<int> hit_prompt(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(block_token_num));
  hit_prompt.resize(block_token_num + 4, 8);
  int64_t hitter = 702;
  cache_manager->GetRequestPrefixBlockNumber(hitter, hit_prompt, hit_prompt.size(), shared, unique, shared_tokens);
  ASSERT_EQ(shared, 1u);
  ASSERT_EQ(unique, 1u);
  std::vector<int> hit_ids;
  ASSERT_TRUE(cache_manager->AllocateRequestBlocks(hitter, unique, hit_ids, swa_ids, swa_offsets, mamba).OK());
  EXPECT_EQ(hit_ids[0], published);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(hitter), -1);
  EXPECT_EQ(cache_manager->cached_requests_[hitter]->nextn_boundary_block, nullptr);
  cache_manager->DestroyFinishedRequest(hitter);
}

TEST_F(PrefixCacheManagerTest, PrefixMatchStopsBeforeAFullBlockTail) {
  cache_manager->InitializeCachedBlocks();
  std::vector<int> prompt;
  faked_token_generator->GeneratePromptTokens({{std::make_pair(31, static_cast<int>(block_token_num + 4))}}, prompt);
  int64_t producer = 401;
  size_t shared_blocks = 0;
  size_t unique_blocks = 0;
  size_t shared_tokens = 0;
  cache_manager->GetRequestPrefixBlockNumber(producer, prompt, prompt.size(), shared_blocks, unique_blocks,
                                             shared_tokens);
  ASSERT_EQ(shared_blocks, 0u);
  std::vector<int> ids;
  std::vector<int> swa_ids;
  std::vector<size_t> swa_offsets;
  int mamba_block = -1;
  ASSERT_TRUE(
      cache_manager->AllocateRequestBlocks(producer, unique_blocks, ids, swa_ids, swa_offsets, mamba_block).OK());
  bool merged = false;
  ASSERT_TRUE(
      cache_manager->UpdateRequestTokens(producer, prompt, block_token_num, ids, merged, swa_ids, swa_offsets).OK());
  cache_manager->DestroyFinishedRequest(producer);

  std::vector<int> exact(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(block_token_num));
  cache_manager->GetRequestPrefixBlockNumber(402, exact, exact.size(), shared_blocks, unique_blocks, shared_tokens);
  EXPECT_EQ(shared_blocks, 0u);
  cache_manager->DestroyFinishedRequest(402);

  std::vector<int> past = exact;
  past.push_back(prompt[block_token_num]);
  cache_manager->GetRequestPrefixBlockNumber(403, past, past.size(), shared_blocks, unique_blocks, shared_tokens);
  EXPECT_EQ(shared_blocks, 1u);
  EXPECT_EQ(shared_tokens, block_token_num);
  cache_manager->DestroyFinishedRequest(403);
}

TEST_F(PrefixCacheManagerTest, CancelEvictAndReuseDoNotReviveTheSharedPage) {
  auto env = Singleton<Environment>::GetInstance();
  BatchSchedulerConfig saved;
  ASSERT_TRUE(env->GetBatchSchedulerConfig(saved).OK());
  struct RestoreBatchConfig {
    std::shared_ptr<Environment> env;
    BatchSchedulerConfig cfg;
    ~RestoreBatchConfig() { env->SetBatchSchedulerConfig(cfg); }
  } restore{env, saved};
  BatchSchedulerConfig mtp = saved;
  mtp.mtp_step_num = 5;
  env->SetBatchSchedulerConfig(mtp);

  delete cache_manager;
  cache_manager = NewPrefixCacheManager(cache_manager_config, block_allocator_group_);
  cache_manager->InitializeCachedBlocks();

  std::vector<int> prompt;
  faked_token_generator->GeneratePromptTokens({{std::make_pair(41, static_cast<int>(block_token_num + 4))}}, prompt);
  int64_t producer = 501;
  size_t shared_blocks = 0;
  size_t unique_blocks = 0;
  size_t shared_tokens = 0;
  cache_manager->GetRequestPrefixBlockNumber(producer, prompt, prompt.size(), shared_blocks, unique_blocks,
                                             shared_tokens);
  std::vector<int> producer_ids;
  std::vector<int> swa_ids;
  std::vector<size_t> swa_offsets;
  int mamba_block = -1;
  ASSERT_TRUE(
      cache_manager->AllocateRequestBlocks(producer, unique_blocks, producer_ids, swa_ids, swa_offsets, mamba_block)
          .OK());
  bool merged = false;
  ASSERT_TRUE(
      cache_manager->UpdateRequestTokens(producer, prompt, block_token_num, producer_ids, merged, swa_ids, swa_offsets)
          .OK());
  const int published = cache_manager->cached_requests_[producer]->cached_blocks[0]->memory_block_id;
  cache_manager->DestroyFinishedRequest(producer);

  std::vector<int> hit_tokens(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(block_token_num));
  hit_tokens.push_back(1);
  hit_tokens.push_back(2);
  hit_tokens.push_back(3);
  hit_tokens.push_back(4);
  cache_manager->GetRequestPrefixBlockNumber(502, hit_tokens, hit_tokens.size(), shared_blocks, unique_blocks,
                                             shared_tokens);
  ASSERT_EQ(shared_blocks, 1u);
  std::vector<int> hit_ids;
  ASSERT_TRUE(
      cache_manager->AllocateRequestBlocks(502, unique_blocks, hit_ids, swa_ids, swa_offsets, mamba_block).OK());
  const int private_page = hit_ids[0];
  EXPECT_NE(private_page, published);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(502), published);
  cache_manager->DestroyFinishedRequest(502);
  EXPECT_EQ(cache_manager->GetNextnBoundarySrcBlock(502), -1);
  EXPECT_TRUE(TreeHasMemory(cache_manager->root_cached_block_, published));
  EXPECT_FALSE(TreeHasMemory(cache_manager->root_cached_block_, private_page));

  const size_t free_after_cancel = cache_manager->free_cached_blocks_.size();
  ASSERT_GT(free_after_cancel, 0u);
  std::vector<int> reuse_tokens;
  faked_token_generator->GeneratePromptTokens(
      {{std::make_pair(77, static_cast<int>(free_after_cancel * block_token_num))}}, reuse_tokens);
  cache_manager->GetRequestPrefixBlockNumber(503, reuse_tokens, reuse_tokens.size(), shared_blocks, unique_blocks,
                                             shared_tokens);
  ASSERT_EQ(shared_blocks, 0u);
  ASSERT_EQ(unique_blocks, free_after_cancel);
  std::vector<int> reuse_ids;
  ASSERT_TRUE(
      cache_manager->AllocateRequestBlocks(503, unique_blocks, reuse_ids, swa_ids, swa_offsets, mamba_block).OK());
  EXPECT_NE(std::find(reuse_ids.begin(), reuse_ids.end(), private_page), reuse_ids.end());
  EXPECT_EQ(std::find(reuse_ids.begin(), reuse_ids.end(), published), reuse_ids.end());
  cache_manager->DestroyFinishedRequest(503);

  size_t freed = 0;
  ASSERT_TRUE(cache_manager->FreeCachedBlocks(cache_manager->reusable_cached_blocks_.size(), freed));
  EXPECT_GE(freed, 1u);
  EXPECT_FALSE(TreeHasMemory(cache_manager->root_cached_block_, published));

  std::vector<int> fresh;
  faked_token_generator->GeneratePromptTokens({{std::make_pair(88, static_cast<int>(block_token_num + 2))}}, fresh);
  cache_manager->GetRequestPrefixBlockNumber(504, prompt, prompt.size(), shared_blocks, unique_blocks, shared_tokens);
  EXPECT_EQ(shared_blocks, 0u);
  cache_manager->DestroyFinishedRequest(504);
  cache_manager->GetRequestPrefixBlockNumber(505, fresh, fresh.size(), shared_blocks, unique_blocks, shared_tokens);
  ASSERT_EQ(shared_blocks, 0u);
  std::vector<int> fresh_ids;
  ASSERT_TRUE(
      cache_manager->AllocateRequestBlocks(505, unique_blocks, fresh_ids, swa_ids, swa_offsets, mamba_block).OK());
  merged = false;
  ASSERT_TRUE(
      cache_manager->UpdateRequestTokens(505, fresh, block_token_num, fresh_ids, merged, swa_ids, swa_offsets).OK());
  const int republished = cache_manager->cached_requests_[505]->cached_blocks[0]->memory_block_id;
  cache_manager->DestroyFinishedRequest(505);

  cache_manager->GetRequestPrefixBlockNumber(506, prompt, prompt.size(), shared_blocks, unique_blocks, shared_tokens);
  EXPECT_EQ(shared_blocks, 0u);
  cache_manager->DestroyFinishedRequest(506);
  cache_manager->GetRequestPrefixBlockNumber(507, fresh, fresh.size(), shared_blocks, unique_blocks, shared_tokens);
  EXPECT_EQ(shared_blocks, 1u);
  EXPECT_EQ(cache_manager->cached_requests_[507]->cached_blocks[0]->memory_block_id, republished);
  cache_manager->DestroyFinishedRequest(507);
}

namespace {

// Replay 窗口的期望值只由 spec 决定，不由被测实现推导：
//   skip = align_down(hit − sliding_window, block)，hit <= window 时为 0
//   窗口 = [skip, hit) 覆盖的 FA 块下标，连续且严格升序
std::vector<size_t> ExpectedReplayOffsets(size_t hit, size_t window, size_t block) {
  if (block == 0) {
    return {};
  }
  const size_t skip = (hit <= window) ? 0 : ((hit - window) / block) * block;
  std::vector<size_t> offsets;
  for (size_t idx = skip / block; idx < hit / block; ++idx) {
    offsets.push_back(idx);
  }
  return offsets;
}

}  // namespace

// 覆盖 block/window 可变的场景：同一套断言在多块窗口下仍然成立。
class PrefixCacheManagerEncoderReplayMatrixTest : public testing::Test {
 protected:
  void TearDown() override { cache_manager_.reset(); }

  // 用给定 block/window 重建 cache manager；每次调用前必须没有未销毁的 manager。
  void BuildManager(size_t block, size_t window) {
    block_token_num_ = block;
    sliding_window_size_ = window;
    context_ = std::make_shared<Context>();
    memory_allocator_ = std::make_shared<FakedMemoryAllocator>();
    BlockAllocatorCreationFunc creation_fn = [](MemoryLocation location, size_t block_num, size_t block_size, int rank,
                                                std::shared_ptr<MemoryAllocatorInterface> memory_allocator,
                                                std::shared_ptr<Context> context) {
      return std::make_shared<FakedBlockAllocator>(location, block_num, block_size, rank, memory_allocator, context);
    };

    BlockAllocatorGroupConfig fa_config;
    fa_config.devices = {0, 1};
    fa_config.device_block_num = 100;
    fa_config.host_block_num = 100;
    fa_config.block_size = block * 1024 * 1024;
    fa_group_ = std::make_shared<FakedBlockAllocatorGroup>(fa_config, memory_allocator_, context_, creation_fn);

    BlockAllocatorGroupConfig swa_config;
    swa_config.devices = {0};
    swa_config.device_block_num = 50;
    swa_config.host_block_num = 0;
    swa_config.block_size = block * 1024 * 1024;
    swa_group_ = std::make_shared<FakedBlockAllocatorGroup>(swa_config, memory_allocator_, context_, creation_fn);

    CacheManagerConfig config;
    config.block_token_num = block;
    config.tensor_para_size = 2;
    config.enable_prefix_caching = true;
    config.sliding_window_size = window;
    config.enable_swa_encoder_replay = true;
    cache_manager_.reset(NewPrefixCacheManager(config, fa_group_, swa_group_));
    cache_manager_->InitializeCachedBlocks();
  }

  // 建请求并按整段 prompt 预分配 FA，模拟全局 cache hook 的首步分配（不绑 SWA）。
  size_t PreparePreallocatedRequest(int64_t req_id, size_t seq_len, std::vector<int>& fa_ids) {
    const std::vector<int> tokens(seq_len, 1);
    size_t shared_blocks = 0, unique_blocks = 0, shared_tokens = 0;
    EXPECT_TRUE(
        cache_manager_
            ->GetRequestPrefixBlockNumber(req_id, tokens, tokens.size(), shared_blocks, unique_blocks, shared_tokens)
            .OK());
    const size_t step_blocks = cache_manager_->GetRequestStepBlockNumber(req_id, seq_len);
    int mamba_id = -1;
    EXPECT_TRUE(cache_manager_->AllocateRequestBlocksWithoutSwa(req_id, step_blocks, fa_ids, mamba_id).OK());
    return step_blocks;
  }

  // 窗口必须连续升序，且覆盖 [skip, end) 内的最后一个已计算 token。
  void ExpectContiguousWindow(const std::vector<int>& swa_ids, const std::vector<size_t>& offsets,
                              size_t expected_front, size_t last_computed_token) {
    ASSERT_FALSE(offsets.empty());
    EXPECT_EQ(offsets.front(), expected_front);
    EXPECT_EQ(swa_ids.size(), offsets.size());
    for (size_t i = 0; i < offsets.size(); ++i) {
      EXPECT_GE(swa_ids[i], 0);
      if (i > 0) {
        EXPECT_EQ(offsets[i], offsets[i - 1] + 1);
      }
    }
    EXPECT_GE(offsets.back(), last_computed_token / block_token_num_);
  }

  size_t block_token_num_ = 256;
  size_t sliding_window_size_ = 128;
  std::shared_ptr<Context> context_ = nullptr;
  std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> fa_group_ = nullptr;
  std::shared_ptr<BlockAllocatorGroupInterface> swa_group_ = nullptr;
  std::unique_ptr<PrefixCacheManager> cache_manager_ = nullptr;
};

// 命中长度与窗口的关系：命中不足一个 window 时窗口从块 0 开始，命中越长 skip 越靠后。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, BindWindowTableMatchesSpec) {
  BuildManager(256, 128);
  struct Row {
    size_t seq;
    size_t hit;
    std::vector<size_t> offsets;
  };
  const std::vector<Row> rows = {
      {2048, 0, {}},     {2048, 256, {0}},  {2048, 512, {1}},  {2048, 768, {2}},
      {2048, 1024, {3}}, {2048, 1280, {4}}, {2048, 1792, {6}}, {2640, 2560, {9}},
  };
  int64_t req_id = 0;
  for (const Row& row : rows) {
    ++req_id;
    std::vector<int> fa_ids, swa_ids;
    std::vector<size_t> offsets;
    PreparePreallocatedRequest(req_id, row.seq, fa_ids);
    ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, row.hit, swa_ids, offsets).OK());
    EXPECT_EQ(offsets, row.offsets) << "hit=" << row.hit << ", seq=" << row.seq;
    EXPECT_EQ(offsets, ExpectedReplayOffsets(row.hit, sliding_window_size_, block_token_num_));
    if (!offsets.empty()) {
      ExpectContiguousWindow(swa_ids, offsets,
                             ExpectedReplayOffsets(row.hit, sliding_window_size_, block_token_num_).front(),
                             row.hit == 0 ? 0 : row.hit - 1);
    }
    cache_manager_->DestroyFinishedRequest(req_id);
  }
}

// 分块 prefill：每块都要把窗口右端推到该块最后一个 token 所在块，且 skip 端不动。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, ChunkedExtensionCoversEveryComputedToken) {
  BuildManager(256, 128);
  const int64_t req_id = 1;
  const size_t seq_len = 2560;
  const size_t hit = 1024;
  std::vector<int> fa_ids, swa_ids;
  std::vector<size_t> offsets;
  int mamba_id = -1;
  PreparePreallocatedRequest(req_id, seq_len, fa_ids);
  ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, hit, swa_ids, offsets).OK());
  ASSERT_EQ(offsets, (std::vector<size_t>{3}));

  const size_t chunk = 512;
  for (size_t start = hit; start < seq_len; start += chunk) {
    const size_t end = std::min(start + chunk, seq_len);
    // FA 已整段预分配，续块不应再申请新块。
    EXPECT_EQ(cache_manager_->GetRequestStepBlockNumber(req_id, end), 0u);
    ASSERT_TRUE(cache_manager_->ExtendSwaForEncoderReplay(req_id, start, end, 0, swa_ids, offsets).OK());
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_id, 0, fa_ids, swa_ids, offsets, mamba_id).OK());
    ExpectContiguousWindow(swa_ids, offsets, hit / block_token_num_ - 1, end - 1);
  }
  // 最后一块的预留块不会超过已分配的 FA 总数。
  EXPECT_LT(offsets.back(), fa_ids.size());
  cache_manager_->DestroyFinishedRequest(req_id);
}

// prompt 尾部不足一个 block：剩余 token 依然要进窗口，不能因为不满一块被丢掉。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, TailShorterThanOneBlockStillCovered) {
  BuildManager(256, 128);
  struct Row {
    size_t seq;
    size_t hit;
    std::vector<size_t> final_offsets;
  };
  const std::vector<Row> rows = {
      {280, 256, {0, 1}},
      {1064, 1024, {3, 4}},
      {2640, 2560, {9, 10}},
  };
  int64_t req_id = 0;
  for (const Row& row : rows) {
    ++req_id;
    std::vector<int> fa_ids, swa_ids;
    std::vector<size_t> offsets;
    int mamba_id = -1;
    PreparePreallocatedRequest(req_id, row.seq, fa_ids);
    ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, row.hit, swa_ids, offsets).OK());
    ASSERT_TRUE(cache_manager_->ExtendSwaForEncoderReplay(req_id, row.hit, row.seq, 0, swa_ids, offsets).OK());
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_id, 0, fa_ids, swa_ids, offsets, mamba_id).OK());
    EXPECT_EQ(offsets, row.final_offsets) << "seq=" << row.seq << ", hit=" << row.hit;
    ExpectContiguousWindow(swa_ids, offsets,
                           ExpectedReplayOffsets(row.hit, sliding_window_size_, block_token_num_).front(), row.seq - 1);
    cache_manager_->DestroyFinishedRequest(req_id);
  }
}

// extra_kv_tokens（draft/spec）按独立 ceil 预留，与 GetRequestStepBlockNumber 的口径一致。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, ExtensionReservesExtraKvTokens) {
  BuildManager(256, 128);
  const int64_t req_id = 1;
  const size_t seq_len = 2048;
  std::vector<int> fa_ids, swa_ids;
  std::vector<size_t> offsets;
  PreparePreallocatedRequest(req_id, seq_len, fa_ids);
  ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, 1024, swa_ids, offsets).OK());
  ASSERT_EQ(offsets, (std::vector<size_t>{3}));
  // 右端 = ceil(1280 / 256) = 5 覆盖已算 token，再为 256 个额外 token 多预留一块。
  ASSERT_TRUE(cache_manager_->ExtendSwaForEncoderReplay(req_id, 1024, 1280, 256, swa_ids, offsets).OK());
  EXPECT_EQ(offsets, (std::vector<size_t>{3, 4, 5, 6}));
  ExpectContiguousWindow(swa_ids, offsets, 3, 1024 + 255 + 256);
  cache_manager_->DestroyFinishedRequest(req_id);
}

// 命中长度超过已分配 FA 时必须显式失败，不能越界读 cached_blocks。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, BindRejectsHitBeyondAllocatedFa) {
  BuildManager(256, 128);
  const int64_t req_id = 1;
  std::vector<int> fa_ids, swa_ids;
  std::vector<size_t> offsets;
  PreparePreallocatedRequest(req_id, 1024, fa_ids);
  const Status status = cache_manager_->BindSwaForEncoderReplay(req_id, 2048, swa_ids, offsets);
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_TRUE(swa_ids.empty());
  EXPECT_TRUE(offsets.empty());
  cache_manager_->DestroyFinishedRequest(req_id);
}

// 未走预分配（非全局 cache 首步）时 Extend 必须完全不碰出参，避免干扰原路径。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, ExtendNoopWithoutPreallocation) {
  BuildManager(256, 128);
  const int64_t req_id = 1;
  const size_t seq_len = 1024;
  const std::vector<int> tokens(seq_len, 1);
  size_t shared_blocks = 0, unique_blocks = 0, shared_tokens = 0;
  ASSERT_TRUE(
      cache_manager_
          ->GetRequestPrefixBlockNumber(req_id, tokens, tokens.size(), shared_blocks, unique_blocks, shared_tokens)
          .OK());
  std::vector<int> fa_ids, swa_ids;
  std::vector<size_t> offsets;
  int mamba_id = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_id, unique_blocks, fa_ids, swa_ids, offsets, mamba_id).OK());
  const auto before_ids = swa_ids;
  const auto before_offsets = offsets;
  ASSERT_TRUE(cache_manager_->ExtendSwaForEncoderReplay(req_id, 0, seq_len, 0, swa_ids, offsets).OK());
  EXPECT_EQ(swa_ids, before_ids);
  EXPECT_EQ(offsets, before_offsets);
  cache_manager_->DestroyFinishedRequest(req_id);
}

// 重复绑定/重复扩展必须幂等：不能产生重复或非升序的 offsets。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, BindAndExtendAreIdempotent) {
  BuildManager(256, 128);
  const int64_t req_id = 1;
  std::vector<int> fa_ids, swa_ids;
  std::vector<size_t> offsets;
  PreparePreallocatedRequest(req_id, 2560, fa_ids);
  ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, 1024, swa_ids, offsets).OK());
  const auto first_ids = swa_ids;
  const auto first_offsets = offsets;
  ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, 1024, swa_ids, offsets).OK());
  EXPECT_EQ(offsets, first_offsets);
  EXPECT_EQ(swa_ids, first_ids);

  ASSERT_TRUE(cache_manager_->ExtendSwaForEncoderReplay(req_id, 1024, 1536, 0, swa_ids, offsets).OK());
  const auto extended_offsets = offsets;
  ASSERT_TRUE(cache_manager_->ExtendSwaForEncoderReplay(req_id, 1024, 1536, 0, swa_ids, offsets).OK());
  EXPECT_EQ(offsets, extended_offsets);
  ExpectContiguousWindow(swa_ids, offsets, 3, 1535);
  cache_manager_->DestroyFinishedRequest(req_id);
}

// window 跨多个 block 时，V41 的 offsets[0] + i 寻址要求同样成立。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, MultiBlockWindowKeepsContiguousAscendingOffsets) {
  BuildManager(64, 192);
  const int64_t req_id = 1;
  const size_t seq_len = 768;
  const size_t hit = 512;
  std::vector<int> fa_ids, swa_ids;
  std::vector<size_t> offsets;
  PreparePreallocatedRequest(req_id, seq_len, fa_ids);
  ASSERT_TRUE(cache_manager_->BindSwaForEncoderReplay(req_id, hit, swa_ids, offsets).OK());
  EXPECT_EQ(offsets, (std::vector<size_t>{5, 6, 7}));
  EXPECT_EQ(offsets, ExpectedReplayOffsets(hit, sliding_window_size_, block_token_num_));
  ExpectContiguousWindow(swa_ids, offsets, 5, hit - 1);
  // 三个块必须各自持有独立的 SWA 行，不能退化成同一个 id。
  EXPECT_NE(swa_ids[0], swa_ids[1]);
  EXPECT_NE(swa_ids[1], swa_ids[2]);
  cache_manager_->DestroyFinishedRequest(req_id);
}

// 不存在的请求要显式失败，不能静默返回成功让调用方以为绑定完成。
TEST_F(PrefixCacheManagerEncoderReplayMatrixTest, BindRejectsUnknownRequest) {
  BuildManager(256, 128);
  std::vector<int> swa_ids;
  std::vector<size_t> offsets;
  const Status status = cache_manager_->BindSwaForEncoderReplay(9999, 256, swa_ids, offsets);
  EXPECT_EQ(status.GetCode(), RET_RUNTIME_FAILED);
}

class PrefixCacheManagerGdnMtpTest : public PrefixCacheManagerGdnWindow1Test {
 protected:
  void SetUp() override {
    cache_manager_config_.linear_attn_sparse_snapshot_enabled = true;
    cache_manager_config_.enable_non_contiguous_swa_mode = true;
    PrefixCacheManagerGdnWindow1Test::SetUp();
  }
};

TEST_F(PrefixCacheManagerGdnMtpTest, SparseSnapshotPolicyKeepsLegacyWindowWhenDisabled) {
  int64_t req_id = 690;
  for (const bool enabled : {false, true}) {
    cache_manager_->cache_manager_config_.linear_attn_sparse_snapshot_enabled = enabled;
    for (const size_t draft : {size_t{0}, size_t{3}, block_token_num + 1}) {
      SCOPED_TRACE(std::to_string(enabled) + "/draft=" + std::to_string(draft));
      ++req_id;
      const size_t boundary = 2 * block_token_num;
      const std::vector<int> tokens(boundary + 1, static_cast<int>(req_id));
      size_t shared = 0, unique = 0, hit = 0;
      ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(req_id, tokens, tokens.size(), shared, unique, hit).OK());
      const size_t needed = cache_manager_->GetRequestStepBlockNumber(req_id, boundary, draft);
      std::vector<int> fa, swa;
      std::vector<size_t> offsets;
      int mamba = -1;
      ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(req_id, needed, fa, swa, offsets, mamba).OK());
      // The baseline window keeps two slots; the new policy also keeps the logical endpoint before draft slots.
      const std::vector<size_t> expected =
          draft == 0 ? std::vector<size_t>{1, 2}
                     : (draft == 3 ? (enabled ? std::vector<size_t>{1, 2, 3} : std::vector<size_t>{2, 3})
                                   : (enabled ? std::vector<size_t>{1, 2, 3, 4} : std::vector<size_t>{3, 4}));
      EXPECT_EQ(offsets, expected);
      EXPECT_EQ(swa.size(), expected.size());
      cache_manager_->DestroyFinishedRequest(req_id);
    }
  }
}

TEST_F(PrefixCacheManagerGdnMtpTest, MtpReservationKeepsAlignedSnapshotEndpoint) {
  const size_t boundary = 2 * block_token_num;
  const std::vector<int> tokens(boundary + 1, 7);
  size_t shared = 0, unique = 0, shared_tokens = 0;
  ASSERT_TRUE(
      cache_manager_->GetRequestPrefixBlockNumber(701, tokens, tokens.size(), shared, unique, shared_tokens).OK());
  const size_t needed = cache_manager_->GetRequestStepBlockNumber(701, boundary, 3);
  std::vector<int> fa, swa;
  std::vector<size_t> offsets;
  int mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(701, needed, fa, swa, offsets, mamba).OK());
  ASSERT_NE(std::find(offsets.begin(), offsets.end(), 1u), offsets.end());
  bool merged = false;
  ASSERT_TRUE(cache_manager_->UpdateRequestTokens(701, tokens, boundary, fa, merged, swa, offsets).OK());
  cache_manager_->DestroyFinishedRequest(701);
  ASSERT_TRUE(
      cache_manager_->GetRequestPrefixBlockNumber(702, tokens, tokens.size(), shared, unique, shared_tokens).OK());
  EXPECT_EQ(shared_tokens, boundary);
  cache_manager_->DestroyFinishedRequest(702);
}

TEST_F(PrefixCacheManagerGdnMtpTest, BranchCheckpointPreservesOriginalAndDivergingPrefixes) {
  const size_t common = 4 * block_token_num;
  const size_t full = 10 * block_token_num + 1;
  auto make_tokens = [&](int tail) {
    std::vector<int> tokens(full, tail);
    std::fill_n(tokens.begin(), common, 7);
    return tokens;
  };
  auto run = [&](int64_t id, const std::vector<int>& tokens, const std::vector<size_t>& chunk_ends) {
    size_t shared = 0, unique = 0, hit = 0;
    EXPECT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(id, tokens, tokens.size(), shared, unique, hit).OK());
    size_t computed = hit;
    std::vector<int> fa, swa;
    std::vector<size_t> offsets;
    int mamba = -1;
    // Materialize explicit chunks to test cache merging independently of the scheduler's split policy.
    for (const size_t end : chunk_ends) {
      if (end <= computed) continue;
      const size_t needed = cache_manager_->GetRequestStepBlockNumber(id, end, 3);
      EXPECT_TRUE(cache_manager_->AllocateRequestBlocks(id, needed, fa, swa, offsets, mamba).OK());
      bool merged = false;
      EXPECT_TRUE(cache_manager_->UpdateRequestTokens(id, tokens, end, fa, merged, swa, offsets).OK());
      computed = end;
    }
    EXPECT_EQ(computed, tokens.size());
    cache_manager_->DestroyFinishedRequest(id);
    return hit;
  };
  const auto original = make_tokens(11);
  EXPECT_EQ(run(801, original, {full - 1, full}), 0u);
  EXPECT_EQ(run(802, make_tokens(12), {common, full - 1, full}), 0u);
  EXPECT_EQ(run(803, make_tokens(13), {full - 1, full}), common);
  // A new branch must not replace the old branch's FA path or its valid state endpoint.
  EXPECT_EQ(run(804, original, {full - 1, full}), full - 1);
}

TEST_F(PrefixCacheManagerGdnMtpTest, MergedLookaheadBindingDoesNotBecomeAStateCheckpoint) {
  const std::vector<int> tokens(10 * block_token_num + 1, 11);
  auto admit = [&](int64_t id, size_t end, std::vector<int>& fa, std::vector<int>& swa, std::vector<size_t>& offsets) {
    size_t shared = 0, unique = 0, hit = 0;
    ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(id, tokens, tokens.size(), shared, unique, hit).OK());
    ASSERT_EQ(hit, 0u);
    const size_t needed = cache_manager_->GetRequestStepBlockNumber(id, end, 3);
    int mamba = -1;
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(id, needed, fa, swa, offsets, mamba).OK());
  };
  auto update = [&](int64_t id, size_t end, std::vector<int>& fa, std::vector<int>& swa, std::vector<size_t>& offsets) {
    bool merged = false;
    ASSERT_TRUE(cache_manager_->UpdateRequestTokens(id, tokens, end, fa, merged, swa, offsets).OK());
  };
  std::vector<int> first_fa, first_swa, second_fa, second_swa;
  std::vector<size_t> first_offsets, second_offsets;
  admit(901, 8 * block_token_num, first_fa, first_swa, first_offsets);
  admit(902, 10 * block_token_num, second_fa, second_swa, second_offsets);
  update(902, 10 * block_token_num, second_fa, second_swa, second_offsets);
  update(901, 8 * block_token_num, first_fa, first_swa, first_offsets);
  const size_t needed = cache_manager_->GetRequestStepBlockNumber(901, 10 * block_token_num, 3);
  int mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(901, needed, first_fa, first_swa, first_offsets, mamba).OK());
  update(901, 10 * block_token_num, first_fa, first_swa, first_offsets);
  const auto& blocks = cache_manager_->cached_requests_.at(901)->cached_blocks;
  EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(blocks[7]->block_id));
  EXPECT_FALSE(cache_manager_->swa_cache_manager_->IsSWABlockValid(blocks[8]->block_id));
  EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(blocks[9]->block_id));
  cache_manager_->DestroyFinishedRequest(901);
  cache_manager_->DestroyFinishedRequest(902);
}

TEST_F(PrefixCacheManagerGdnMtpTest, DisabledSparsePolicyKeepsLegacyTransferPersistence) {
  cache_manager_->cache_manager_config_.linear_attn_sparse_snapshot_enabled = false;
  const std::vector<int> tokens(10 * block_token_num + 1, 11);
  auto admit = [&](int64_t id, size_t end, std::vector<int>& fa, std::vector<int>& swa, std::vector<size_t>& offsets) {
    size_t shared = 0, unique = 0, hit = 0;
    ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(id, tokens, tokens.size(), shared, unique, hit).OK());
    ASSERT_EQ(hit, 0u);
    const size_t needed = cache_manager_->GetRequestStepBlockNumber(id, end, 3);
    int mamba = -1;
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(id, needed, fa, swa, offsets, mamba).OK());
  };
  auto update = [&](int64_t id, size_t end, std::vector<int>& fa, std::vector<int>& swa, std::vector<size_t>& offsets) {
    bool merged = false;
    ASSERT_TRUE(cache_manager_->UpdateRequestTokens(id, tokens, end, fa, merged, swa, offsets).OK());
  };
  std::vector<int> first_fa, first_swa, second_fa, second_swa;
  std::vector<size_t> first_offsets, second_offsets;
  admit(901, 8 * block_token_num, first_fa, first_swa, first_offsets);
  admit(902, 10 * block_token_num, second_fa, second_swa, second_offsets);
  update(902, 10 * block_token_num, second_fa, second_swa, second_offsets);
  update(901, 8 * block_token_num, first_fa, first_swa, first_offsets);
  const size_t needed = cache_manager_->GetRequestStepBlockNumber(901, 10 * block_token_num, 3);
  int mamba = -1;
  ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(901, needed, first_fa, first_swa, first_offsets, mamba).OK());
  update(901, 10 * block_token_num, first_fa, first_swa, first_offsets);
  const auto& blocks = cache_manager_->cached_requests_.at(901)->cached_blocks;
  // Legacy KDA merging persists the transferred binding, but only the ready endpoint gets the state marker.
  EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(blocks[8]->block_id));
  EXPECT_FALSE(blocks[8]->has_linear_attn_snapshot);
  EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(blocks[9]->block_id));
  cache_manager_->DestroyFinishedRequest(901);
  cache_manager_->DestroyFinishedRequest(902);
}

TEST_F(PrefixCacheManagerGdnMtpTest, FreshCheckpointDoesNotReuseAnUnmaterializedDestination) {
  const std::vector<int> short_tokens(9 * block_token_num + 1, 11);
  const std::vector<int> long_tokens(10 * block_token_num + 1, 11);
  auto admit = [&](int64_t id, const std::vector<int>& tokens) {
    size_t shared = 0, unique = 0, hit = 0;
    ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(id, tokens, tokens.size(), shared, unique, hit).OK());
    ASSERT_EQ(hit, 0u);
  };
  auto step = [&](int64_t id, const std::vector<int>& tokens, size_t end) {
    std::vector<int> fa, swa;
    std::vector<size_t> offsets;
    const size_t needed = cache_manager_->GetRequestStepBlockNumber(id, end, 3);
    int mamba = -1;
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(id, needed, fa, swa, offsets, mamba).OK());
    bool merged = false;
    ASSERT_TRUE(cache_manager_->UpdateRequestTokens(id, tokens, end, fa, merged, swa, offsets).OK());
  };
  admit(911, short_tokens);
  admit(912, long_tokens);
  step(912, long_tokens, 8 * block_token_num);
  step(912, long_tokens, 10 * block_token_num);
  step(911, short_tokens, 8 * block_token_num);
  step(911, short_tokens, 9 * block_token_num);
  size_t shared = 0, unique = 0, hit = 0;
  ASSERT_TRUE(
      cache_manager_->GetRequestPrefixBlockNumber(913, short_tokens, short_tokens.size(), shared, unique, hit).OK());
  EXPECT_EQ(hit, 9 * block_token_num);
  cache_manager_->DestroyFinishedRequest(911);
  cache_manager_->DestroyFinishedRequest(912);
  cache_manager_->DestroyFinishedRequest(913);
}

class PrefixCacheManagerGdnCompletePrefillTest : public PrefixCacheManagerGdnMtpTest {
 protected:
  void SetUp() override {
    cache_manager_config_.linear_attn_prefill_snapshot_enabled = true;
    PrefixCacheManagerGdnMtpTest::SetUp();
  }

  void PublishWholePrefill(int64_t id, const std::vector<int>& tokens, const std::vector<size_t>& checkpoints,
                           size_t missing_snapshot_boundary = 0) {
    size_t shared = 0, unique = 0, hit = 0;
    ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(id, tokens, tokens.size(), shared, unique, hit).OK());
    ASSERT_EQ(hit, 0u);
    auto* request = cache_manager_->cached_requests_.at(id).get();
    EXPECT_EQ(request->prefill_snapshot_boundary, missing_snapshot_boundary);
    const size_t needed = cache_manager_->GetRequestStepBlockNumber(id, tokens.size(), 3);
    ASSERT_EQ(request->prefill_snapshot_blocks, checkpoints);
    std::vector<int> fa, swa;
    std::vector<size_t> offsets;
    int mamba = -1;
    ASSERT_TRUE(cache_manager_->AllocateRequestBlocks(id, needed, fa, swa, offsets, mamba).OK());
    ASSERT_EQ(request->req_state, RequestState::kRunning);
    for (size_t block : checkpoints) {
      EXPECT_NE(std::find(offsets.begin(), offsets.end(), block), offsets.end());
      EXPECT_FALSE(cache_manager_->swa_cache_manager_->IsSWABlockValid(request->cached_blocks.at(block)->block_id));
    }
    // Planning the next step must not erase checkpoints of the still-uncommitted prefill.
    cache_manager_->GetRequestStepBlockNumber(id, tokens.size() + 1, 3);
    ASSERT_EQ(request->prefill_snapshot_blocks, checkpoints);

    bool merged = false;
    ASSERT_TRUE(cache_manager_->UpdateRequestTokens(id, tokens, tokens.size(), fa, merged, swa, offsets).OK());
    EXPECT_TRUE(request->prefill_snapshot_blocks.empty());
    for (size_t block : checkpoints) {
      EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(request->cached_blocks.at(block)->block_id));
    }
    const size_t last_filled = tokens.size() / block_token_num - 1;
    EXPECT_TRUE(cache_manager_->swa_cache_manager_->IsSWABlockValid(request->cached_blocks.at(last_filled)->block_id));
    cache_manager_->DestroyFinishedRequest(id);
  }

  void ExpectPrefixHit(int64_t id, const std::vector<int>& tokens, size_t expected_hit) {
    size_t shared = 0, unique = 0, hit = 0;
    ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(id, tokens, tokens.size(), shared, unique, hit).OK());
    EXPECT_EQ(hit, expected_hit);
    EXPECT_EQ(shared, expected_hit / block_token_num);
    cache_manager_->DestroyFinishedRequest(id);
  }
};

TEST_F(PrefixCacheManagerGdnCompletePrefillTest, AlignedPromptPublishesBothReusableEndpoints) {
  const size_t length = 4 * block_token_num;
  const std::vector<int> tokens(length, 17);
  ASSERT_NO_FATAL_FAILURE(PublishWholePrefill(1001, tokens, {2}));

  // The same prompt still leaves its last block for logits; a longer prompt can reuse all N tokens.
  ASSERT_NO_FATAL_FAILURE(ExpectPrefixHit(1002, tokens, length - block_token_num));
  auto longer = tokens;
  longer.push_back(19);
  ASSERT_NO_FATAL_FAILURE(ExpectPrefixHit(1003, longer, length));
}

TEST_F(PrefixCacheManagerGdnCompletePrefillTest, OneCommitMaterializesTheMissingBranchAndTailCheckpoints) {
  const size_t common = 4 * block_token_num;
  const size_t length = 10 * block_token_num + 1;
  auto make_tokens = [&](int tail) {
    std::vector<int> tokens(length, tail);
    std::fill_n(tokens.begin(), common, 7);
    return tokens;
  };
  const auto original = make_tokens(11);
  const auto branch = make_tokens(12);
  ASSERT_NO_FATAL_FAILURE(PublishWholePrefill(1011, original, {9}));
  // FA pages match at the branch, but its intermediate state has never been published.
  ASSERT_NO_FATAL_FAILURE(PublishWholePrefill(1012, branch, {3, 9}, common));
  ASSERT_NO_FATAL_FAILURE(ExpectPrefixHit(1013, make_tokens(13), common));
  ASSERT_NO_FATAL_FAILURE(ExpectPrefixHit(1014, branch, length - 1));
  ASSERT_NO_FATAL_FAILURE(ExpectPrefixHit(1015, original, length - 1));
}

TEST_F(PrefixCacheManagerGdnCompletePrefillTest, CheckpointCapacityFailureDoesNotAllocateOrPublish) {
  auto* swa_cache = cache_manager_->swa_cache_manager_.get();
  const size_t initial_swa_available = swa_cache->GetAvailableBlockCount();
  ASSERT_GT(initial_swa_available, 3u);
  const int64_t synthetic_holder = 2001;
  std::vector<size_t> held_fa_ids;
  for (size_t i = 0; i < initial_swa_available - 3; ++i) {
    const size_t id = 100000 + i;
    ASSERT_GE(swa_cache->AllocateSWABlock(synthetic_holder, id, id), 0);
    held_fa_ids.push_back(id);
  }
  ASSERT_EQ(swa_cache->GetAvailableBlockCount(), 3u);

  const int64_t id = 2002;
  const std::vector<int> tokens(10 * block_token_num, 23);
  const size_t initial_fa_available = cache_manager_->GetUsableBlockNumber();
  size_t shared = 0, unique = 0, hit = 0;
  ASSERT_TRUE(cache_manager_->GetRequestPrefixBlockNumber(id, tokens, tokens.size(), shared, unique, hit).OK());
  ASSERT_EQ(hit, 0u);
  const size_t needed = cache_manager_->GetRequestStepBlockNumber(id, tokens.size(), 3);
  auto* request = cache_manager_->cached_requests_.at(id).get();
  ASSERT_EQ(request->prefill_snapshot_blocks, (std::vector<size_t>{8}));
  // Three slots cover the ordinary MTP tail; the additional aligned checkpoint needs a fourth.
  std::vector<int> tail_offsets;
  ASSERT_EQ(swa_cache->GetAllocatableSWACache(id, 0, needed, 3, false, tail_offsets), 0);
  ASSERT_EQ(tail_offsets.size(), 3u);
  EXPECT_EQ(std::find(tail_offsets.begin(), tail_offsets.end(), 8), tail_offsets.end());
  std::vector<int> fa, swa;
  std::vector<size_t> offsets;
  int mamba = -1;
  const Status status = cache_manager_->AllocateRequestBlocks(id, needed, fa, swa, offsets, mamba);
  ASSERT_EQ(status.GetCode(), RET_OUT_OF_DEVICE_MEMORY);
  EXPECT_NE(status.GetMessage().find("intermediate prefill checkpoints"), std::string::npos);
  EXPECT_TRUE(fa.empty());
  EXPECT_TRUE(swa.empty());
  EXPECT_TRUE(offsets.empty());
  EXPECT_TRUE(request->cached_blocks.empty());
  EXPECT_EQ(request->req_state, RequestState::kWaiting);
  EXPECT_EQ(cache_manager_->GetUsableBlockNumber(), initial_fa_available);
  EXPECT_EQ(swa_cache->GetAvailableBlockCount(), 3u);
  EXPECT_TRUE(cache_manager_->root_cached_block_->children.empty());
  ASSERT_NO_FATAL_FAILURE(ExpectPrefixHit(2003, tokens, 0));
  cache_manager_->DestroyFinishedRequest(id);
  for (size_t held : held_fa_ids) {
    swa_cache->SetReclaimable(synthetic_holder, held);
    swa_cache->FreeSWABlock(held);
  }
  EXPECT_EQ(swa_cache->GetAvailableBlockCount(), initial_swa_available);
  EXPECT_EQ(cache_manager_->GetUsableBlockNumber(), initial_fa_available);
}
