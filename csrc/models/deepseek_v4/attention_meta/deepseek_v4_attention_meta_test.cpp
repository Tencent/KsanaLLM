/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"

#include <cstdint>
#include <stdexcept>

#include "gtest/gtest.h"

namespace ksana_llm {

// Unit tests for MqaSharedAttentionMeta::ResolveSwaBasePointers.
// The meta struct is constructed bare (Init() is not called): the three pointer tables are
// HOST INT64 tensors pre-filled with fake per-layer offsets, mirroring exactly what Init()
// writes before the SWA device pool exists.
class MqaSharedAttentionMetaTest : public testing::Test {
 protected:
  static constexpr int kLayers = 3;
  static constexpr int64_t kSwaBlockSize = 6971392;
  static constexpr int64_t kPoolBlockNum = 4308;

  MqaSharedAttentionMeta meta_;

  void SetUp() override {
    meta_.layer_num_on_node = kLayers;
    meta_.swa_block_size = kSwaBlockSize;
    meta_.attn_dp_group_id = 1;
    meta_.attn_dp_rank_id = 0;

    meta_.layer_swa_kv_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2ul + kLayers});
    meta_.layer_tail_attn_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1ul + kLayers});
    meta_.layer_tail_indexer_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1ul + kLayers});

    // Slot 1 holds swa_block_size (written by Init; Resolve must leave it unchanged).
    *(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>() + 1) = kSwaBlockSize;

    // Fake per-layer offsets, distinct across the three tables so a table mix-up fails loudly.
    for (int i = 0; i < kLayers; ++i) {
      *(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<size_t>() + 2 + i) = 1000 * (i + 1);
      *(meta_.layer_tail_attn_cache_ptr_tensor.GetPtr<size_t>() + 1 + i) = 100 * (i + 1);
      *(meta_.layer_tail_indexer_cache_ptr_tensor.GetPtr<size_t>() + 1 + i) = 10 * (i + 1);
    }
  }
};

TEST_F(MqaSharedAttentionMetaTest, ConvertsOffsetsToAbsolutePointers) {
  const auto pool_base = reinterpret_cast<void*>(static_cast<uintptr_t>(0x7000000000));
  EXPECT_TRUE(meta_.ResolveSwaBasePointers(pool_base, kPoolBlockNum).OK());
  EXPECT_TRUE(meta_.layer_kv_cache_ptr_initialized);

  // Slot 0 of all three tables = pool_block_num; swa slot 1 (block size) untouched.
  EXPECT_EQ(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[0], kPoolBlockNum);
  EXPECT_EQ(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[1], kSwaBlockSize);
  EXPECT_EQ(meta_.layer_tail_attn_cache_ptr_tensor.GetPtr<int64_t>()[0], kPoolBlockNum);
  EXPECT_EQ(meta_.layer_tail_indexer_cache_ptr_tensor.GetPtr<int64_t>()[0], kPoolBlockNum);

  const auto base = static_cast<const uint8_t*>(pool_base);
  for (int i = 0; i < kLayers; ++i) {
    EXPECT_EQ(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<void*>()[2 + i], base + 1000 * (i + 1));
    EXPECT_EQ(meta_.layer_tail_attn_cache_ptr_tensor.GetPtr<void*>()[1 + i], base + 100 * (i + 1));
    EXPECT_EQ(meta_.layer_tail_indexer_cache_ptr_tensor.GetPtr<void*>()[1 + i], base + 10 * (i + 1));
  }
}

TEST_F(MqaSharedAttentionMetaTest, NoMqaLayersIsNoOp) {
  MqaSharedAttentionMeta empty_meta;  // layer_num_on_node == 0
  EXPECT_TRUE(empty_meta.ResolveSwaBasePointers(nullptr, 0).OK());
  EXPECT_FALSE(empty_meta.layer_kv_cache_ptr_initialized);
}

TEST_F(MqaSharedAttentionMetaTest, NullPoolBaseThrows) {
  EXPECT_THROW(meta_.ResolveSwaBasePointers(nullptr, kPoolBlockNum), std::runtime_error);
  EXPECT_FALSE(meta_.layer_kv_cache_ptr_initialized);
}

TEST_F(MqaSharedAttentionMetaTest, InvalidPoolBlockNumThrows) {
  const auto pool_base = reinterpret_cast<void*>(static_cast<uintptr_t>(0x7000000000));
  EXPECT_THROW(meta_.ResolveSwaBasePointers(pool_base, 0), std::runtime_error);
  EXPECT_THROW(meta_.ResolveSwaBasePointers(pool_base, -1), std::runtime_error);
  EXPECT_FALSE(meta_.layer_kv_cache_ptr_initialized);
}

}  // namespace ksana_llm
