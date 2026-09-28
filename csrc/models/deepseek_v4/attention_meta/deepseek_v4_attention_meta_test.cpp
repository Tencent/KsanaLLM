/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_builder.h"
#include "runtime/forward_request.h"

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

// T04：c4 overlap 短 suffix 时 start_write_pos 会落到已缓存 FA 末 4 token；host write_plan 必须丢掉。
TEST(CompressorPrefillPlanTest, C4ShortSuffixWritePlanSkipsFaCached) {
  constexpr int kC4Ratio = 4;
  constexpr int kSeqLen = 1027;
  constexpr int kSkip = 768;
  constexpr int kFaCached = 1024;

  auto tokens = std::make_shared<std::vector<int>>(kSeqLen, 1);
  ForwardRequest req;
  req.forwarding_tokens = tokens;
  req.kv_cached_token_num = kSkip;
  req.prefix_cache_len = kSkip;
  req.fa_cached_token_num = kFaCached;

  EXPECT_EQ(req.GetInputIdsLength(), static_cast<size_t>(kSeqLen - kSkip));
  EXPECT_TRUE(ShouldSkipCompressorTailRead(req));

  std::vector<const ForwardRequest*> dp_reqs = {&req};
  std::vector<llm_kernels::nvidia::PrefillPlan> compress_plans;
  std::vector<llm_kernels::nvidia::PrefillPlan> write_plans;
  AppendPrefillPlans(dp_reqs, kC4Ratio, /*is_overlap=*/true, &compress_plans, &write_plans);

  ASSERT_FALSE(write_plans.empty());
  for (const auto& plan : write_plans) {
    EXPECT_GE(plan.position, static_cast<uint32_t>(kFaCached));
  }
  bool compress_covers_replay_window = false;
  for (const auto& plan : compress_plans) {
    if (plan.position >= static_cast<uint32_t>(kSkip) && plan.position < static_cast<uint32_t>(kFaCached)) {
      compress_covers_replay_window = true;
      break;
    }
  }
  EXPECT_TRUE(compress_covers_replay_window);

  req.fa_cached_token_num = 0;
  EXPECT_FALSE(ShouldSkipCompressorTailRead(req));
  compress_plans.clear();
  write_plans.clear();
  AppendPrefillPlans(dp_reqs, kC4Ratio, /*is_overlap=*/true, &compress_plans, &write_plans);
  bool wrote_cached_fa_tail = false;
  for (const auto& plan : write_plans) {
    if (plan.position < static_cast<uint32_t>(kFaCached)) {
      wrote_cached_fa_tail = true;
      break;
    }
  }
  EXPECT_TRUE(wrote_cached_fa_tail);
}

// 混批：fa_cached>0 会切整批 host plan；fa_cached==0 请求的条目必须与单独建 plan 一致。
TEST(CompressorPrefillPlanTest, MixedBatchFaCachedZeroMatchesSoloHostPlan) {
  constexpr int kC4Ratio = 4;
  constexpr int kSeqLen = 1027;
  constexpr int kSkip = 768;
  constexpr int kFaCached = 1024;

  auto replay_tokens = std::make_shared<std::vector<int>>(kSeqLen, 1);
  ForwardRequest replay_req;
  replay_req.forwarding_tokens = replay_tokens;
  replay_req.kv_cached_token_num = kSkip;
  replay_req.prefix_cache_len = kSkip;
  replay_req.fa_cached_token_num = kFaCached;

  auto normal_tokens = std::make_shared<std::vector<int>>(kSeqLen, 2);
  ForwardRequest normal_req;
  normal_req.forwarding_tokens = normal_tokens;
  normal_req.kv_cached_token_num = kSkip;
  normal_req.prefix_cache_len = kSkip;
  normal_req.fa_cached_token_num = 0;

  std::vector<llm_kernels::nvidia::PrefillPlan> solo_compress;
  std::vector<llm_kernels::nvidia::PrefillPlan> solo_write;
  AppendPrefillPlans({&normal_req}, kC4Ratio, /*is_overlap=*/true, &solo_compress, &solo_write);

  std::vector<llm_kernels::nvidia::PrefillPlan> mixed_compress;
  std::vector<llm_kernels::nvidia::PrefillPlan> mixed_write;
  AppendPrefillPlans({&replay_req, &normal_req}, kC4Ratio, /*is_overlap=*/true, &mixed_compress, &mixed_write);

  std::vector<uint32_t> mixed_normal_write_pos;
  for (const auto& plan : mixed_write) {
    if (plan.batch_id == 1) {
      mixed_normal_write_pos.push_back(plan.position);
    }
  }
  std::vector<uint32_t> solo_write_pos;
  for (const auto& plan : solo_write) {
    EXPECT_EQ(plan.batch_id, 0u);
    solo_write_pos.push_back(plan.position);
  }
  EXPECT_EQ(mixed_normal_write_pos, solo_write_pos);

  std::vector<uint32_t> mixed_normal_compress_pos;
  for (const auto& plan : mixed_compress) {
    if (plan.batch_id == 1) {
      mixed_normal_compress_pos.push_back(plan.position);
    }
  }
  std::vector<uint32_t> solo_compress_pos;
  for (const auto& plan : solo_compress) {
    solo_compress_pos.push_back(plan.position);
  }
  EXPECT_EQ(mixed_normal_compress_pos, solo_compress_pos);
}

}  // namespace ksana_llm
