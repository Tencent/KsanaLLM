/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef ENABLE_CUDA
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/gather/gather.h"
#  include "device/nvidia/cuda_utils.h"
#endif
#include "device/device_context.h"
#include "layers/layer_workspace_manager.h"
#include "models/deepseek_v41/deepseek_v41_tail_workspace.h"
#include "test.h"
#include "utils/logger.h"

using namespace ksana_llm;

namespace {

// A fresh prefill request: `len` forwarding tokens, nothing cached, so
// GetInputIdsLength() == len.
ForwardRequest MakePrefillRequest(size_t len) {
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(len, 0);
  req.kv_cached_token_num = 0;
  req.prefix_cache_len = 0;
  return req;
}

ForwardRequest MakeDecodeRequest(size_t cached_tokens, size_t decode_tokens) {
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(cached_tokens + decode_tokens, 0);
  for (size_t i = 0; i < req.forwarding_tokens->size(); ++i) {
    (*req.forwarding_tokens)[i] = static_cast<int>(i + 1);
  }
  req.kv_cached_token_num = cached_tokens;
  req.prefix_cache_len = 0;
  return req;
}

}  // namespace

// The layout uses packed extend rows but absolute request positions for SWA floors.
class DeepSeekV41LateLayerTailTest : public testing::Test {
 protected:
  void SetUp() override { InitLoguru(); }
};

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceSharesOnlyAuditedStreamTopology) {
  RuntimeConfig runtime{};
  PipelineConfig pipeline{};
  runtime.enable_decoder_swa_bounded_replay = true;
#if defined(ENABLE_CUDA) && !defined(HAS_SM120) && !defined(HAS_SM120A)
  EXPECT_TRUE(CanShareV41TailWorkspace(runtime, pipeline));
#else
  EXPECT_FALSE(CanShareV41TailWorkspace(runtime, pipeline));
#endif
  const auto expect_private = [&](const RuntimeConfig& changed) {
    EXPECT_FALSE(CanShareV41TailWorkspace(changed, pipeline));
  };
  for (size_t ParallelismBasicConfig::*field : {&ParallelismBasicConfig::attn_cp_size,
                                               &ParallelismBasicConfig::attn_data_parallel_size,
                                               &ParallelismBasicConfig::expert_world_size}) {
    auto changed = runtime;
    changed.parallel_basic_config.*field = 2;
    expect_private(changed);
  }
  for (bool RuntimeConfig::*flag : {&RuntimeConfig::enable_cuda_graph,
                                    &RuntimeConfig::enable_shared_expert_moe_dispatch_overlap,
                                    &RuntimeConfig::enable_shared_expert_moe_overlap}) {
    auto changed = runtime;
    changed.*flag = true;
    expect_private(changed);
  }
  for (const auto mode : {MoeAllToAllMode::DEEPEP_NORMAL, MoeAllToAllMode::DEEPEP_LOW_LATENCY}) {
    auto changed = runtime;
    changed.moe_all_to_all_mode = mode;
    expect_private(changed);
  }
  auto changed = runtime;
  changed.max_pp_batch_num = 2;
  expect_private(changed);
  changed = runtime;
  changed.enable_decoder_swa_bounded_replay = false;
  expect_private(changed);
  pipeline.world_size = 2;
  EXPECT_FALSE(CanShareV41TailWorkspace(runtime, pipeline));
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceRejectsOverflowingByteGeometry) {
  EXPECT_EQ(V41TailWorkspaceBytes(9216, 40960), 377487360u);
  EXPECT_EQ(V41TailWorkspaceBytes(0, std::numeric_limits<size_t>::max()), 0u);
  EXPECT_EQ(V41TailWorkspaceBytes(std::numeric_limits<size_t>::max(), 0), 0u);
  EXPECT_EQ(V41TailWorkspaceBytes(std::numeric_limits<size_t>::max(), 1), std::numeric_limits<size_t>::max());
  EXPECT_THROW(V41TailWorkspaceBytes(std::numeric_limits<size_t>::max(), 2), std::runtime_error);
}

// Synthetic device addresses exercise host guards without allocating or submitting GPU work.
TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceKeepsLogicalLimitsInsideLargerParent) {
  auto parent = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{256},
                                         reinterpret_cast<void*>(0x100000));
  V41TailWorkspace workspace;
  workspace.Init(8, 16, parent);
  Tensor rows(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 4}, reinterpret_cast<void*>(0x200000));
  EXPECT_EQ(workspace.ValidateGather(rows, 8, 8).compact_bytes, 128u);
  EXPECT_EQ(workspace.ValidateGather(rows, 8, 0).compact_bytes, 0u);
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 9), std::runtime_error);
  rows.shape = {9, 4};
  EXPECT_THROW(workspace.ValidateGather(rows, 9, 1), std::runtime_error);
  rows.shape = {8, 5};
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 1), std::runtime_error);
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 8), std::runtime_error);
  rows.shape = {8, std::numeric_limits<size_t>::max()};
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 1), std::runtime_error);
  rows.shape = {8, 4};
  parent->shape = {127};
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 1), std::runtime_error);
  parent->shape = {256};
  EXPECT_EQ(workspace.ValidateGather(rows, 8, 8).compact_bytes, 128u);
  parent->dtype = TYPE_FP32;
  EXPECT_THROW(workspace.GetTensor(), std::runtime_error);
  parent->dtype = TYPE_UINT8;
  EXPECT_NO_THROW(workspace.ValidateGather(rows, 8, 8));
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceRejectsInvalidInitializationAndPreservesBinding) {
  V41TailWorkspace workspace;
  EXPECT_THROW(workspace.GetTensor(), std::runtime_error);
  EXPECT_THROW(workspace.Init(8, 16, nullptr), std::runtime_error);
  auto parent = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{127},
                                         reinterpret_cast<void*>(0x100000));
  EXPECT_THROW(workspace.Init(8, 16, parent), std::runtime_error);
  parent->shape = {128};
  EXPECT_THROW(workspace.Init(0, 16, parent), std::runtime_error);
  EXPECT_NO_THROW(workspace.Init(8, 16, parent));
  EXPECT_THROW(workspace.Init(8, 16, parent), std::runtime_error);
  EXPECT_EQ(&workspace.GetTensor(), parent.get());
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceRejectsPartialOverlapAndWrappedAddresses) {
  const auto* low = reinterpret_cast<void*>(0x1000);
  const auto* adjacent = reinterpret_cast<void*>(0x1040);
  const auto* inside = reinterpret_cast<void*>(0x1020);
  EXPECT_NO_THROW(V41TailWorkspace::CheckDisjoint(low, 64, adjacent, 64));
  EXPECT_NO_THROW(V41TailWorkspace::CheckDisjoint(adjacent, 64, low, 64));
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(low, 64, inside, 64), std::runtime_error);
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(inside, 64, low, 64), std::runtime_error);
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(low, 64, low, 1), std::runtime_error);
  EXPECT_NO_THROW(V41TailWorkspace::CheckDisjoint(nullptr, 0, low, 64));
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(nullptr, 1, low, 64), std::runtime_error);
  const auto* near_max = reinterpret_cast<void*>(std::numeric_limits<uintptr_t>::max() - 3);
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(near_max, 8, low, 64), std::runtime_error);
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(low, 64, near_max, 8), std::runtime_error);
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceChecksEntireRestoreDestination) {
  auto parent = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{64},
                                         reinterpret_cast<void*>(0x1020));
  V41TailWorkspace workspace;
  workspace.Init(8, 8, parent);
  Tensor rows(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, 2}, reinterpret_cast<void*>(0x2000));
  Tensor full(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 2}, reinterpret_cast<void*>(0x1000));
  EXPECT_THROW(workspace.ValidateRestore(rows, full, 8, 1), std::runtime_error);
  full = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 2}, reinterpret_cast<void*>(0x0fe0));
  EXPECT_NO_THROW(workspace.ValidateRestore(rows, full, 8, 1));
  rows = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, 2}, reinterpret_cast<void*>(0x1024));
  EXPECT_THROW(workspace.ValidateRestore(rows, full, 8, 1), std::runtime_error);
  EXPECT_EQ(full.shape, (std::vector<size_t>{8, 2}));
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceFollowsOwnerBackingReplacement) {
  auto parent = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{128},
                                         reinterpret_cast<void*>(0x100000));
  V41TailWorkspace workspace;
  workspace.Init(8, 16, parent);
  *parent = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {256}, reinterpret_cast<void*>(0x300000));
  EXPECT_EQ(workspace.GetTensor().GetPtr<void>(), reinterpret_cast<void*>(0x300000));
  Tensor old_region(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 4}, reinterpret_cast<void*>(0x100000));
  EXPECT_NO_THROW(workspace.ValidateGather(old_region, 8, 8));
  Tensor new_region(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 4}, reinterpret_cast<void*>(0x300040));
  EXPECT_THROW(workspace.ValidateGather(new_region, 8, 8), std::runtime_error);
}

// A prompt that fits in the window keeps every row and starts at row 0.
TEST_F(DeepSeekV41LateLayerTailTest, ShortPromptKeepsAllRows) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(5)};

  LateLayerTailLayout layout;
  const Status status = BuildLateLayerTailLayout(reqs, 128, layout);
  ASSERT_TRUE(status.OK()) << status.ToString();

  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{5}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{0}));
  EXPECT_EQ(layout.swa_floors, (std::vector<int32_t>{0}));
  EXPECT_EQ(layout.token_indices, (std::vector<int64_t>{0, 1, 2, 3, 4}));
  EXPECT_EQ(layout.total_tail_tokens, 5u);
  EXPECT_FALSE(layout.Empty());
}

// A long prompt keeps only its last window rows; for an uncached prompt tail_starts equals the floor.
TEST_F(DeepSeekV41LateLayerTailTest, LongPromptKeepsSlidingWindowTail) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(300)};

  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());

  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{128}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{172}));
  EXPECT_EQ(layout.swa_floors, (std::vector<int32_t>{172}));
  ASSERT_EQ(layout.token_indices.size(), 128u);
  EXPECT_EQ(layout.total_tail_tokens, 128u);
  // Rows are the tail of the request, and stay absolute (no rebasing to 0).
  EXPECT_EQ(layout.token_indices.front(), 172);
  EXPECT_EQ(layout.token_indices.back(), 299);
}

// Requests are packed back to back, so a request that is fully kept shifts the next one's
// offsets: the tail of a request is absolute within the batch, not within the request.
TEST_F(DeepSeekV41LateLayerTailTest, BatchedRequestsKeepPerRequestTail) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(5), MakePrefillRequest(300)};

  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());

  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{5, 128}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{0, 172}));
  EXPECT_EQ(layout.swa_floors, (std::vector<int32_t>{0, 172}));
  EXPECT_EQ(layout.total_tail_tokens, 133u);
  ASSERT_EQ(layout.token_indices.size(), 133u);
  // First request: all 5 rows.
  EXPECT_EQ(layout.token_indices.front(), 0);
  EXPECT_EQ(layout.token_indices[4], 4);
  // Second request starts at row 5 of the batch; its tail therefore starts at 5 + 172.
  EXPECT_EQ(layout.token_indices[5], 177);
  EXPECT_EQ(layout.token_indices.back(), 5 + 299);
}

TEST_F(DeepSeekV41LateLayerTailTest, CachedPrefixKeepsAbsoluteFloor) {
  auto short_extend = MakePrefillRequest(300);
  short_extend.kv_cached_token_num = 250;
  auto long_extend = MakePrefillRequest(400);
  long_extend.prefix_cache_len = 100;
  std::vector<ForwardRequest> reqs{short_extend, long_extend};

  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{50, 128}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{0, 172}));
  EXPECT_EQ(layout.swa_floors, (std::vector<int32_t>{250, 272}));
  EXPECT_EQ(layout.total_tail_tokens, 178u);
  ASSERT_EQ(layout.token_indices.size(), 178u);
  EXPECT_EQ(layout.token_indices.front(), 0);
  EXPECT_EQ(layout.token_indices[49], 49);
  EXPECT_EQ(layout.token_indices[50], 222);
  EXPECT_EQ(layout.token_indices.back(), 349);
}

TEST_F(DeepSeekV41LateLayerTailTest, MixedLayoutRetainsAllDecodeBucketsAfterFlashTail) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(300), MakePrefillRequest(17)};
  LateLayerTailLayout tail;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, tail).OK());
  LateLayerMixedLayout mixed;
  ASSERT_TRUE(BuildLateLayerMixedLayout(tail, 317, 5, mixed).OK());
  EXPECT_EQ(mixed.tail_flash_tokens, 145u);
  ASSERT_EQ(mixed.token_indices.size(), 150u);
  EXPECT_EQ(mixed.token_indices.front(), 172);
  EXPECT_EQ(mixed.token_indices[144], 316);
  EXPECT_EQ(mixed.token_indices[145], 317);
  EXPECT_EQ(mixed.token_indices.back(), 321);
}

TEST_F(DeepSeekV41LateLayerTailTest, EachChunkKeepsItsOwnTailAndShortLastChunkIsNotPadded) {
  for (auto lengths : {std::pair<size_t, size_t>{256, 0}, {512, 256}, {529, 512}}) {
    auto req = MakePrefillRequest(lengths.first);
    req.kv_cached_token_num = lengths.second;
    req.is_last_prefill_step = lengths.first == 529;
    req.own_logits_row_num = req.is_last_prefill_step ? 1 : 0;
    req.sampling_token_num = req.own_logits_row_num;
    std::vector<ForwardRequest*> reqs{&req};
    LateLayerTailLayout tail;
    ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, tail).OK());
    EXPECT_EQ(tail.tail_lens[0], lengths.first == 529 ? 17 : 128);
    EXPECT_EQ(tail.swa_floors[0], lengths.first == 529 ? 512 : lengths.first - 128);
    EXPECT_TRUE(ValidateLateLayerTailReaders(reqs, tail).OK());
  }
}

TEST_F(DeepSeekV41LateLayerTailTest, ShortChunkMatrixRetainsOnlyActualExtendRows) {
  for (size_t extend : {size_t{1}, size_t{17}, size_t{64}, size_t{127}, size_t{128}, size_t{256}}) {
    auto req = MakePrefillRequest(512 + extend);
    req.prefix_cache_len = 512;
    std::vector<ForwardRequest*> reqs{&req};
    LateLayerTailLayout tail;
    ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, tail).OK());
    const size_t selected = std::min(extend, size_t{128});
    ASSERT_EQ(tail.total_tail_tokens, selected);
    EXPECT_EQ(tail.token_indices.front(), extend - selected);
    EXPECT_EQ(tail.token_indices.back(), extend - 1);
    EXPECT_EQ(tail.swa_floors[0], 512 + extend - selected);
    LateLayerMixedLayout mixed;
    ASSERT_TRUE(BuildLateLayerMixedLayout(tail, extend, 3, mixed).OK());
    EXPECT_EQ(mixed.token_indices.size(), selected + 3);
    EXPECT_EQ(mixed.token_indices[selected], extend);
    EXPECT_EQ(mixed.token_indices.back(), extend + 2);
  }
}

TEST_F(DeepSeekV41LateLayerTailTest, EmptyExtendAndExtremeWindowPreserveLayoutContract) {
  auto empty = MakePrefillRequest(10);
  empty.prefix_cache_len = 10;
  auto active = MakePrefillRequest(5);
  std::vector<ForwardRequest*> reqs{&empty, &active};
  LateLayerTailLayout tail;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, std::numeric_limits<size_t>::max(), tail).OK());
  EXPECT_EQ(tail.tail_lens, (std::vector<int32_t>{0, 5}));
  EXPECT_EQ(tail.swa_floors, (std::vector<int32_t>{10, 0}));
  EXPECT_EQ(tail.token_indices, (std::vector<int64_t>{0, 1, 2, 3, 4}));
  empty.sampling_token_num = empty.own_logits_row_num = 0;
  EXPECT_TRUE(ValidateLateLayerTailReaders(reqs, tail).OK());
  empty.sampling_token_num = empty.own_logits_row_num = 1;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, tail).OK());
  empty.sampling_token_num = empty.own_logits_row_num = 0;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 1, tail).OK());
  EXPECT_EQ(tail.token_indices, (std::vector<int64_t>{4}));
  reqs = {&active, nullptr};
  EXPECT_FALSE(BuildLateLayerTailLayout(reqs, 128, tail).OK());
  EXPECT_TRUE(tail.token_indices.empty());
  EXPECT_TRUE(tail.tail_lens.empty());
  EXPECT_TRUE(tail.tail_starts.empty());
  EXPECT_TRUE(tail.swa_floors.empty());
  EXPECT_EQ(tail.total_tail_tokens, 0u);
}

// A zero window would make every request contribute nothing, which is never a valid request.
TEST_F(DeepSeekV41LateLayerTailTest, ZeroWindowIsRejected) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(5)};

  LateLayerTailLayout layout;
  const Status status = BuildLateLayerTailLayout(reqs, 0, layout);
  EXPECT_FALSE(status.OK());
  EXPECT_TRUE(layout.Empty());
}

// Reusing a layout must not leave the previous batch's rows behind.
TEST_F(DeepSeekV41LateLayerTailTest, RebuildClearsPreviousLayout) {
  LateLayerTailLayout layout;
  std::vector<ForwardRequest> long_reqs{MakePrefillRequest(300)};
  ASSERT_TRUE(BuildLateLayerTailLayout(long_reqs, 128, layout).OK());
  ASSERT_EQ(layout.total_tail_tokens, 128u);

  std::vector<ForwardRequest> short_reqs{MakePrefillRequest(3)};
  ASSERT_TRUE(BuildLateLayerTailLayout(short_reqs, 128, layout).OK());

  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{3}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{0}));
  EXPECT_EQ(layout.swa_floors, (std::vector<int32_t>{0}));
  EXPECT_EQ(layout.token_indices, (std::vector<int64_t>{0, 1, 2}));
  EXPECT_EQ(layout.total_tail_tokens, 3u);
}

TEST_F(DeepSeekV41LateLayerTailTest, MissingTokensRejectsAndClearsLayout) {
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout({MakePrefillRequest(5)}, 128, layout).OK());
  EXPECT_FALSE(BuildLateLayerTailLayout({ForwardRequest{}}, 128, layout).OK());
  EXPECT_TRUE(layout.Empty());
  EXPECT_TRUE(layout.swa_floors.empty());
}

TEST_F(DeepSeekV41LateLayerTailTest, TailChunksRemoveEmptyAndUnselectedQueryChunks) {
  LateLayerTailLayout layout;
  layout.token_indices = {3, 4, 8, 9};
  layout.total_tail_tokens = 4;
  LateLayerTailChunks chunks;
  ASSERT_TRUE(BuildLateLayerTailChunks(layout, {0, 0, 3, 5, 8, 10}, chunks).OK());
  EXPECT_EQ(chunks.token_starts, (std::vector<int32_t>{0, 2, 4}));
  EXPECT_EQ(chunks.source_chunks, (std::vector<size_t>{2, 4}));
  layout.token_indices = {4, 3};
  layout.total_tail_tokens = 2;
  EXPECT_FALSE(BuildLateLayerTailChunks(layout, {0, 10}, chunks).OK());
  layout.token_indices = {10};
  layout.total_tail_tokens = 1;
  EXPECT_FALSE(BuildLateLayerTailChunks(layout, {0, 10}, chunks).OK());
}

TEST_F(DeepSeekV41LateLayerTailTest, TailIndexerPreservesFullCompressedHistoryAndChunkCoordinates) {
  IndexerAttentionMeta full;
  full.total_dp_input_ids_len = 6;
  full.cu_seq_len_end_host = {101, 102, 103, 21, 22, 23};
  full.cu_seq_len_k_start_host = {0, 0, 0, 103, 103, 103};
  full.cu_seq_len_k_end_host = {101, 102, 103, 124, 125, 126};
  full.batch_indices_host = {0, 0, 0, 1, 1, 1};
  full.cu_seq_len_blocks_host = {13, 13, 13, 3, 3, 3};
  full.compressed_seq_len_offset_host = {0, 103, 126};
  full.compressed_seq_len_offset_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {3});
  full.max_compressed_seq_len = 103;
  IndexerSharedAttentionMeta full_shared;
  full_shared.chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {3});
  full_shared.chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {4});
  full_shared.chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2});
  const int32_t starts[] = {0, 0, 6};
  const int32_t ranges[] = {0, 0, 0, 126};
  const int32_t maxima[] = {0, 103};
  std::copy(std::begin(starts), std::end(starts), full_shared.chunk_token_starts_host.GetPtr<int32_t>());
  std::copy(std::begin(ranges), std::end(ranges), full_shared.chunk_kv_token_ranges_host.GetPtr<int32_t>());
  std::copy(std::begin(maxima), std::end(maxima), full_shared.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>());
  LateLayerTailLayout layout;
  layout.token_indices = {1, 2, 5};
  layout.total_tail_tokens = 3;
  IndexerAttentionMeta tail;
  IndexerSharedAttentionMeta tail_shared;
  tail_shared.chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {4});
  tail_shared.chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {6});
  tail_shared.chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {3});
  ASSERT_TRUE(BuildV41TailIndexerHost(full, full_shared, layout, tail, tail_shared).OK());
  EXPECT_EQ(tail.total_dp_input_ids_len, 3u);
  EXPECT_EQ(tail.cu_seq_len_end_host, (std::vector<int>{102, 103, 23}));
  EXPECT_EQ(tail.cu_seq_len_k_start_host, (std::vector<int>{0, 0, 103}));
  EXPECT_EQ(tail.cu_seq_len_k_end_host, (std::vector<int>{102, 103, 126}));
  EXPECT_EQ(tail.batch_indices_host, (std::vector<int>{0, 0, 1}));
  EXPECT_EQ(tail.cu_seq_len_blocks_host, (std::vector<int>{13, 13, 3}));
  EXPECT_EQ(tail.compressed_seq_len_offset_host, full.compressed_seq_len_offset_host);
  EXPECT_EQ(tail.compressed_seq_len_offset_tensor.GetPtr<void>(), full.compressed_seq_len_offset_tensor.GetPtr<void>());
  EXPECT_EQ(tail.max_compressed_seq_len, full.max_compressed_seq_len);
  ASSERT_EQ(tail_shared.chunk_token_starts_host.shape[0], 2u);
  EXPECT_EQ(tail_shared.chunk_token_starts_host.GetPtr<int32_t>()[1], 3);
  EXPECT_EQ(tail_shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[1], 126);
  EXPECT_EQ(full_shared.chunk_token_starts_host.GetPtr<int32_t>()[2], 6);
  full.cu_seq_len_k_end_host[5] = 127;
  tail_shared.chunk_token_starts_host.shape = {4};
  tail_shared.chunk_kv_token_ranges_host.shape = {6};
  tail_shared.chunk_max_compressed_kv_lens_host.shape = {3};
  EXPECT_FALSE(BuildV41TailIndexerHost(full, full_shared, layout, tail, tail_shared).OK());
}

#ifdef ENABLE_CUDA
TEST_F(DeepSeekV41LateLayerTailTest, TailMetadataReusesStorageAndMigratesSourceRows) {
  RuntimeConfig runtime;
  runtime.max_step_token_num = 512;
  runtime.max_batch_size = 2;
  runtime.parallel_basic_config.attn_data_parallel_size = 1;
  runtime.enable_non_contiguous_swa_mode = false;
  DsaConfig dsa;
  dsa.index_topk = 4;
  Dsv41AttnConfig attention;
  attention.candidate_source_layer_id = 20;
  attention.candidate_topk_blocks = 3;
  BaseModelConfig model;
  model.dsa = &dsa;
  model.dsv41_attn = &attention;
  DeepSeekV41SharedAttentionMeta full_shared;
  full_shared.mla.tile_scheduler_metadatas.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                                        std::vector<size_t>{1, 32, 1});
  full_shared.mqa_v41.c1_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
  full_shared.mqa_v41.c2_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
  full_shared.mqa_v41.block_token_num = 256;
  full_shared.layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
  full_shared.dsa.layer_indexer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
  DeepSeekV41TailAttentionMetadata tail;
  tail.Init(runtime, model, full_shared);
  void* indices_backing = tail.token_indices.GetPtr<void>();
  void* rotary_backing = tail.shared->rotary_embedding_pos.GetPtr<void>();
  void* topk_backing = tail.topk_indices.GetPtr<void>();
  Stream h2d;
  Stream compute;
  struct StreamGuard {
    Stream& first;
    Stream& second;
    ~StreamGuard() {
      StreamSynchronize(first);
      StreamSynchronize(second);
      first.Destroy();
      second.Destroy();
    }
  } streams{h2d, compute};
  for (size_t extend : {size_t{300}, size_t{5}, size_t{350}}) {
    auto req = MakePrefillRequest(100 + extend);
    req.prefix_cache_len = 100;
    req.swa_kv_cache_blocks = {7, 8};
    req.swa_kv_cache_block_idx_offsets = {0, 1};
    DeepSeekV41FlashAttentionMeta full;
    full.dp_reqs = {&req};
    full.total_dp_input_ids_len = extend;
    full.block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 2});
    for (int ratio : {1, 2}) {
      auto& indexer = ratio == 1 ? full.c1_indexer : full.c2_indexer;
      auto& shared = ratio == 1 ? full_shared.c1_indexer : full_shared.c2_indexer;
      indexer.total_dp_input_ids_len = extend;
      indexer.max_compressed_seq_len = (100 + extend) / ratio;
      indexer.compressed_seq_len_offset_host = {0, indexer.max_compressed_seq_len};
      indexer.compressed_seq_len_offset_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
      for (size_t t = 0; t < extend; ++t) {
        const int visible = (101 + t) / ratio;
        indexer.cu_seq_len_end_host.push_back(visible);
        indexer.cu_seq_len_k_start_host.push_back(0);
        indexer.cu_seq_len_k_end_host.push_back(visible);
        indexer.batch_indices_host.push_back(0);
        indexer.cu_seq_len_blocks_host.push_back((visible + 7) / 8);
      }
      shared.chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2});
      shared.chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2});
      shared.chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
      shared.chunk_token_starts_host.GetPtr<int32_t>()[0] = 0;
      shared.chunk_token_starts_host.GetPtr<int32_t>()[1] = extend;
      shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[0] = 0;
      shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[1] = indexer.max_compressed_seq_len;
      shared.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>()[0] = indexer.max_compressed_seq_len;
      shared.compress_ratio = ratio;
    }
    auto decode_two = MakePrefillRequest(606);
    decode_two.kv_cached_token_num = 604;
    auto decode_one = MakePrefillRequest(600);
    decode_one.kv_cached_token_num = 599;
    std::vector<std::unique_ptr<PagedAttentionMeta>> pages;
    if (extend != 5) {
      auto two = std::make_unique<DeepSeekV41PagedAttentionMeta>();
      two->q_seq_len = 2;
      two->total_dp_input_ids_len = 2;
      two->dp_reqs = {&decode_two};
      two->mqa_v41.raw_out_loc_host = {31, 32};
      pages.push_back(std::move(two));
      auto one = std::make_unique<DeepSeekV41PagedAttentionMeta>();
      one->q_seq_len = 1;
      one->total_dp_input_ids_len = 1;
      one->dp_reqs = {&decode_one};
      one->mqa_v41.raw_out_loc_host = {51};
      pages.push_back(std::move(one));
    }
    const size_t decoded = pages.empty() ? 0 : 3;
    const Status built = tail.Build(full, full_shared, runtime, h2d, &pages);
    if (!built.OK()) StreamSynchronize(h2d);
    ASSERT_TRUE(built.OK()) << built.ToString();
    ASSERT_TRUE(tail.prepared);
    EXPECT_FALSE(tail.source_rows_ready);
    EXPECT_EQ(tail.token_indices.GetPtr<void>(), indices_backing);
    EXPECT_EQ(tail.shared->rotary_embedding_pos.GetPtr<void>(), rotary_backing);
    EXPECT_EQ(tail.topk_indices.GetPtr<void>(), topk_backing);
    auto& tail_flash = static_cast<DeepSeekV41FlashAttentionMeta&>(*tail.flash);
    EXPECT_EQ(tail_flash.block_table.GetPtr<void>(), full.block_table.GetPtr<void>());
    EXPECT_EQ(tail.shared->layer_kv_cache_ptr.GetPtr<void>(), full_shared.layer_kv_cache_ptr.GetPtr<void>());
    EXPECT_EQ(tail_flash.c2_indexer.compressed_seq_len_offset_tensor.GetPtr<void>(),
              full.c2_indexer.compressed_seq_len_offset_tensor.GetPtr<void>());
    EXPECT_EQ(tail.full_tokens, extend + decoded);
    EXPECT_EQ(tail.shared->c1_indexer.dp_decode_tokens, decoded);
    EXPECT_EQ(tail.input_ids.shape[0], tail.layout.total_tail_tokens + decoded);
    EXPECT_EQ(tail_flash.rotary_embedding_pos.shape[0], tail.layout.total_tail_tokens);
    if (decoded) {
      EXPECT_EQ(tail.raw_out_loc_host[tail.layout.total_tail_tokens], 31);
      EXPECT_EQ(tail.raw_out_loc_host.back(), 51);
    }
    Tensor full_topk(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {extend + decoded, 4});
    full_shared.dsa.hierarchical_candidate_blocks =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {extend + decoded, 3});
    std::vector<int32_t> source_topk((extend + decoded) * 4);
    std::vector<int32_t> source_candidates((extend + decoded) * 3);
    for (size_t i = 0; i < source_topk.size(); ++i) source_topk[i] = static_cast<int32_t>(i);
    for (size_t i = 0; i < source_candidates.size(); ++i) source_candidates[i] = static_cast<int32_t>(1000 + i);
    MemcpyAsync(full_topk.GetPtr<void>(), source_topk.data(), full_topk.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                compute);
    MemcpyAsync(full_shared.dsa.hierarchical_candidate_blocks.GetPtr<void>(), source_candidates.data(),
                source_candidates.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, compute);
    const Status migrated = tail.GatherSourceRows(full_topk, full_shared, compute);
    StreamSynchronize(compute);
    ASSERT_TRUE(migrated.OK()) << migrated.ToString();
    EXPECT_TRUE(tail.source_rows_ready);
    std::vector<int32_t> result_topk(tail.mixed_layout.token_indices.size() * 4);
    std::vector<int32_t> result_candidates(tail.mixed_layout.token_indices.size() * 3);
    MemcpyAsync(result_topk.data(), tail.topk_indices.GetPtr<void>(), result_topk.size() * sizeof(int32_t),
                MEMCPY_DEVICE_TO_HOST, compute);
    MemcpyAsync(result_candidates.data(), tail.shared->dsa.hierarchical_candidate_blocks.GetPtr<void>(),
                result_candidates.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST, compute);
    StreamSynchronize(compute);
    for (size_t row = 0; row < tail.mixed_layout.token_indices.size(); ++row) {
      for (size_t column = 0; column < 4; ++column) {
        EXPECT_EQ(result_topk[row * 4 + column], source_topk[tail.mixed_layout.token_indices[row] * 4 + column]);
      }
      for (size_t column = 0; column < 3; ++column) {
        EXPECT_EQ(result_candidates[row * 3 + column],
                  source_candidates[tail.mixed_layout.token_indices[row] * 3 + column]);
      }
    }
    EXPECT_EQ(full.c1_indexer.total_dp_input_ids_len, extend);
  }
  tail.Reset();
  EXPECT_FALSE(tail.prepared);
  EXPECT_FALSE(tail.source_rows_ready);
  Tensor stale_topk(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 4});
  EXPECT_FALSE(tail.GatherSourceRows(stale_topk, full_shared, compute).OK());
}

// The trunk row map spans every attention-DP group, while each group's attention tail stays
// local. Under ADP the node-wide request list is passed to Build(), so it must (a) accept that
// list, (b) pad trailing empty groups, (c) let a group with no prefill rows join the global map,
// and (d) reject out-of-order and oversized global layouts.
TEST_F(DeepSeekV41LateLayerTailTest, GlobalTrunkLayoutAcrossAttentionDpGroups) {
  RuntimeConfig runtime;
  runtime.max_step_token_num = 512;
  runtime.max_batch_size = 4;
  runtime.parallel_basic_config.tensor_parallel_size = 4;
  runtime.parallel_basic_config.attn_data_parallel_size = 4;
  runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
  runtime.enable_non_contiguous_swa_mode = false;
  DsaConfig dsa;
  dsa.index_topk = 4;
  Dsv41AttnConfig attention;
  BaseModelConfig model;
  model.dsa = &dsa;
  model.dsv41_attn = &attention;
  DeepSeekV41SharedAttentionMeta full_shared;
  full_shared.mla.tile_scheduler_metadatas.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                                        std::vector<size_t>{1, 32, 1});
  full_shared.mqa_v41.c1_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
  full_shared.mqa_v41.c2_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
  full_shared.mqa_v41.block_token_num = 256;
  DeepSeekV41TailAttentionMetadata tail;
  tail.Init(runtime, model, full_shared);
  Stream h2d;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{h2d};

  // Two groups have prefill rows and the other two are empty. The local group has no prefill
  // rows, so this also exercises the decode-only group that still publishes the global trunk rows.
  std::vector<ForwardRequest> all_reqs;
  all_reqs.push_back(MakePrefillRequest(5));
  all_reqs.back().attn_dp_group_id = 0;
  all_reqs.push_back(MakePrefillRequest(6));
  all_reqs.back().attn_dp_group_id = 1;
  DeepSeekV41FlashAttentionMeta empty_flash;
  const Status built = tail.Build(empty_flash, full_shared, runtime, h2d, nullptr, &all_reqs);
  ASSERT_TRUE(built.OK()) << built.ToString();
  EXPECT_TRUE(tail.prepared);
  EXPECT_EQ(tail.local_full_tokens, 0u);
  EXPECT_EQ(tail.full_tokens, 11u);
  EXPECT_EQ(tail.trunk_tail_tokens, 11u);
  EXPECT_EQ(tail.trunk_group_offsets, (std::vector<int32_t>{0, 5, 11, 11}));
  EXPECT_EQ(tail.trunk_token_indices.shape[0], 11u);
  EXPECT_EQ(tail.input_ids.shape[0], 11u);

  // A request from an earlier group after a later one violates the packed group order.
  std::vector<ForwardRequest> out_of_order;
  out_of_order.push_back(MakePrefillRequest(5));
  out_of_order.back().attn_dp_group_id = 1;
  out_of_order.push_back(MakePrefillRequest(6));
  out_of_order.back().attn_dp_group_id = 0;
  EXPECT_FALSE(tail.Build(empty_flash, full_shared, runtime, h2d, nullptr, &out_of_order).OK());

  // The global map must fit the independent tail capacity: five 200-token prompts keep
  // 5 * min(200, 128) = 640 rows, which exceeds the 512-row capacity.
  std::vector<ForwardRequest> oversized;
  for (uint32_t group_id : {0u, 1u, 2u, 3u, 3u}) {
    oversized.push_back(MakePrefillRequest(200));
    oversized.back().attn_dp_group_id = group_id;
  }
  EXPECT_FALSE(tail.Build(empty_flash, full_shared, runtime, h2d, nullptr, &oversized).OK());

  // Missing node-wide all_reqs under ADP must fail loudly instead of silently degrading to 1 group.
  EXPECT_FALSE(tail.Build(empty_flash, full_shared, runtime, h2d, nullptr, nullptr).OK());

  // (a) Decode before flash within the same DP group must be rejected rather than misaligning trunk rows.
  std::vector<ForwardRequest> decode_before_flash;
  decode_before_flash.push_back(MakeDecodeRequest(16, 1));
  decode_before_flash.back().attn_dp_group_id = 0;
  decode_before_flash.push_back(MakePrefillRequest(5));
  decode_before_flash.back().attn_dp_group_id = 0;
  EXPECT_FALSE(tail.Build(empty_flash, full_shared, runtime, h2d, nullptr, &decode_before_flash).OK());

  // (b) Batch-wide invalid mode (non-contiguous SWA) must reject decode-only DP groups too,
  // avoiding a desync where flash groups reject while decode-only groups set prepared=true.
  RuntimeConfig non_contig_runtime = runtime;
  non_contig_runtime.enable_non_contiguous_swa_mode = true;
  EXPECT_FALSE(tail.Build(empty_flash, full_shared, non_contig_runtime, h2d, nullptr, &all_reqs).OK());
  EXPECT_FALSE(tail.prepared);

  // (c) Mixed flash + decode across groups with distinct window truncation lengths:
  // group 0: flash(200 -> tail 128 at [72, 200)) + two decode(1) requests at [200, 202)
  // group 1: flash(5   -> tail 5   at [202, 207)) + decode(1) at [207, 208)
  std::vector<ForwardRequest> mixed_reqs;
  mixed_reqs.push_back(MakePrefillRequest(200));
  mixed_reqs.back().attn_dp_group_id = 0;
  mixed_reqs.push_back(MakeDecodeRequest(32, 1));
  mixed_reqs.back().attn_dp_group_id = 0;
  mixed_reqs.push_back(MakeDecodeRequest(48, 1));
  mixed_reqs.back().attn_dp_group_id = 0;
  mixed_reqs.push_back(MakePrefillRequest(5));
  mixed_reqs.back().attn_dp_group_id = 1;
  mixed_reqs.push_back(MakeDecodeRequest(64, 1));
  mixed_reqs.back().attn_dp_group_id = 1;
  ASSERT_EQ(mixed_reqs[1].GetType(), ForwardRequestType::kPage);
  ASSERT_EQ(mixed_reqs[2].GetType(), ForwardRequestType::kPage);
  ASSERT_EQ(mixed_reqs[4].GetType(), ForwardRequestType::kPage);
  const Status mixed_built = tail.Build(empty_flash, full_shared, runtime, h2d, nullptr, &mixed_reqs);
  ASSERT_TRUE(mixed_built.OK()) << mixed_built.ToString();
  EXPECT_EQ(tail.full_tokens, 208u);
  EXPECT_EQ(tail.trunk_tail_tokens, 136u);
  EXPECT_EQ(tail.trunk_token_starts, (std::vector<int32_t>{72, 200, 201, 202, 207}));
  EXPECT_EQ(tail.trunk_tail_lens, (std::vector<int32_t>{128, 1, 1, 5, 1}));
  EXPECT_EQ(tail.trunk_group_offsets, (std::vector<int32_t>{0, 130, 136, 136}));
}

TEST_F(DeepSeekV41LateLayerTailTest, SharedTailWorkspaceMatchesPrivateRowsAfterGrowthAndOverwrite) {
  constexpr size_t full_tokens = 12;
  constexpr size_t max_row_bytes = 4 * 5120 * sizeof(uint16_t);
  constexpr size_t logical_bytes = full_tokens * max_row_bytes;
  constexpr size_t guard_bytes = 256;
  int rank = -1;
  GetDevice(&rank);
  LayerWorkspaceManager manager(rank);
  V41TailWorkspace shared_workspace;
  shared_workspace.Init(full_tokens, max_row_bytes, manager.GetWorkspace(logical_bytes));
  const Tensor* const owner_object = &shared_workspace.GetTensor();
  const size_t original_bytes = shared_workspace.GetTensor().GetTotalBytes();
  const size_t requested_bytes = original_bytes + logical_bytes + guard_bytes;
  manager.GetWorkspace(requested_bytes);
  EXPECT_EQ(&shared_workspace.GetTensor(), owner_object);
  EXPECT_GE(shared_workspace.GetTensor().GetTotalBytes(), requested_bytes);
  EXPECT_GT(shared_workspace.GetTensor().GetTotalBytes(), original_bytes);
  V41TailWorkspace private_workspace;
  private_workspace.Init(full_tokens, max_row_bytes,
                         std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                                  std::vector<size_t>{logical_bytes}));
  Tensor indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {full_tokens});
  Stream compute;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{compute};
  const std::vector<uint8_t> canary(guard_bytes, 0xd7);
  for (const auto& geometry : std::vector<std::pair<DataType, size_t>>{
           {TYPE_BF16, 4 * 5120}, {TYPE_BF16, 3 * 5120}, {TYPE_FP32, 4}}) {
    SCOPED_TRACE(geometry.second);
    const size_t row_bytes = geometry.second * GetTypeSize(geometry.first);
    Tensor shared_rows(MemoryLocation::LOCATION_DEVICE, geometry.first, {full_tokens, geometry.second});
    Tensor private_rows(MemoryLocation::LOCATION_DEVICE, geometry.first, {full_tokens, geometry.second});
    const Tensor shared_full = shared_rows;
    const Tensor private_full = private_rows;
    for (int step = 0; step < 4; ++step) {
      SCOPED_TRACE(step);
      DeepSeekV41TailAttentionMetadata tail;
      tail.full_tokens = full_tokens;
      tail.mixed_layout.full_flash_tokens = 10;
      tail.mixed_layout.decode_tokens = 2;
      if (step == 1) {
        for (int i = 0; i < 10; ++i) tail.layout.token_indices.push_back(i);
        tail.layout.tail_lens = {10};
      } else if (step != 2) {
        tail.layout.token_indices = {2, 3, 7, 8, 9};
        tail.layout.tail_lens = {2, 3};
      }
      tail.layout.total_tail_tokens = tail.layout.token_indices.size();
      tail.mixed_layout.token_indices = tail.layout.token_indices;
      tail.mixed_layout.token_indices.insert(tail.mixed_layout.token_indices.end(), {10, 11});
      const size_t compact_tokens = tail.mixed_layout.token_indices.size();
      tail.trunk_tail_tokens = compact_tokens;
      tail.trunk_tail_lens = tail.layout.tail_lens;
      tail.trunk_tail_lens.push_back(2);
      tail.trunk_token_starts = step == 1 ? std::vector<int32_t>{0, 10}
                                        : (step == 2 ? std::vector<int32_t>{10} : std::vector<int32_t>{2, 7, 10});
      const std::vector<int> row_indices(tail.mixed_layout.token_indices.begin(),
                                         tail.mixed_layout.token_indices.end());
      std::vector<uint8_t> input(full_tokens * row_bytes);
      for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<uint8_t>((i * 17 + step * 31) % 251 + 1);
      std::vector<uint8_t> expected(input.size(), 0);
      for (int row : row_indices) {
        std::copy_n(input.begin() + row * row_bytes, row_bytes, expected.begin() + row * row_bytes);
      }
      MemcpyAsync(indices.GetPtr<void>(), row_indices.data(), row_indices.size() * sizeof(int), MEMCPY_HOST_TO_DEVICE,
                  compute);
      MemcpyAsync(shared_workspace.GetTensor().GetPtr<uint8_t>() + logical_bytes, canary.data(), guard_bytes,
                  MEMCPY_HOST_TO_DEVICE, compute);
      for (auto pair : {std::make_pair(&shared_rows, &shared_workspace),
                        std::make_pair(&private_rows, &private_workspace)}) {
        Tensor& rows = *pair.first;
        V41TailWorkspace& workspace = *pair.second;
        MemcpyAsync(rows.GetPtr<void>(), input.data(), input.size(), MEMCPY_HOST_TO_DEVICE, compute);
        const auto usage = workspace.ValidateGather(rows, full_tokens, compact_tokens);
        CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::GatherFirstDim(rows.GetPtr<void>(), indices.GetPtr<int>(),
                                                                 compact_tokens, usage.row_bytes,
                                                                 workspace.GetTensor().GetPtr<void>(), compute.Get()));
        MemcpyAsync(rows.GetPtr<void>(), workspace.GetTensor().GetPtr<void>(), usage.compact_bytes,
                    MEMCPY_DEVICE_TO_DEVICE, compute);
        rows.shape[0] = compact_tokens;
        // Intervening layers may replace every scratch byte after copy-back has consumed it.
        MemsetAsync(workspace.GetTensor().GetPtr<void>(), 0xa5, logical_bytes, compute);
        const Tensor& full = pair.first == &shared_rows ? shared_full : private_full;
        workspace.ValidateRestore(rows, full, full_tokens, compact_tokens);
        tail.RestoreRows(rows, full, workspace.GetTensor(), compute);
      }
      std::vector<uint8_t> shared_result(input.size()), private_result(input.size()), guard(guard_bytes);
      MemcpyAsync(shared_result.data(), shared_rows.GetPtr<void>(), shared_result.size(), MEMCPY_DEVICE_TO_HOST,
                  compute);
      MemcpyAsync(private_result.data(), private_rows.GetPtr<void>(), private_result.size(), MEMCPY_DEVICE_TO_HOST,
                  compute);
      MemcpyAsync(guard.data(), shared_workspace.GetTensor().GetPtr<uint8_t>() + logical_bytes, guard_bytes,
                  MEMCPY_DEVICE_TO_HOST, compute);
      StreamSynchronize(compute);
      EXPECT_EQ(shared_result, expected);
      EXPECT_EQ(private_result, expected);
      EXPECT_EQ(guard, canary);
      EXPECT_EQ(shared_rows.GetPtr<void>(), shared_full.GetPtr<void>());
      EXPECT_EQ(shared_rows.shape, shared_full.shape);
    }
  }
}

TEST_F(DeepSeekV41LateLayerTailTest, RestoreRowsPreservesOwningBufferAndPackedOutputPositions) {
  DeepSeekV41TailAttentionMetadata tail;
  tail.layout.token_indices = {2, 3, 7, 8, 9};
  tail.layout.tail_lens = {2, 3};
  tail.layout.total_tail_tokens = 5;
  tail.mixed_layout.full_flash_tokens = 10;
  tail.mixed_layout.decode_tokens = 2;
  tail.trunk_token_starts = {2, 7, 10};
  tail.trunk_tail_lens = {2, 3, 2};
  tail.trunk_tail_tokens = 7;
  tail.full_tokens = 12;
  Tensor rows(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {12, 2});
  Tensor workspace(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {7 * 2 * sizeof(float)});
  Tensor full = rows;
  void* original = rows.GetPtr<void>();
  Stream compute;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{compute};
  for (int step = 0; step < 2; ++step) {
    rows.shape = {7, 2};
    std::vector<float> compact(14);
    for (size_t i = 0; i < compact.size(); ++i) compact[i] = static_cast<float>(step * 100 + i + 1);
    MemcpyAsync(rows.GetPtr<void>(), compact.data(), compact.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE, compute);
    tail.RestoreRows(rows, full, workspace, compute);
    std::vector<float> restored(24);
    MemcpyAsync(restored.data(), rows.GetPtr<void>(), restored.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST, compute);
    StreamSynchronize(compute);
    EXPECT_EQ(rows.GetPtr<void>(), original);
    EXPECT_EQ(rows.shape, (std::vector<size_t>{12, 2}));
    std::vector<float> expected(24, 0);
    std::copy(compact.begin() + 10, compact.end(), expected.begin() + 20);
    for (size_t t = 0; t < tail.layout.token_indices.size(); ++t) {
      for (size_t column = 0; column < 2; ++column) {
        expected[tail.layout.token_indices[t] * 2 + column] = compact[t * 2 + column];
      }
    }
    EXPECT_EQ(restored, expected);
  }
}
#endif

#ifdef ENABLE_KUNLUN
TEST_F(DeepSeekV41LateLayerTailTest, Bf16RestoreUsesExactBytesAndPreservesAllBits) {
  DeepSeekV41TailAttentionMetadata tail;
  tail.layout.token_indices = {2, 3, 7, 8, 9};
  tail.layout.tail_lens = {2, 3};
  tail.layout.total_tail_tokens = 5;
  tail.mixed_layout.full_flash_tokens = 10;
  tail.mixed_layout.decode_tokens = 2;
  Tensor rows(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {12, 8});
  Tensor full = rows;
  const size_t bytes = 7 * 8 * sizeof(uint16_t);
  Tensor workspace(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {bytes + 32});
  Context context;
  context.device = std::make_shared<DeviceContext>(1);
  Stream stream;
  struct Cleanup {
    Stream& stream;
    ~Cleanup() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } cleanup{stream};
  std::vector<uint16_t> compact(7 * 8);
  for (size_t i = 0; i < compact.size(); ++i) compact[i] = static_cast<uint16_t>(i * 1171);
  std::vector<uint8_t> guard(bytes + 32, 0xa7);
  MemcpyAsync(workspace.GetPtr<void>(), guard.data(), guard.size(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(rows.GetPtr<void>(), compact.data(), bytes, MEMCPY_HOST_TO_DEVICE, stream);
  rows.shape = {7, 8};
  tail.RestoreRows(rows, full, workspace, stream, &context);
  std::vector<uint16_t> actual(12 * 8), expected(12 * 8, 0);
  std::copy(compact.begin() + 5 * 8, compact.end(), expected.begin() + 10 * 8);
  for (size_t i = 0; i < 5; ++i) {
    std::copy_n(compact.begin() + i * 8, 8, expected.begin() + tail.layout.token_indices[i] * 8);
  }
  MemcpyAsync(actual.data(), rows.GetPtr<void>(), actual.size() * 2, MEMCPY_DEVICE_TO_HOST, stream);
  MemcpyAsync(guard.data(), workspace.GetPtr<void>(), guard.size(), MEMCPY_DEVICE_TO_HOST, stream);
  StreamSynchronize(stream);
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(rows.GetPtr<void>(), full.GetPtr<void>());
  EXPECT_TRUE(std::all_of(guard.begin() + bytes, guard.end(), [](uint8_t byte) { return byte == 0xa7; }));
  context.device->ext->GetXpuKernelContext(nullptr);
}
#endif

// No requests is a no-op, not a failure: a step can legitimately have no prefill batch.
TEST_F(DeepSeekV41LateLayerTailTest, EmptyBatchProducesEmptyLayout) {
  std::vector<ForwardRequest> reqs;

  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  EXPECT_TRUE(layout.Empty());
  EXPECT_EQ(layout.total_tail_tokens, 0u);
}
