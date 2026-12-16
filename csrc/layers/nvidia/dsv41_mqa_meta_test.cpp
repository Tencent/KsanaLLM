/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "layers/nvidia/dsv41_mqa_meta.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#include "device/device_context.h"
#include "tests/batch_meta_test_helper.h"

using namespace ksana_llm;

namespace {

constexpr int kBlockTokenNum = 256;

void ExpectEmptyTensor(const Tensor& tensor) { EXPECT_EQ(tensor.GetElementNumber(), 0u); }

void ExpectEmptyBatchViews(const Dsv41MqaBatchMeta& meta) {
  EXPECT_EQ(meta.token_num, 0u);
  for (const Tensor* tensor :
       {&meta.positions_tensor, &meta.positions_host, &meta.raw_out_loc_tensor, &meta.raw_out_loc_host,
        &meta.window_indices_tensor, &meta.c0_num_splits, &meta.c1_num_splits, &meta.c2_num_splits,
        &meta.c0_tile_scheduler_metadata, &meta.c1_tile_scheduler_metadata, &meta.c2_tile_scheduler_metadata}) {
    ExpectEmptyTensor(*tensor);
  }
#if defined(HAS_SM120) || defined(HAS_SM120A)
  ExpectEmptyTensor(meta.sm120_swa_indices_tensor);
  ExpectEmptyTensor(meta.sm120_swa_lengths_tensor);
#endif
}

}  // namespace

class NvidiaMqaMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "no CUDA device";
    device = std::make_shared<DeviceContext>(1);
    runtime.max_step_token_num = 512;
    runtime.max_batch_size = 4;
    runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
    runtime.attn_backend_config.block_token_num = 64;
    runtime.attn_backend_config.kv_cache_dtype = TYPE_FP8_DS_MLA;
    v4.sliding_window = 128;
    draft.dspark_block_size = 5;
    model.num_layer = 1;
    model.head_num = 64;
    model.size_per_head = 512;
    model.dsv4_attn = &v4;
    model.dsv41_attn = &v41;
    model.dspark = &draft;
    PipelineConfig pipeline;
    pipeline.lower_layer_idx = pipeline.upper_layer_idx = 0;
    layout.RegisterBlockCacheLayout("SWA-cache", std::make_shared<DeepSeekV41SwaCacheLayout>(model, pipeline, runtime));
    owner.Init(runtime, model, 1, 0, layout);
  }

  void TearDown() override {
    if (device) StreamSynchronize(device->GetH2DStream());
  }

  ForwardRequest Request(int prefix, int count, int base = 3) {
    ForwardRequest req;
    req.forwarding_tokens = std::make_shared<std::vector<int>>(prefix + count, 1);
    req.kv_cached_token_num = prefix;
    for (int block = 0; block < (prefix + count + 63) / 64; ++block) {
      req.swa_kv_cache_blocks.push_back(base + 2 * block);
      req.swa_kv_cache_block_idx_offsets.push_back(block);
    }
    req.force_flash_attention = prefix == 0;
    req.force_paged_attention = prefix != 0;
    return req;
  }

  std::shared_ptr<DeviceContext> device;
  RuntimeConfig runtime{};
  Dsv4AttnConfig v4;
  Dsv41AttnConfig v41;
  DsparkConfig draft;
  BaseModelConfig model{};
  BaseModelCacheLayout layout;
  MqaV41SharedAttentionMeta owner;
};

TEST_F(NvidiaMqaMetaTest, MixedRowsMatchAbsolutePositionOracleAndPrepareOnce) {
  const std::vector<int> prefixes = {0, 130, 256, 400};
  const std::vector<int> lengths = {193, 5, 3, 1};
  std::vector<ForwardRequest> requests;
  for (size_t r = 0; r < prefixes.size(); ++r) requests.push_back(Request(prefixes[r], lengths[r], 16 * r + 3));
  owner.Partition(requests, 0, false);
  auto& prefill = owner.prefill;
  auto& decode = owner.decode;
  auto& stream = device->GetH2DStream();
  testing_utils::ExpectOneH2DCopy(stream, [&] {
    owner.Prepare(stream);
    owner.Prepare(stream);
  });
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_TRUE(owner.batch.prepared);
  EXPECT_TRUE(prefill.prepared);
  EXPECT_TRUE(decode.prepared);
  EXPECT_EQ(owner.raw_out_loc_tensor.shape[0], runtime.max_step_token_num);
  EXPECT_EQ(owner.batch.raw_out_loc_tensor.shape[0], owner.batch.token_num);
  EXPECT_EQ(owner.positions_tensor.GetElementNumber(), runtime.max_step_token_num);
  EXPECT_EQ(owner.batch.positions_tensor.GetElementNumber(), owner.batch.token_num);
  EXPECT_EQ(owner.batch.token_num, 202u);
  EXPECT_EQ(owner.batch.raw_out_loc_host.GetElementNumber(), 202u);
  EXPECT_EQ(prefill.c1_num_splits.shape[0], 2u);
  EXPECT_EQ(prefill.token_num, 193u);
  EXPECT_EQ(prefill.type, Dsv41MqaBatchMeta::Type::kPrefill);
  EXPECT_EQ(decode.token_num, 9u);
  EXPECT_EQ(decode.c1_num_splits.shape[0], 10u);
  // Builds without the SM90 FlashMLA scheduler have zero-sized scheduler storage.
  const bool has_scheduler_storage = llm_kernels::nvidia::GetDecodingSchedMetaSize() > 0;
  for (const auto* batch : {&prefill, &decode}) {
    if (!has_scheduler_storage) {
      for (const auto* scheduler : {&batch->c0_tile_scheduler_metadata, &batch->c1_tile_scheduler_metadata,
                                    &batch->c2_tile_scheduler_metadata}) {
        EXPECT_EQ(scheduler->GetPtr<void>(), nullptr);
      }
      continue;
    }
    EXPECT_NE(batch->c0_tile_scheduler_metadata.GetPtr<void>(), batch->c1_tile_scheduler_metadata.GetPtr<void>());
    EXPECT_NE(batch->c1_tile_scheduler_metadata.GetPtr<void>(), batch->c2_tile_scheduler_metadata.GetPtr<void>());
    EXPECT_NE(batch->c0_tile_scheduler_metadata.GetPtr<void>(), batch->c2_tile_scheduler_metadata.GetPtr<void>());
  }
  if (has_scheduler_storage) {
    EXPECT_NE(prefill.c0_tile_scheduler_metadata.GetPtr<void>(), decode.c0_tile_scheduler_metadata.GetPtr<void>());
    EXPECT_NE(prefill.c1_tile_scheduler_metadata.GetPtr<void>(), decode.c1_tile_scheduler_metadata.GetPtr<void>());
    EXPECT_NE(prefill.c2_tile_scheduler_metadata.GetPtr<void>(), decode.c2_tile_scheduler_metadata.GetPtr<void>());
  }
  EXPECT_EQ(decode.raw_out_loc_tensor.GetPtr<int32_t>(), owner.batch.raw_out_loc_tensor.GetPtr<int32_t>() + 193);
  const auto actual = testing_utils::Download<int32_t>(owner.batch.window_indices_tensor, stream);
  size_t row = 0;
  for (size_t r = 0; r < requests.size(); ++r) {
    for (int t = prefixes[r]; t < prefixes[r] + lengths[r]; ++t, ++row) {
      for (int j = 0; j < 128; ++j) {
        const int pos = t - 127 + j;
        const int expected = pos < 0 ? -1 : requests[r].swa_kv_cache_blocks[pos / 64] * 64 + pos % 64;
        ASSERT_EQ(actual[row * 128 + j], expected) << "request=" << r << " position=" << t << " column=" << j;
      }
    }
  }
}

TEST_F(NvidiaMqaMetaTest, SwaCapacityCoversDraftAlignmentBoundaries) {
  for (const auto [block_size, width] :
       {std::array<size_t, 2>{0, 128}, {1, 192}, {5, 192}, {63, 192}, {64, 192}, {65, 256}, {129, 320}}) {
    SCOPED_TRACE(block_size);
    draft.dspark_block_size = block_size;
    model.dspark = block_size == 0 ? nullptr : &draft;
    MqaV41SharedAttentionMeta meta;
    meta.Init(runtime, model, 1, 0, layout);
    EXPECT_EQ(meta.swa_width_capacity, width);
    EXPECT_EQ(meta.window_indices_tensor.shape, (std::vector<size_t>{runtime.max_step_token_num, width}));
    const size_t rows = std::max(size_t{1}, block_size);
    const std::vector<ForwardRequest> requests{Request(130, rows)};
    meta.Partition(requests, 0, true);
    EXPECT_EQ(meta.batch.window_indices_tensor.shape, (std::vector<size_t>{rows, width}));
    meta.Partition(requests, 0, false);
    EXPECT_EQ(meta.batch.window_indices_tensor.shape, (std::vector<size_t>{rows, kDsv41SwaSize}));
  }
}

TEST_F(NvidiaMqaMetaTest, RejectsSwaMetadataWidthBeyondAllocation) {
  const std::vector<ForwardRequest> requests{Request(130, 1)};
  owner.swa_width_capacity = owner.window_indices_tensor.shape[1] + 64;
  EXPECT_THROW(owner.Partition(requests, 0, true), std::runtime_error);
}

TEST_F(NvidiaMqaMetaTest, DSparkWindowAndModeChangesReuseCapacity) {
  auto& stream = device->GetH2DStream();
  std::vector<ForwardRequest> requests{Request(130, 5)};
  owner.Partition(requests, 0, true);
  ExpectEmptyBatchViews(owner.prefill);
  const auto* storage = owner.batch.raw_out_loc_tensor.GetPtr<void>();
  owner.Prepare(stream);
  ASSERT_EQ(owner.batch.window_indices_tensor.shape, (std::vector<size_t>{5, 192}));
  auto actual = testing_utils::Download<int32_t>(owner.batch.window_indices_tensor, stream);
  for (size_t t = 0; t < 5; ++t) {
    for (int j = 0; j < 192; ++j) {
      const int pos = 130 - 127 + j;
      const int expected = j >= 132 ? -1 : requests[0].swa_kv_cache_blocks[pos / 64] * 64 + pos % 64;
      EXPECT_EQ(actual[t * 192 + j], expected) << "row=" << t << " column=" << j;
    }
  }
  // Fill capacity after an odd-sized draft batch to catch stale cursors and alignment padding.
  requests = {Request(0, runtime.max_step_token_num)};
  owner.Partition(requests, 0, false);
  ExpectEmptyBatchViews(owner.decode);
  EXPECT_FALSE(owner.batch.prepared);
  owner.Prepare(stream);
  EXPECT_EQ(owner.batch.raw_out_loc_tensor.GetPtr<void>(), storage);
  EXPECT_EQ(owner.raw_out_loc_tensor.shape[0], runtime.max_step_token_num);
  actual = testing_utils::Download<int32_t>(owner.batch.window_indices_tensor, stream);
  ASSERT_EQ(actual.size(), runtime.max_step_token_num * 128);
  for (size_t t = 0; t < runtime.max_step_token_num; ++t) {
    for (int j = 0; j < 128; ++j) {
      const int pos = static_cast<int>(t) - 127 + j;
      const int expected = pos < 0 ? -1 : requests[0].swa_kv_cache_blocks[pos / 64] * 64 + pos % 64;
      ASSERT_EQ(actual[t * 128 + j], expected) << "row=" << t << " column=" << j;
    }
  }
  owner.Partition({}, 0, false);
  owner.Prepare(stream);
  EXPECT_TRUE(owner.batch.prepared);
  EXPECT_TRUE(owner.prefill.prepared);
  EXPECT_TRUE(owner.decode.prepared);
  EXPECT_EQ(owner.batch.token_num, 0u);
  EXPECT_TRUE(owner.batch.requests.empty());
  EXPECT_EQ(owner.batch.raw_out_loc_host.GetElementNumber(), 0u);
  owner.ResetCursor();
  EXPECT_FALSE(owner.batch.prepared);
  EXPECT_FALSE(owner.prefill.prepared);
  EXPECT_FALSE(owner.decode.prepared);
  EXPECT_EQ(owner.raw_out_loc_tensor.shape[0], runtime.max_step_token_num);
  EXPECT_EQ(owner.positions_tensor.GetElementNumber(), runtime.max_step_token_num);
}

TEST_F(NvidiaMqaMetaTest, ZeroTokenBatchesKeepEmptyViewsAndReuseBuffers) {
  auto& stream = device->GetH2DStream();
  const auto* metadata_base = owner.raw_out_loc_tensor.GetPtr<void>();
  const std::vector<ForwardRequest> active_requests{Request(0, 3), Request(130, 2)};
  std::vector<std::vector<ForwardRequest>> empty_batches{{}, {Request(0, 0), Request(130, 0)}, {Request(0, 3)}};
  empty_batches.back()[0].attn_dp_group_id = 1;

  for (const auto& empty_requests : empty_batches) {
    owner.Partition(active_requests, 0, false);
    testing_utils::ExpectOneH2DCopy(stream, [&] { owner.Prepare(stream); });
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(testing_utils::HostValues<int32_t>(owner.cu_extend_lens_host_), (std::vector<int32_t>{0, 3, 5}));
    EXPECT_EQ(testing_utils::Download<int64_t>(owner.batch.positions_tensor, stream),
              (std::vector<int64_t>{0, 1, 2, 130, 131}));

    owner.Partition(empty_requests, 0, false);
    for (const auto* meta : {&owner.batch, &owner.prefill, &owner.decode}) {
      EXPECT_FALSE(meta->prepared);
      ExpectEmptyBatchViews(*meta);
    }
    for (const Tensor* tensor :
         {&owner.cu_extend_lens_tensor_, &owner.cu_extend_lens_host_, &owner.swa_prefix_tail_block_indices_tensor_,
          &owner.swa_prefix_tail_block_indices_host_}) {
      ExpectEmptyTensor(*tensor);
      EXPECT_EQ(tensor->dtype, TYPE_INT32);
      EXPECT_NE(tensor->GetPtr<void>(), nullptr);
    }
    EXPECT_EQ(owner.batch.positions_tensor.dtype, TYPE_INT64);
    EXPECT_EQ(owner.batch.positions_tensor.GetPtr<void>(), metadata_base);
    EXPECT_EQ(owner.cu_extend_lens_tensor_.GetPtr<void>(), metadata_base);
    EXPECT_EQ(owner.swa_prefix_tail_block_indices_tensor_.GetPtr<void>(), metadata_base);
    EXPECT_EQ(owner.raw_out_loc_tensor.GetPtr<void>(), metadata_base);

    ASSERT_EQ(cudaStreamBeginCapture(stream.Get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    owner.Prepare(stream);
    owner.Prepare(stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream.Get(), &graph), cudaSuccess);
    size_t nodes = 0;
    const auto result = cudaGraphGetNodes(graph, nullptr, &nodes);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    EXPECT_EQ(result, cudaSuccess);
    EXPECT_EQ(nodes, 0u);
    EXPECT_TRUE(owner.batch.prepared);
    EXPECT_TRUE(owner.prefill.prepared);
    EXPECT_TRUE(owner.decode.prepared);
  }

  owner.Partition(active_requests, 0, false);
  testing_utils::ExpectOneH2DCopy(stream, [&] { owner.Prepare(stream); });
  EXPECT_EQ(testing_utils::Download<int32_t>(owner.cu_extend_lens_tensor_, stream), (std::vector<int32_t>{0, 3, 5}));
}

TEST_F(NvidiaMqaMetaTest, BindsResolvedSwaCacheAndKeepsQueryStorageAcrossResets) {
  MqaV41SharedAttentionMeta replay;
  replay.raw_out_loc_tensor = Tensor(LOCATION_DEVICE, TYPE_INT32, {4});
  replay.window_indices_tensor = Tensor(LOCATION_DEVICE, TYPE_INT32, {4, kDsv41SwaSize});
  void* query_storage = replay.raw_out_loc_tensor.GetPtr<void>();
  void* window_storage = replay.window_indices_tensor.GetPtr<void>();
  EXPECT_THROW(replay.BindSwaCacheFrom(owner), std::runtime_error);

  Tensor pool(LOCATION_DEVICE, TYPE_UINT8, {static_cast<size_t>(owner.swa_block_size) * 4});
  ASSERT_TRUE(owner.ResolveSwaBasePointers(pool.GetPtr<void>(), 4).OK());
  ASSERT_TRUE(replay.BindSwaCacheFrom(owner).OK());
  EXPECT_TRUE(replay.layer_kv_cache_ptr_initialized);
  EXPECT_EQ(replay.layer_swa_kv_cache_ptr_tensor.GetPtr<void>(), owner.layer_swa_kv_cache_ptr_tensor.GetPtr<void>());
  EXPECT_EQ(replay.block_token_num, owner.block_token_num);
  EXPECT_EQ(replay.swa_block_size, owner.swa_block_size);
  EXPECT_NE(query_storage, owner.raw_out_loc_tensor.GetPtr<void>());
  EXPECT_NE(window_storage, owner.window_indices_tensor.GetPtr<void>());
  replay.ResetCursor();
  ASSERT_TRUE(replay.BindSwaCacheFrom(owner).OK());
  EXPECT_EQ(replay.raw_out_loc_tensor.GetPtr<void>(), query_storage);
  EXPECT_EQ(replay.raw_out_loc_tensor.GetElementNumber(), 4u);
  EXPECT_EQ(replay.window_indices_tensor.GetPtr<void>(), window_storage);
  EXPECT_EQ(replay.layer_swa_kv_cache_ptr_tensor.GetPtr<void>(), owner.layer_swa_kv_cache_ptr_tensor.GetPtr<void>());
}

TEST(NvidiaMqaMappingTest, MapsBoundBlocksAndMasksPositionsOutsideTheWindow) {
  const std::vector<int> blocks{5, 6, 7};
  const std::vector<size_t> offsets{3, 4, 5};
  for (int size : {16, kBlockTokenNum}) {
    SCOPED_TRACE(size);
    EXPECT_EQ(V41SwaPoolTokenPos(blocks, offsets, 3 * size - 1, size), -1);
    EXPECT_EQ(V41SwaPoolTokenPos(blocks, offsets, 3 * size, size), 5 * size);
    EXPECT_EQ(V41SwaPoolTokenPos(blocks, offsets, 4 * size - 1, size), 6 * size - 1);
    EXPECT_EQ(V41SwaPoolTokenPos(blocks, offsets, 4 * size, size), 6 * size);
    EXPECT_EQ(V41SwaPoolTokenPos(blocks, offsets, 6 * size - 1, size), 8 * size - 1);
    EXPECT_EQ(V41SwaPoolTokenPos(blocks, offsets, 6 * size, size), -1);
  }
}

TEST(NvidiaMqaMappingTest, DecoderTailFloorMasksEarlierTokensInTheSameBoundPage) {
  const std::vector<int> block_ids = {5, 6};
  const std::vector<size_t> offsets = {3, 4};
  // The physical page starts at 768, but this late layer computed only 900..1027.
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 899, kBlockTokenNum, 900), -1);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 900, kBlockTokenNum, 900), 5 * kBlockTokenNum + 132);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 1024, kBlockTokenNum, 900), 6 * kBlockTokenNum);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 1028, kBlockTokenNum, 900), 6 * kBlockTokenNum + 4);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 1028, kBlockTokenNum, 1100), -1);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 899, kBlockTokenNum, 0),
            V41SwaPoolTokenPos(block_ids, offsets, 899, kBlockTokenNum));
}

TEST(NvidiaMqaMappingTest, TailPayloadFloorsEveryQueryAndKeepsPhysicalWriteSlots) {
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(1028, 0);
  req.prefix_cache_len = 700;
  req.swa_kv_cache_blocks = {5, 6};
  req.swa_kv_cache_block_idx_offsets = {3, 4};
  std::vector<ForwardRequest*> reqs{&req};
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  ASSERT_EQ(layout.query_starts[0], 900);
  std::vector<int32_t> writes;
  std::vector<int32_t> indices;
  ASSERT_TRUE(BuildMqaV41TailHost(reqs, layout, kBlockTokenNum, writes, indices).OK());
  ASSERT_EQ(writes.size(), 128u);
  ASSERT_EQ(indices.size(), 128u * 128u);
  for (int t = 0; t < 128; ++t) {
    const int pos = 900 + t;
    EXPECT_EQ(writes[t],
              V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets, pos, kBlockTokenNum));
    for (int col = 0; col < 128; ++col) {
      const int kv_pos = pos - 127 + col;
      const int expected =
          kv_pos < 900
              ? -1
              : V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets, kv_pos, kBlockTokenNum);
      EXPECT_EQ(indices[t * 128 + col], expected);
    }
  }
  EXPECT_EQ(req.prefix_cache_len, 700u);
  EXPECT_EQ(req.swa_kv_cache_blocks, (std::vector<int>{5, 6}));
}

TEST(NvidiaMqaMappingTest, ShortLastChunkWritesOnlyNewRowsAndLeavesDecodeWindowCovered) {
  ForwardRequest req;
  req.swa_kv_cache_blocks = {5, 6, 7};
  req.swa_kv_cache_block_idx_offsets = {0, 1, 2};
  std::vector<ForwardRequest*> reqs{&req};
  std::vector<bool> written(529, false);
  size_t previous_end = 0;
  for (size_t end : {size_t{256}, size_t{512}, size_t{529}}) {
    req.forwarding_tokens = std::make_shared<std::vector<int>>(end, 0);
    req.prefix_cache_len = previous_end;
    LateLayerTailLayout layout;
    ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
    std::vector<int32_t> writes;
    std::vector<int32_t> indices;
    ASSERT_TRUE(BuildMqaV41TailHost(reqs, layout, kBlockTokenNum, writes, indices).OK());
    const size_t count = std::min(end - previous_end, size_t{128});
    ASSERT_EQ(writes.size(), count);
    if (end - previous_end > 128) {
      EXPECT_EQ(indices[126], -1);
    } else {
      EXPECT_EQ(indices[126], V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets,
                                                 static_cast<int>(previous_end - 1), kBlockTokenNum));
    }
    for (size_t t = 0; t < count; ++t) {
      const size_t position = end - count + t;
      EXPECT_EQ(writes[t], V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets, position,
                                              kBlockTokenNum));
      written[position] = true;
    }
    previous_end = end;
  }
  for (int position = 401; position < 529; ++position) {
    EXPECT_TRUE(written[position]) << position;
    EXPECT_GE(V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets, position, kBlockTokenNum),
              0);
  }
}

TEST(NvidiaMqaMappingTest, TailPayloadKeepsPerRequestFloors) {
  ForwardRequest a;
  a.forwarding_tokens = std::make_shared<std::vector<int>>(300, 0);
  a.kv_cached_token_num = 298;
  a.swa_kv_cache_blocks = {7};
  a.swa_kv_cache_block_idx_offsets = {1};
  ForwardRequest b;
  b.forwarding_tokens = std::make_shared<std::vector<int>>(5, 0);
  b.swa_kv_cache_blocks = {9};
  b.swa_kv_cache_block_idx_offsets = {0};
  std::vector<ForwardRequest*> reqs{&a, &b};
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  std::vector<int32_t> writes;
  std::vector<int32_t> indices;
  ASSERT_TRUE(BuildMqaV41TailHost(reqs, layout, kBlockTokenNum, writes, indices).OK());
  ASSERT_EQ(writes.size(), 7u);
  EXPECT_EQ(indices[126], 7 * 256 + 41);
  EXPECT_EQ(indices[127], 7 * 256 + 42);
  EXPECT_EQ(indices[128 + 126], 7 * 256 + 42);
  EXPECT_EQ(indices[2 * 128 + 126], -1);
  EXPECT_EQ(indices[2 * 128 + 127], 9 * 256);
}

TEST(NvidiaMqaMappingTest, DegenerateInputsReturnInvalid) {
  const std::vector<int> block_ids = {1, 2};
  const std::vector<size_t> offsets = {0, 1};

  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, -1, kBlockTokenNum), -1);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, {}, 0, kBlockTokenNum), -1);
  EXPECT_EQ(V41SwaPoolTokenPos({}, offsets, 0, kBlockTokenNum), -1);
  // Position beyond the bound range (local index past the last bound block).
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 2 * kBlockTokenNum, kBlockTokenNum), -1);
}
