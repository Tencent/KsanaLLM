/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/compressor_v41_meta.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "device/device_context.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "test.h"

namespace ksana_llm {
namespace {

class CompressorCacheLayout : public BaseModelCacheLayout {
 public:
  CompressorCacheLayout(const BaseModelConfig& model, const RuntimeConfig& runtime) {
    PipelineConfig pipeline;
    pipeline.lower_layer_idx = 0;
    pipeline.upper_layer_idx = model.num_layer - 1;
    RegisterBlockCacheLayout("C2-state", std::make_shared<DeepSeekV41CompressorStateLayout>(model, pipeline, runtime));
  }
};

class CompressorMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    device_ = std::make_shared<DeviceContext>(1);
    runtime_.max_batch_size = 3;
    runtime_.max_step_token_num = 5;
    runtime_.max_pp_batch_num = 2;
    runtime_.attn_backend_config.block_token_num = 4;
    runtime_.compressor_config.state_dtype = TYPE_FP32;
    model_.num_layer = 2;
    model_.size_per_head = 512;
    v4_.compress_ratios = {2, 2};
    v41_.kv_source_layer_ids = {0, 1};
    model_.dsv4_attn = &v4_;
    model_.dsv41_attn = &v41_;
    slots_.Init(runtime_);
  }

  void Init() {
    CompressorCacheLayout layout(model_, runtime_);
    meta_.Init(runtime_, model_, 2, 0, layout);
  }

  ForwardRequest Request(int64_t id, size_t seq_len, int prefix, uint32_t group = 0) {
    ForwardRequest request;
    request.req_id = id;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(seq_len, 1);
    request.kv_cached_token_num = prefix;
    request.attn_dp_group_id = group;
    request.atb_kv_cache_base_blk_ids = {3, 1};
    return request;
  }

  template <typename T>
  std::vector<T> Download(const Tensor& tensor) {
    StreamSynchronize(device_->GetH2DStream());
    std::vector<T> values(tensor.GetElementNumber());
    if (!values.empty()) Memcpy(values.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    return values;
  }

  RuntimeConfig runtime_;
  BaseModelConfig model_;
  Dsv4AttnConfig v4_;
  Dsv41AttnConfig v41_;
  std::shared_ptr<DeviceContext> device_;
  CompressorSlotResource slots_;
  CompressorMeta meta_;
  CompressorBatchMeta batch_;
};

TEST_F(CompressorMetaTest, RejectsCompressRatiosShorterThanGlobalLayerRange) {
  CompressorCacheLayout layout(model_, runtime_);
  v4_.compress_ratios.clear();
  EXPECT_THROW(meta_.Init(runtime_, model_, 2, 0, layout), std::runtime_error);
  v4_.compress_ratios = {2};
  EXPECT_THROW(meta_.Init(runtime_, model_, 2, 0, layout), std::runtime_error);
  v4_.compress_ratios = {2, 2};
  EXPECT_THROW(meta_.Init(runtime_, model_, 2, 1, layout), std::runtime_error);
}

TEST_F(CompressorMetaTest, AcceptsGlobalLayerRangeEndingAtCompressRatiosSize) {
  v4_.compress_ratios = {1, 2};
  CompressorCacheLayout layout(model_, runtime_);
  meta_.Init(runtime_, model_, 1, 1, layout);
  meta_.Partition({}, 0, batch_);
  EXPECT_EQ(batch_.state_blocks, static_cast<int64_t>(runtime_.SlotPoolCapacity()));
}

TEST_F(CompressorMetaTest, MixedRequestsKeepOrderAndReplayGeometry) {
  Init();
  std::vector<ForwardRequest> requests{Request(10, 4, 3), Request(11, 2, 0), Request(12, 2, 0, 1), Request(13, 5, 3)};
  requests[0].infer_stage = InferStage::kDecode;
  requests[3].infer_stage = InferStage::kDecode;  // Multi-token decode stays in the same batch.
  requests[3].fa_cached_token_num = 4;
  for (int64_t id : {10, 11, 13}) slots_.Alloc(id);
  meta_.Partition(requests, 0, batch_);
  ASSERT_EQ(batch_.type, CompressorBatchMeta::Type::kDecode);
  ASSERT_EQ(batch_.token_num, 5u);
  ASSERT_EQ(batch_.requests, (std::vector<const ForwardRequest*>{&requests[0], &requests[1], &requests[3]}));
  meta_.Prepare(batch_, &slots_, device_->GetH2DStream());
  EXPECT_EQ(Download<int64_t>(batch_.positions_tensor), (std::vector<int64_t>{3, 0, 1, 3, 4}));
  EXPECT_EQ(Download<int64_t>(batch_.positions_minus1_tensor), (std::vector<int64_t>{2, -1, 0, 2, 3}));
  EXPECT_EQ(Download<int32_t>(batch_.query_start_loc_tensor), (std::vector<int32_t>{0, 1, 3, 5}));
  EXPECT_EQ(Download<int32_t>(batch_.token_to_req_tensor), (std::vector<int32_t>{0, 1, 1, 2, 2}));
  EXPECT_EQ(Download<int64_t>(batch_.c1_out_loc_tensor), (std::vector<int64_t>{15, 12, 13, -1, 4}));
  EXPECT_EQ(Download<int64_t>(batch_.c2_out_loc_tensor), (std::vector<int64_t>{7, -1, 6, -1, -1}));
  const int64_t ring = batch_.ring_size;
  EXPECT_EQ(Download<int64_t>(batch_.state_slot_tensor),
            (std::vector<int64_t>{slots_.Get(10) * 2 * ring + 3 % ring, slots_.Get(11) * 2 * ring,
                                  slots_.Get(11) * 2 * ring + 1, slots_.Get(13) * 2 * ring + 3 % ring,
                                  slots_.Get(13) * 2 * ring + 4 % ring}));
  EXPECT_EQ(batch_.state_blocks, static_cast<int64_t>(runtime_.SlotPoolCapacity() * 2));

  // Reset only token cursors: views reuse storage and the per-layer ring survives.
  auto* const positions_ptr = batch_.positions_tensor.GetPtr<void>();
  auto* const state_ptr = batch_.layer_state_ptr_tensor.GetPtr<float*>()[0];
  auto* const second_layer_ptr = batch_.layer_state_ptr_tensor.GetPtr<float*>()[1];
  EXPECT_EQ(second_layer_ptr - state_ptr, ring * 1024);
  const float sentinel = 123.0f;
  Memcpy(state_ptr, &sentinel, sizeof(sentinel), MEMCPY_HOST_TO_DEVICE);
  requests = {Request(10, 5, 4)};
  meta_.ResetCursor();
  meta_.Partition(requests, 0, batch_);
  meta_.Prepare(batch_, &slots_, device_->GetH2DStream());
  EXPECT_EQ(Download<int64_t>(batch_.positions_tensor), (std::vector<int64_t>{4}));
  EXPECT_EQ(batch_.positions_tensor.GetPtr<void>(), positions_ptr);
  EXPECT_EQ(batch_.layer_state_ptr_tensor.GetPtr<float*>()[0], state_ptr);
  float saved = 0;
  Memcpy(&saved, state_ptr, sizeof(saved), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(saved, sentinel);
}

TEST_F(CompressorMetaTest, PartitionsReserveDisjointViewsUntilReset) {
  Init();
  std::vector<ForwardRequest> requests{Request(10, 2, 1), Request(11, 3, 1, 1), Request(12, 2, 0, 1)};
  for (int64_t id : {10, 11, 12}) slots_.Alloc(id);
  CompressorBatchMeta first, second;
  meta_.Partition(requests, 0, first);
  meta_.Partition(requests, 1, second);
  ASSERT_EQ(first.token_num, 1u);
  ASSERT_EQ(second.token_num, 4u);
  auto expect_offset = [](const Tensor& first_view, const Tensor& second_view) {
    EXPECT_EQ(second_view.GetPtr<uint8_t>(), first_view.GetPtr<uint8_t>() + first_view.GetTotalBytes());
  };
  expect_offset(first.positions_tensor, second.positions_tensor);
  expect_offset(first.positions_minus1_tensor, second.positions_minus1_tensor);
  expect_offset(first.state_slot_tensor, second.state_slot_tensor);
  expect_offset(first.c1_out_loc_tensor, second.c1_out_loc_tensor);
  expect_offset(first.c2_out_loc_tensor, second.c2_out_loc_tensor);
  expect_offset(first.query_start_loc_tensor, second.query_start_loc_tensor);
  expect_offset(first.token_to_req_tensor, second.token_to_req_tensor);
  EXPECT_EQ(first.layer_state_ptr_tensor.GetPtr<void>(), second.layer_state_ptr_tensor.GetPtr<void>());

  // Preparing in reverse order must still preserve both batches, including local request indices.
  meta_.Prepare(second, &slots_, device_->GetH2DStream());
  meta_.Prepare(first, &slots_, device_->GetH2DStream());
  EXPECT_EQ(Download<int64_t>(first.positions_tensor), (std::vector<int64_t>{1}));
  EXPECT_EQ(Download<int64_t>(second.positions_tensor), (std::vector<int64_t>{1, 2, 0, 1}));
  EXPECT_EQ(Download<int64_t>(first.positions_minus1_tensor), (std::vector<int64_t>{0}));
  EXPECT_EQ(Download<int64_t>(second.positions_minus1_tensor), (std::vector<int64_t>{0, 1, -1, 0}));
  const int64_t ring = first.ring_size;
  const int64_t slot0 = slots_.Get(10) * 2 * ring, slot1 = slots_.Get(11) * 2 * ring;
  const int64_t slot2 = slots_.Get(12) * 2 * ring;
  EXPECT_EQ(Download<int64_t>(first.state_slot_tensor), (std::vector<int64_t>{slot0 + 1}));
  EXPECT_EQ(Download<int64_t>(second.state_slot_tensor),
            (std::vector<int64_t>{slot1 + 1, slot1 + 2 % ring, slot2, slot2 + 1}));
  EXPECT_EQ(Download<int64_t>(first.c1_out_loc_tensor), (std::vector<int64_t>{13}));
  EXPECT_EQ(Download<int64_t>(second.c1_out_loc_tensor), (std::vector<int64_t>{13, 14, 12, 13}));
  EXPECT_EQ(Download<int64_t>(first.c2_out_loc_tensor), (std::vector<int64_t>{6}));
  EXPECT_EQ(Download<int64_t>(second.c2_out_loc_tensor), (std::vector<int64_t>{6, -1, -1, 6}));
  EXPECT_EQ(Download<int32_t>(first.query_start_loc_tensor), (std::vector<int32_t>{0, 1}));
  EXPECT_EQ(Download<int32_t>(second.query_start_loc_tensor), (std::vector<int32_t>{0, 2, 4}));
  EXPECT_EQ(Download<int32_t>(first.token_to_req_tensor), (std::vector<int32_t>{0}));
  EXPECT_EQ(Download<int32_t>(second.token_to_req_tensor), (std::vector<int32_t>{0, 0, 1, 1}));

  meta_.ResetCursor();
  meta_.Partition(requests, 0, batch_);
  EXPECT_EQ(batch_.positions_tensor.GetPtr<void>(), first.positions_tensor.GetPtr<void>());
  EXPECT_EQ(batch_.query_start_loc_tensor.GetPtr<void>(), first.query_start_loc_tensor.GetPtr<void>());
  EXPECT_EQ(batch_.token_to_req_tensor.GetPtr<void>(), first.token_to_req_tensor.GetPtr<void>());
  EXPECT_EQ(batch_.layer_state_ptr_tensor.GetPtr<void>(), first.layer_state_ptr_tensor.GetPtr<void>());
}

TEST_F(CompressorMetaTest, CumulativeTokenViewsFillCapacityAndResetReusesStorage) {
  Init();
  const std::vector<ForwardRequest> first_requests{Request(10, 2, 0)}, second_requests{Request(11, 3, 0)};
  CompressorBatchMeta first;
  meta_.Partition(first_requests, 0, first);
  ASSERT_NO_THROW(meta_.Partition(second_requests, 0, batch_));
  EXPECT_EQ(batch_.positions_tensor.GetPtr<int64_t>(), first.positions_tensor.GetPtr<int64_t>() + 2);
  EXPECT_EQ(batch_.query_start_loc_tensor.GetPtr<int32_t>(), first.query_start_loc_tensor.GetPtr<int32_t>() + 2);
  EXPECT_EQ(batch_.token_num, 3u);
  EXPECT_EQ(first.token_num + batch_.token_num, runtime_.max_step_token_num);

  meta_.ResetCursor();
  const std::vector<ForwardRequest> requests{Request(12, runtime_.max_step_token_num, 0)};
  ASSERT_NO_THROW(meta_.Partition(requests, 0, batch_));
  EXPECT_EQ(batch_.token_num, runtime_.max_step_token_num);
  EXPECT_EQ(batch_.positions_tensor.GetPtr<void>(), first.positions_tensor.GetPtr<void>());
  EXPECT_EQ(batch_.query_start_loc_tensor.GetPtr<void>(), first.query_start_loc_tensor.GetPtr<void>());
}

TEST_F(CompressorMetaTest, EmptyPartitionsConsumeQueryStartsAndResetRestoresCapacity) {
  Init();
  const size_t query_capacity = runtime_.max_step_token_num + runtime_.max_batch_size + 1;
  meta_.Partition({}, 0, batch_);
  const auto* query_base = batch_.query_start_loc_tensor.GetPtr<int32_t>();
  const auto* positions_base = batch_.positions_tensor.GetPtr<int64_t>();
  for (size_t partition = 1; partition < query_capacity; ++partition) {
    ASSERT_NO_THROW(meta_.Partition({}, 0, batch_));
    EXPECT_EQ(batch_.query_start_loc_tensor.GetPtr<int32_t>(), query_base + partition);
    EXPECT_EQ(batch_.positions_tensor.GetPtr<int64_t>(), positions_base);
  }
  meta_.ResetCursor();
  const std::vector<ForwardRequest> requests{Request(10, 1, 0)};
  ASSERT_NO_THROW(meta_.Partition(requests, 0, batch_));
  EXPECT_EQ(batch_.token_num, 1u);
  EXPECT_EQ(batch_.query_start_loc_tensor.GetPtr<int32_t>(), query_base);
}

TEST_F(CompressorMetaTest, EmptyGroupAndC1OnlyDoNotRequireSlots) {
  v4_.compress_ratios = {1, 1};
  Init();
  std::vector<ForwardRequest> requests{Request(10, 2, 0)};
  meta_.Partition(requests, 1, batch_);
  meta_.Prepare(batch_, nullptr, device_->GetH2DStream());
  EXPECT_EQ(batch_.token_num, 0u);
  EXPECT_EQ(Download<int32_t>(batch_.query_start_loc_tensor), (std::vector<int32_t>{0}));
  meta_.ResetCursor();
  meta_.Partition(requests, 0, batch_);
  meta_.Prepare(batch_, nullptr, device_->GetH2DStream());
  EXPECT_EQ(Download<int64_t>(batch_.positions_tensor), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(batch_.state_blocks, 0);
}

TEST_F(CompressorMetaTest, PcpC2ShardIncludesCrossRankPairAndReplicatesOnlyLatestRingWrites) {
  runtime_.parallel_basic_config.attn_cp_size = 2;
  runtime_.max_step_token_num = 8;
  Init();
  std::vector<ForwardRequest> requests{Request(10, 6, 0), Request(11, 5, 4)};
  requests[1].infer_stage = InferStage::kDecode;
  slots_.Alloc(10);
  slots_.Alloc(11);
  auto& stream = device_->GetH2DStream();
  meta_.Partition(requests, 0, batch_);
  meta_.Prepare(batch_, &slots_, stream);
  meta_.PreparePcp(batch_, 6, 2, 1, stream);

  EXPECT_EQ(batch_.pcp_owned_begin, 3u);
  EXPECT_EQ(batch_.pcp_owned_rows, 3u);
  EXPECT_EQ(batch_.pcp_padded_rows, 3u);
  EXPECT_EQ(batch_.pcp_prefill.begin, 2u);
  EXPECT_EQ(batch_.pcp_prefill.count, 4u);
  EXPECT_EQ(Download<int32_t>(batch_.pcp_prefill.query_start_loc), (std::vector<int32_t>{0, 4}));
  EXPECT_EQ(Download<int32_t>(batch_.pcp_prefill.token_to_req), (std::vector<int32_t>{0, 0, 0, 0}));
  EXPECT_EQ(batch_.pcp_decode.begin, 6u);
  EXPECT_EQ(batch_.pcp_decode.count, 1u);
  EXPECT_EQ(Download<int32_t>(batch_.pcp_decode.token_to_req), (std::vector<int32_t>{0}));
  std::vector<int64_t> expected_copies;
  for (size_t row = 6 - std::min<size_t>(6, batch_.ring_size); row < 6; ++row) {
    expected_copies.push_back(row);
    expected_copies.push_back(batch_.state_slot_host[row]);
  }
  EXPECT_EQ(Download<int64_t>(batch_.pcp_state_copies), expected_copies);
}

using CompressorRatioParams = testing::WithParamInterface<std::tuple<std::vector<uint32_t>, DataType>>;
class CompressorStateRingMappingTest : public CompressorMetaTest, public CompressorRatioParams {};

TEST_P(CompressorStateRingMappingTest, EverySlotLayerAndRingRowHasUniqueInBoundsAddress) {
  v4_.compress_ratios = std::get<0>(GetParam());
  runtime_.compressor_config.state_dtype = std::get<1>(GetParam());
  model_.num_layer = v4_.compress_ratios.size();
  v41_.kv_source_layer_ids.clear();
  std::vector<size_t> c2_layers;
  for (size_t layer = 0; layer < model_.num_layer; ++layer) {
    v41_.kv_source_layer_ids.insert(layer);
    if (v4_.compress_ratios[layer] == 2) c2_layers.push_back(layer);
  }
  ASSERT_FALSE(c2_layers.empty());
  const size_t ring = ComputeC2RingSize();
  runtime_.max_step_token_num = ring;
  CompressorCacheLayout layout(model_, runtime_);
  meta_.Init(runtime_, model_, model_.num_layer, 0, layout);
  const size_t capacity = runtime_.SlotPoolCapacity();
  const size_t row_bytes = 2 * model_.size_per_head * GetTypeSize(runtime_.compressor_config.state_dtype);
  const size_t pool_rows = capacity * c2_layers.size() * ring;
  const size_t pool_bytes = pool_rows * row_bytes;
  std::set<uintptr_t> addresses;
  uintptr_t pool_base = 0;
  for (size_t request_index = 0; request_index < capacity; ++request_index) {
    const int64_t id = 10 + request_index;
    slots_.Alloc(id);
    std::vector<ForwardRequest> requests{Request(id, ring, 0)};
    requests.front().atb_kv_cache_base_blk_ids.resize(
        (ring + runtime_.attn_backend_config.block_token_num - 1) / runtime_.attn_backend_config.block_token_num, 0);
    meta_.ResetCursor();
    meta_.Partition(requests, 0, batch_);
    meta_.Prepare(batch_, &slots_, device_->GetH2DStream());
    ASSERT_EQ(batch_.state_blocks, static_cast<int64_t>(capacity * c2_layers.size()));
    ASSERT_EQ(batch_.ring_size, ring);
    const auto indices = Download<int64_t>(batch_.state_slot_tensor);
    ASSERT_EQ(indices.size(), ring);
    const auto* layer_bases = batch_.layer_state_ptr_tensor.GetPtr<void*>();
    const uintptr_t current_base = reinterpret_cast<uintptr_t>(layer_bases[c2_layers.front()]);
    ASSERT_NE(current_base, 0u);
    if (request_index == 0) pool_base = current_base;
    EXPECT_EQ(current_base, pool_base);
    for (size_t token = 0; token < ring; ++token) {
      ASSERT_GE(indices[token], 0);
      ASSERT_LT(static_cast<size_t>(indices[token]), pool_rows);
      EXPECT_EQ(indices[token] % ring, token);
      for (size_t layer : c2_layers) {
        // The shared token index and layer base together name one complete state row.
        const uintptr_t address = reinterpret_cast<uintptr_t>(layer_bases[layer]) + indices[token] * row_bytes;
        ASSERT_GE(address, pool_base);
        ASSERT_LE(address + row_bytes, pool_base + pool_bytes);
        EXPECT_EQ((address - pool_base) % row_bytes, 0u);
        EXPECT_TRUE(addresses.insert(address).second)
            << "slot=" << slots_.Get(id) << " layer=" << layer << " ring_row=" << token;
      }
    }
  }
  // Visiting every tuple covers the pool exactly, including its last row.
  ASSERT_EQ(addresses.size(), pool_rows);
  EXPECT_EQ(*addresses.begin(), pool_base);
  EXPECT_EQ(*addresses.rbegin() + row_bytes, pool_base + pool_bytes);
}

INSTANTIATE_TEST_SUITE_P(C2LayerCounts, CompressorStateRingMappingTest,
                         testing::Combine(testing::Values(std::vector<uint32_t>{2}, std::vector<uint32_t>{2, 2},
                                                          std::vector<uint32_t>{1, 2, 1, 2},
                                                          std::vector<uint32_t>{2, 2, 2}),
                                          testing::Values(TYPE_BF16, TYPE_FP32)));

}  // namespace
}  // namespace ksana_llm
