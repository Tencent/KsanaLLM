/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "layers/nvidia/compressor_v41_meta.h"

#include <cstdint>
#include <memory>
#include <vector>

#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>
#endif

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "device/device_context.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"

#include "tests/batch_meta_test_helper.h"

using namespace ksana_llm;

namespace {

constexpr int kBlockTokenNum = 256;
// atb_kv_cache_base_blk_ids is indexed by the *global* FA block index, so the vector must cover every
// block the tested positions fall into. Identity ids keep the expected ratio-1 slot equal to the token
// position, which makes the assertions below readable.
const std::vector<int32_t> kBlockIds = {0, 1, 2, 3, 4, 5, 6, 7};

void InitMeta(CompressorMeta& meta, const RuntimeConfig& runtime, size_t layer_num) {
  BaseModelConfig model;
  Dsv4AttnConfig v4;
  Dsv41AttnConfig v41;
  model.num_layer = layer_num;
  model.size_per_head = 512;
  v4.compress_ratios.assign(layer_num, 2);
  for (size_t layer = 0; layer < layer_num; ++layer) v41.kv_source_layer_ids.insert(layer);
  model.dsv4_attn = &v4;
  model.dsv41_attn = &v41;
  PipelineConfig pipeline;
  pipeline.lower_layer_idx = 0;
  pipeline.upper_layer_idx = layer_num - 1;
  BaseModelCacheLayout layout;
  layout.RegisterBlockCacheLayout("C2-state",
                                  std::make_shared<DeepSeekV41CompressorStateLayout>(model, pipeline, runtime));
  meta.Init(runtime, model, layer_num, 0, layout);
}

using testing_utils::HostValues;

}  // namespace

class NvidiaCompressorMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "no CUDA device";
    device_ = std::make_shared<DeviceContext>(1);
    RuntimeConfig runtime;
    runtime.max_batch_size = 1;
    runtime.max_step_token_num = 4;
    runtime.attn_backend_config.block_token_num = kBlockTokenNum;
    InitMeta(shared_, runtime, 1);
    slots_.Init(runtime);
    slots_.Alloc(1000);
  }

  void TearDown() override {
    if (device_) StreamSynchronize(device_->GetH2DStream());
  }

  const CompressorBatchMeta& PreparePositions(size_t begin, size_t count, uint32_t fa_cached) {
    StreamSynchronize(device_->GetH2DStream());
    requests_.assign(1, ForwardRequest{});
    auto& request = requests_.front();
    request.req_id = 1000;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(begin + count, 233);
    request.kv_cached_token_num = begin;
    request.kv_from_remote = begin > 0;
    request.fa_cached_token_num = fa_cached;
    request.atb_kv_cache_base_blk_ids = kBlockIds;
    shared_.Partition(requests_, 0);
    shared_.Prepare(&slots_, device_->GetH2DStream());
    return batch_;
  }

  std::shared_ptr<DeviceContext> device_;
  CompressorMeta shared_;
  CompressorSlotResource slots_;
  CompressorBatchMeta& batch_ = shared_.batch;
  std::vector<ForwardRequest> requests_;
};

TEST_F(NvidiaCompressorMetaTest, StoreLocationsRespectPairBlockAndReplayBoundaries) {
  struct Case {
    size_t begin;
    uint32_t cached;
    std::vector<int32_t> c1, c2;
  };
  for (const auto& c : std::vector<Case>{{254, 0, {254, 255, 256, 257}, {-1, 127, -1, 128}},
                                         {1022, 1023, {-1, 1023, 1024, 1025}, {-1, 511, -1, 512}},
                                         {1022, 1024, {-1, -1, 1024, 1025}, {-1, -1, -1, 512}},
                                         {1022, 1026, {-1, -1, -1, -1}, {-1, -1, -1, -1}}}) {
    SCOPED_TRACE(testing::Message() << "begin=" << c.begin << " cached=" << c.cached);
    const auto& batch = PreparePositions(c.begin, c.c1.size(), c.cached);
    EXPECT_EQ(HostValues<int32_t>(batch.c1_out_loc_host), c.c1);
    EXPECT_EQ(HostValues<int32_t>(batch.c2_out_loc_host), c.c2);
    EXPECT_EQ(
        HostValues<int32_t>(batch.positions_host),
        (std::vector<int32_t>{int32_t(c.begin), int32_t(c.begin + 1), int32_t(c.begin + 2), int32_t(c.begin + 3)}));
  }
}

class DeepSeekV41CompressorRoutingTest : public testing::TestWithParam<uint32_t> {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "no CUDA device";
    device_ = std::make_shared<DeviceContext>(1);
    InitRouting(false);
  }

  void InitRouting(bool global_prefill) {
    RuntimeConfig runtime;
    runtime.max_batch_size = 8;
    runtime.max_step_token_num = 16;
    runtime.parallel_basic_config.attn_cp_size = global_prefill ? GetParam() : 1;
    runtime.parallel_basic_config.decode_grouping = global_prefill ? 1 : 0;
    runtime.attn_backend_config.block_token_num = kBlockTokenNum;
    slots_.Init(runtime);
    InitMeta(shared_, runtime, 1);
  }

  void TearDown() override {
    if (device_) StreamSynchronize(device_->GetH2DStream());
  }

  ForwardRequest Request(int64_t id, uint32_t group, size_t length, size_t cached = 0) {
    ForwardRequest request;
    request.req_id = id;
    request.attn_dp_group_id = group;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(length, 233);
    request.kv_cached_token_num = cached;
    // The remote-KV contract forces kPage independently of the global decode threshold.
    request.kv_from_remote = cached > 0;
    request.atb_kv_cache_base_blk_ids = {2};
    slots_.Alloc(id);
    return request;
  }

  std::shared_ptr<DeviceContext> device_;
  CompressorSlotResource slots_;
  CompressorMeta shared_;
  CompressorBatchMeta& batch_ = shared_.batch;
};

TEST_P(DeepSeekV41CompressorRoutingTest, AddCardSharesPrefillAndKeepsDecodeLocal) {
  InitRouting(true);
  const uint32_t group = GetParam() - 1;
  std::vector<ForwardRequest> requests{Request(1, 0, 6),    Request(2, 1, 4),        Request(3, group, 9, 6),
                                       Request(4, 0, 9, 6), Request(5, group, 8, 7), Request(6, 0, 8, 7)};
  shared_.Partition(requests, group);
  shared_.Prepare(&slots_, device_->GetH2DStream());
  ASSERT_EQ(batch_.requests.size(), 4u);
  EXPECT_EQ(shared_.prefill.token_num, 13u);
  EXPECT_EQ(shared_.decode.token_num, 1u);
  EXPECT_EQ(batch_.token_num, 14u);
  EXPECT_EQ(HostValues<int32_t>(batch_.positions_host),
            (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 6, 7, 8, 7}));
  EXPECT_EQ(HostValues<int32_t>(batch_.c2_out_loc_host),
            (std::vector<int32_t>{-1, 256, -1, 257, -1, 258, -1, 256, -1, 257, -1, 259, -1, 259}));
  EXPECT_EQ(HostValues<int32_t>(batch_.c1_out_loc_host),
            (std::vector<int32_t>{512, 513, 514, 515, 516, 517, 512, 513, 514, 515, 518, 519, 520, 519}));
  EXPECT_EQ(batch_.requests.back()->req_id, 5);
  EXPECT_EQ(batch_.indices_host.GetPtr<int32_t>()[batch_.token_num - 1], slots_.Get(5));
}

TEST_P(DeepSeekV41CompressorRoutingTest, OrdinaryDpKeepsPrefillLocal) {
  const uint32_t group = GetParam() - 1;
  std::vector<ForwardRequest> requests{Request(1, 0, 6), Request(2, group, 4), Request(3, 0, 8, 7)};
  shared_.Partition(requests, group);
  shared_.Prepare(&slots_, device_->GetH2DStream());
  ASSERT_EQ(batch_.requests.size(), 1u);
  EXPECT_EQ(batch_.requests[0]->req_id, 2);
  EXPECT_EQ(HostValues<int32_t>(batch_.positions_host), (std::vector<int>{0, 1, 2, 3}));
  EXPECT_EQ(HostValues<int32_t>(batch_.indices_host), std::vector<int>(4, slots_.Get(2)));
  EXPECT_EQ(HostValues<int32_t>(batch_.c1_out_loc_host), (std::vector<int>{512, 513, 514, 515}));
  EXPECT_EQ(HostValues<int32_t>(batch_.c2_out_loc_host), (std::vector<int>{-1, 256, -1, 257}));
  EXPECT_EQ(shared_.decode.token_num, 0u);
}

INSTANTIATE_TEST_SUITE_P(AddCardGroups, DeepSeekV41CompressorRoutingTest, testing::Values(2u, 4u, 8u));

TEST_F(DeepSeekV41CompressorRoutingTest, SingleTokenPrefillUsesPrefillRange) {
  constexpr uint32_t group = 0;
  std::vector<ForwardRequest> requests{Request(31, group, 1)};
  // An uncached prefill remains prefill even when its input happens to be one token.
  shared_.Partition(requests, group);
  EXPECT_EQ(shared_.prefill.token_num, 1u);
  EXPECT_EQ(shared_.decode.token_num, 0u);
}

TEST_F(DeepSeekV41CompressorRoutingTest, RejectsProjectionOrderMismatch) {
  constexpr uint32_t group = 0;
  std::vector<ForwardRequest> requests{Request(41, group, 8, 7), Request(42, group, 8, 5)};
  EXPECT_THROW(shared_.Partition(requests, group), std::runtime_error);
}

class NvidiaCompressorDeviceMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "no CUDA device";
    device_ = std::make_shared<DeviceContext>(1);
    RuntimeConfig runtime;
    runtime.max_step_token_num = 8;
    runtime.max_batch_size = 3;
    runtime.max_pp_batch_num = 2;
    runtime.attn_backend_config.block_token_num = 256;
    InitMeta(shared_, runtime, 2);
    slots_.Init(runtime);
  }

  ForwardRequest Request(int64_t id, size_t length, size_t cached) {
    ForwardRequest request;
    request.req_id = id;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(length, 1);
    request.kv_cached_token_num = cached;
    request.kv_from_remote = cached > 0;
    request.atb_kv_cache_base_blk_ids = {3};
    slots_.Alloc(id);
    return request;
  }

  std::vector<int32_t> Download(const Tensor& tensor) {
    return testing_utils::Download<int32_t>(tensor, device_->GetH2DStream());
  }

  std::shared_ptr<DeviceContext> device_;
  CompressorMeta shared_;
  CompressorSlotResource slots_;
};

TEST_F(NvidiaCompressorDeviceMetaTest, WholeBatchPreparesOnceAndNextPartitionReusesStorage) {
  std::vector<ForwardRequest> requests{Request(51, 5, 2), Request(53, 7, 3), Request(52, 6, 5)};
  auto& batch = shared_.batch;
  shared_.Partition(requests, 0);
  EXPECT_EQ(shared_.prefill.token_num, 7u);
  EXPECT_EQ(shared_.decode.token_num, 1u);
  EXPECT_EQ(shared_.prefill.type, CompressorBatchMeta::Type::kPrefill);
  EXPECT_EQ(shared_.decode.type, CompressorBatchMeta::Type::kDecode);
  EXPECT_EQ(shared_.prefill.token_offset, 0u);
  EXPECT_EQ(shared_.decode.token_offset, 7u);
  EXPECT_EQ(shared_.prefill.requests, (std::vector<const ForwardRequest*>{&requests[0], &requests[1]}));
  EXPECT_EQ(shared_.decode.requests, (std::vector<const ForwardRequest*>{&requests[2]}));
  EXPECT_FALSE(shared_.prefill.prepared);
  EXPECT_FALSE(shared_.decode.prepared);
  EXPECT_EQ(shared_.state_ring_buffer_tensor.shape[0], 6u);
  shared_.Prepare(&slots_, device_->GetH2DStream());
  EXPECT_EQ(Download(batch.positions_tensor), (std::vector<int32_t>{2, 3, 4, 3, 4, 5, 6, 5}));
  EXPECT_EQ(Download(batch.c2_out_loc_tensor), (std::vector<int32_t>{-1, 385, -1, 385, -1, 386, -1, 386}));
  EXPECT_TRUE(shared_.prefill.prepared);
  EXPECT_TRUE(shared_.decode.prepared);
  EXPECT_EQ(shared_.prefill.positions_tensor.GetPtr<int32_t>(), batch.positions_tensor.GetPtr<int32_t>());
  EXPECT_EQ(shared_.decode.positions_tensor.GetPtr<int32_t>(), batch.positions_tensor.GetPtr<int32_t>() + 7);
  EXPECT_EQ(shared_.decode.positions_host.GetPtr<int32_t>(), batch.positions_host.GetPtr<int32_t>() + 7);
  EXPECT_EQ(shared_.decode.c2_out_loc_tensor.GetPtr<int32_t>(), batch.c2_out_loc_tensor.GetPtr<int32_t>() + 7);
  EXPECT_EQ(Download(shared_.prefill.positions_tensor), (std::vector<int32_t>{2, 3, 4, 3, 4, 5, 6}));
  EXPECT_EQ(Download(shared_.decode.positions_tensor), (std::vector<int32_t>{5}));
  const auto* host_ptr = batch.positions_host.GetPtr<int32_t>();
  const auto* device_ptr = batch.positions_tensor.GetPtr<int32_t>();
  shared_.Prepare(nullptr, device_->GetH2DStream());
  EXPECT_EQ(batch.positions_host.GetPtr<int32_t>(), host_ptr);
  StreamSynchronize(device_->GetH2DStream());
  requests = {requests.back()};
  shared_.Partition(requests, 0);
  EXPECT_FALSE(batch.prepared);
  EXPECT_FALSE(shared_.prefill.prepared);
  EXPECT_FALSE(shared_.decode.prepared);
  EXPECT_TRUE(shared_.prefill.requests.empty());
  EXPECT_EQ(shared_.decode.token_offset, 0u);
  EXPECT_EQ(batch.positions_tensor.GetPtr<int32_t>(), device_ptr);
  EXPECT_EQ(shared_.prefill.token_num, 0u);
  shared_.Prepare(&slots_, device_->GetH2DStream());
  EXPECT_EQ(Download(batch.positions_tensor), (std::vector<int32_t>{5}));
}

TEST_F(NvidiaCompressorDeviceMetaTest, EmptyGroupNeedsNoSlotAndUploadsNothing) {
  std::vector<ForwardRequest> requests{Request(61, 5, 2)};
  CompressorBatchMeta& batch = shared_.batch;
  shared_.Partition(requests, 1);
  shared_.Prepare(nullptr, device_->GetH2DStream());
  EXPECT_EQ(batch.token_num, 0u);
  EXPECT_TRUE(batch.prepared);
  EXPECT_EQ(batch.positions_host.GetElementNumber(), 0u);
}

TEST_F(NvidiaCompressorDeviceMetaTest, PrepareCapturesOneCopyAndMatchesHostPayload) {
  std::vector<ForwardRequest> requests{Request(71, 5, 2), Request(72, 6, 5)};
  CompressorBatchMeta& batch = shared_.batch;
  auto& stream = device_->GetH2DStream();
  shared_.Partition(requests, 0);
  testing_utils::ExpectOneH2DCopy(stream, [&] {
    shared_.Prepare(&slots_, stream);
    shared_.Prepare(nullptr, stream);
  });
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(HostValues<int32_t>(batch.positions_host), (std::vector<int32_t>{2, 3, 4, 5}));
  EXPECT_EQ(HostValues<int32_t>(batch.indices_host),
            (std::vector<int32_t>{2 * slots_.Get(71), 2 * slots_.Get(71), 2 * slots_.Get(71), 2 * slots_.Get(72)}));
  EXPECT_EQ(HostValues<int32_t>(batch.c1_out_loc_host), (std::vector<int32_t>{770, 771, 772, 773}));
  EXPECT_EQ(HostValues<int32_t>(batch.c2_out_loc_host), (std::vector<int32_t>{-1, 385, -1, 386}));
  EXPECT_EQ(Download(batch.positions_tensor), HostValues<int32_t>(batch.positions_host));
  EXPECT_EQ(Download(batch.indices_tensor), HostValues<int32_t>(batch.indices_host));
  EXPECT_EQ(Download(batch.c1_out_loc_tensor), HostValues<int32_t>(batch.c1_out_loc_host));
  EXPECT_EQ(Download(batch.c2_out_loc_tensor), HostValues<int32_t>(batch.c2_out_loc_host));
  EXPECT_TRUE(shared_.prefill.prepared);
  EXPECT_TRUE(shared_.decode.prepared);
}
