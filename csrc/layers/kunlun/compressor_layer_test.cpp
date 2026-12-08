/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/compressor_layer.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/kunlun/compressor_v41_meta.h"
#include "layers/position_encoding.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "test.h"

namespace ksana_llm {
namespace {

constexpr int kHeadDim = 512, kRopeDim = 64, kMaxPosition = 4;
constexpr int kBlockSize = 4, kBlocks = 2, kBlockStride = (kBlockSize + 1) * kHeadDim;
constexpr float kEps = 1e-6f;

std::vector<uint16_t> ToBf16(const std::vector<float>& values) {
  std::vector<uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) bits[i] = kunlun_host::Fp32ToBf16Rounded(values[i]);
  return bits;
}

std::vector<float> RotateTail(std::vector<float> values, bool inverse = false) {
  for (size_t h = values.size() - kRopeDim; h < values.size(); h += 2) {
    const float even = values[h], odd = values[h + 1];
    values[h] = inverse ? odd : -odd;
    values[h + 1] = inverse ? -even : even;
  }
  return values;
}

class CompressorStateTestLayout : public BaseModelCacheLayout {
 public:
  CompressorStateTestLayout(const BaseModelConfig& model, const PipelineConfig& pipeline,
                            const RuntimeConfig& runtime) {
    RegisterBlockCacheLayout("C2-state", std::make_shared<DeepSeekV41CompressorStateLayout>(model, pipeline, runtime));
  }
};

class CompressorLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
  }

  void Init(uint32_t ratio, int layer_idx = 0, DataType state_dtype = TYPE_BF16) {
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    cos_sin_ = Tensor(LOCATION_DEVICE, TYPE_FP32, {kMaxPosition, kRopeDim});
    indexer_cos_sin_ = Tensor(LOCATION_DEVICE, TYPE_FP32, {kMaxPosition, kRopeDim});
    RoPEScalingFactor scaling;
    scaling.type = "yarn";
    const std::vector<std::any> params = {ratio,
                                          1,  // n_heads
                                          kHeadDim,
                                          kRopeDim,
                                          kEps,
                                          layer_idx,
                                          ROPE,
                                          10000.0f,
                                          cos_sin_.GetPtr<void>(),
                                          indexer_cos_sin_.GetPtr<void>(),
                                          scaling,
                                          kMaxPosition,
                                          kBlockSize,
                                          int64_t{kBlockStride * sizeof(uint16_t)},
                                          TYPE_BF16,
                                          state_dtype};
    ASSERT_TRUE(layer_.Init(params, config, context_, 0).OK());

    // Even positions rotate by pi/2; odd positions are identity. The indexer uses -pi/2.
    std::vector<float> cos_sin(kMaxPosition * kRopeDim, 0.0f), indexer_cos_sin(cos_sin.size(), 0.0f);
    for (int p = 0; p < kMaxPosition; ++p) {
      std::fill_n(cos_sin.begin() + p * kRopeDim + (p % 2 ? 0 : kRopeDim / 2), kRopeDim / 2, 1.0f);
      std::fill_n(indexer_cos_sin.begin() + p * kRopeDim + kRopeDim / 2, kRopeDim / 2, -1.0f);
    }
    Memcpy(cos_sin_.GetPtr<void>(), cos_sin.data(), cos_sin_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Memcpy(indexer_cos_sin_.GetPtr<void>(), indexer_cos_sin.data(), indexer_cos_sin_.GetTotalBytes(),
           MEMCPY_HOST_TO_DEVICE);
    std::vector<float> weights(kHeadDim);
    for (int h = 0; h < kHeadDim; ++h) weights[h] = h % 2 ? 0.5f : 1.0f;
    norm_ = Upload(ToBf16(weights), TYPE_BF16, {kHeadDim});
    cache_ = Upload(std::vector<uint16_t>(kBlocks * kBlockStride, 0), TYPE_BF16, {kBlocks, kBlockStride});
    cache_ptr_ = Tensor(LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(1 + 2 * (layer_idx + 1))});
    std::fill_n(cache_ptr_.GetPtr<void*>(), cache_ptr_.GetElementNumber(), nullptr);
    cache_ptr_.GetPtr<int64_t>()[0] = kBlocks;
    cache_ptr_.GetPtr<void*>()[1 + 2 * layer_idx] = cache_.GetPtr<void>();
  }

  template <typename T>
  Tensor Upload(const std::vector<T>& values, DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(LOCATION_DEVICE, dtype, shape);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  template <typename T>
  std::vector<T> Download(const Tensor& tensor) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<T> values(tensor.GetTotalBytes() / sizeof(T));
    Memcpy(values.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    return values;
  }

  Tensor UploadState(const std::vector<float>& values, DataType dtype, const std::vector<size_t>& shape) {
    return dtype == TYPE_FP32 ? Upload(values, dtype, shape) : Upload(ToBf16(values), dtype, shape);
  }

  std::vector<float> DownloadState(const Tensor& tensor) {
    if (tensor.dtype == TYPE_FP32) return Download<float>(tensor);
    const auto bits = Download<uint16_t>(tensor);
    std::vector<float> values(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) values[i] = kunlun_host::HalfToFp32<bfloat16>(bits[i]);
    return values;
  }

  void WriteState(const Tensor& tensor, const std::vector<float>& values) {
    if (tensor.dtype == TYPE_FP32) {
      Memcpy(tensor.GetPtr<void>(), values.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    } else {
      const auto bits = ToBf16(values);
      Memcpy(tensor.GetPtr<void>(), bits.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    }
  }

  void ExpectCache(const std::vector<float>& rotated, int slot, int page_size) {
    const size_t offset = slot / page_size * kBlockStride + slot % page_size * rotated.size();
    std::vector<uint16_t> expected(kBlocks * kBlockStride, 0);
    for (size_t h = 0; h < rotated.size(); ++h) {
      // Convert the FP32 RoPE result directly to Kunlun's XBF16 cache (FP16 bit layout).
      expected[offset + h] = kunlun_host::Fp32ToHalf<float16>(rotated[h]);
    }
    EXPECT_EQ(Download<uint16_t>(cache_), expected);
  }

  void ExpectIndexerCacheFp32(const std::vector<float>& rotated, int slot, int page_size) {
    const size_t offset = slot / page_size * kBlockStride + slot % page_size * rotated.size();
    const auto cache = Download<uint16_t>(cache_);
    for (size_t i = 0; i < cache.size(); ++i) {
      if (i >= offset && i < offset + rotated.size()) {
        const float expected = rotated[i - offset];
        // The FP32 indexer converts directly to XBF16's FP16 layout at the final store.
        EXPECT_NEAR(kunlun_host::HalfToFp32<float16>(cache[i]), expected, 2e-6f + std::abs(expected) * 0.0005f);
      } else {
        EXPECT_EQ(cache[i], 0);
      }
    }
  }

  std::shared_ptr<Context> context_;
  Tensor cos_sin_, indexer_cos_sin_, norm_, cache_, cache_ptr_;
  CompressorLayer layer_;
};

TEST_F(CompressorLayerTest, C1KeepsNormalizedLatentAndStoresRotatedKv) {
  ASSERT_NO_FATAL_FAILURE(Init(1));
  std::vector<float> input(kHeadDim), expected(kHeadDim);
  for (int h = 0; h < kHeadDim; ++h) {
    input[h] = h % 2 ? -4.0f : 2.0f;
    expected[h] = (h % 2 ? -2.0f : 2.0f) / std::sqrt(10.0f + kEps);
  }
  Tensor kv = Upload(ToBf16(input), TYPE_BF16, {1, kHeadDim});
  Tensor positions = Upload<int64_t>({0}, TYPE_INT64, {1});
  Tensor slots = Upload<int64_t>({5}, TYPE_INT64, {1});
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {kHeadDim});

  ASSERT_TRUE(layer_.ForwardC1(&kv, &norm_, &positions, &cache_ptr_, &slots, &output).OK());
  EXPECT_EQ(output.shape, (std::vector<size_t>{1, kHeadDim}));
  EXPECT_EQ(Download<uint16_t>(output), ToBf16(expected));
  // RoPE consumes the BF16 normalized latent, with no extra BF16 rounding after rotation.
  ExpectCache(RotateTail(DownloadState(output)), 5, kBlockSize);
}

class CompressorC2LayerTest : public CompressorLayerTest, public testing::WithParamInterface<DataType> {};

TEST_P(CompressorC2LayerTest, PreparedMetaCompletesPairAcrossForwardSteps) {
  const DataType dtype = GetParam();
  // Layer 1 reuses KV; layer 2 is the second C2 source, so its state offset is nonzero.
  constexpr int kLayerIdx = 2, kSourceLayers = 2;
  ASSERT_NO_FATAL_FAILURE(Init(2, kLayerIdx, dtype));
  RuntimeConfig runtime;
  runtime.max_batch_size = 1;
  runtime.max_step_token_num = 1;
  runtime.max_pp_batch_num = 2;
  runtime.attn_backend_config.block_token_num = kBlockSize;
  runtime.compressor_config.state_dtype = dtype;
  BaseModelConfig model;
  model.num_layer = 3;
  model.size_per_head = kHeadDim;
  Dsv4AttnConfig v4;
  v4.compress_ratios = {2, 2, 2};
  Dsv41AttnConfig v41;
  v41.kv_source_layer_ids = {0, 2};
  model.dsv4_attn = &v4;
  model.dsv41_attn = &v41;
  PipelineConfig pipeline;
  pipeline.lower_layer_idx = 0;
  pipeline.upper_layer_idx = 2;
  CompressorStateTestLayout layout(model, pipeline, runtime);
  auto state_layout = layout.GetBlockCacheLayout("C2-state");
  CompressorMeta meta;
  meta.Init(runtime, model, 3, 0, layout);
  CompressorSlotResource slots;
  slots.Init(runtime);
  constexpr int64_t kReqId = 10;
  // Exercise the final request slot, including capacity reserved for other PP batches.
  const int slot = static_cast<int>(runtime.SlotPoolCapacity()) - 1;
  ASSERT_TRUE(slots.AllocWithSlot(kReqId, slot));
  CompressorBatchMeta batch;
  std::vector<ForwardRequest> requests(1);
  requests[0].req_id = kReqId;
  requests[0].infer_stage = InferStage::kDecode;
  requests[0].atb_kv_cache_base_blk_ids = {1};
  Tensor state;
  std::vector<float> expected_state;
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {kHeadDim});

  // The even token is parked in one forward; the next forward completes the pair.
  for (int step = 0; step < 2; ++step) {
    SCOPED_TRACE(step);
    std::vector<float> input(2 * kHeadDim, step == 0 ? 0.0f : std::log(3.0f));
    for (int h = 0; h < kHeadDim; ++h) input[h] = (h + step) % 2 ? 3.0f : 1.0f;
    Tensor kv_score = UploadState(input, dtype, {1, 2 * kHeadDim});
    if (dtype == TYPE_BF16) {
      const auto bits = ToBf16(input);
      for (size_t i = 0; i < input.size(); ++i) input[i] = kunlun_host::HalfToFp32<bfloat16>(bits[i]);
    }
    requests[0].forwarding_tokens = std::make_shared<std::vector<int>>(3 + step, 1);
    requests[0].kv_cached_token_num = 2 + step;
    meta.ResetCursor();
    meta.Partition(requests, 0, batch);
    meta.Prepare(batch, &slots, context_->device->GetPrimaryComputeStream());
    ASSERT_TRUE(batch.prepared);
    ASSERT_EQ(batch.token_num, 1u);
    ASSERT_EQ(batch.ring_size, ComputeC2RingSize());
    ASSERT_EQ(batch.state_blocks, runtime.SlotPoolCapacity() * kSourceLayers);
    EXPECT_EQ(Download<int64_t>(batch.positions_tensor), (std::vector<int64_t>{2 + step}));
    EXPECT_EQ(Download<int64_t>(batch.state_slot_tensor),
              (std::vector<int64_t>{slot * kSourceLayers * batch.ring_size + (2 + step) % batch.ring_size}));
    EXPECT_EQ(Download<int64_t>(batch.c2_out_loc_tensor), (std::vector<int64_t>{step == 0 ? -1 : 3}));
    EXPECT_EQ(Download<int32_t>(batch.query_start_loc_tensor), (std::vector<int32_t>{0, 1}));
    EXPECT_EQ(Download<int32_t>(batch.token_to_req_tensor), (std::vector<int32_t>{0}));
    auto* base = static_cast<uint8_t*>(batch.layer_state_ptr_tensor.GetPtr<void*>()[0]);
    auto* layer_base = static_cast<uint8_t*>(batch.layer_state_ptr_tensor.GetPtr<void*>()[kLayerIdx]);
    ASSERT_EQ(state_layout->GetBlockCacheSize(), kSourceLayers * 2 * kHeadDim * GetTypeSize(dtype));
    ASSERT_EQ(layer_base - base, batch.ring_size * 2 * kHeadDim * GetTypeSize(dtype));
    if (step == 0) {
      state = Tensor(LOCATION_DEVICE, dtype, {static_cast<size_t>(batch.state_blocks), batch.ring_size, 2 * kHeadDim},
                     base);
      expected_state.assign(state.GetElementNumber(), -123.0f);
      WriteState(state, expected_state);
    } else {
      ASSERT_EQ(base, state.GetPtr<uint8_t>());
    }
    ASSERT_TRUE(layer_.ForwardC2Decode(&kv_score, &norm_, &cache_ptr_, batch, &output).OK());
    if (step == 0) {
      EXPECT_EQ(Download<uint16_t>(cache_), std::vector<uint16_t>(kBlocks * kBlockStride, 0));
    }
    // Only this request's second source layer may change; all other rows retain sentinels.
    const size_t row = (slot * kSourceLayers + 1) * batch.ring_size + (2 + step) % batch.ring_size;
    std::copy(input.begin(), input.end(), expected_state.begin() + row * 2 * kHeadDim);
    EXPECT_EQ(DownloadState(state), expected_state);
  }

  // Reference uses the selected storage dtype, including BF16 rounding of the gate score.
  const float gate = dtype == TYPE_FP32
                         ? std::log(3.0f)
                         : kunlun_host::HalfToFp32<bfloat16>(kunlun_host::Fp32ToBf16Rounded(std::log(3.0f)));
  const float weight1 = std::exp(gate) / (1.0f + std::exp(gate));
  const float even = 1.0f + 2.0f * weight1, odd = 3.0f - 2.0f * weight1;
  const float inv = 1.0f / std::sqrt((even * even + odd * odd) / 2.0f + kEps);
  std::vector<float> expected(kHeadDim);
  for (int h = 0; h < kHeadDim; ++h) expected[h] = (h % 2 ? odd * 0.5f : even) * inv;
  EXPECT_EQ(output.shape, (std::vector<size_t>{1, kHeadDim}));
  EXPECT_EQ(Download<uint16_t>(output), ToBf16(expected));
  // Position 3 must use the pair's starting position 2 for RoPE.
  ExpectCache(RotateTail(DownloadState(output)), 3, kBlockSize / 2);
}

TEST_P(CompressorC2LayerTest, PcpPoolingAndRestoredRingMatchFullPrefill) {
  const DataType dtype = GetParam();
  ASSERT_NO_FATAL_FAILURE(Init(2, 0, dtype));
  constexpr size_t kRows = 6;
  constexpr size_t kWidth = 2 * kHeadDim;
  std::vector<float> input(kRows * kWidth, 0.0f);
  for (size_t row = 0; row < kRows; ++row) {
    for (int d = 0; d < kHeadDim; ++d) {
      input[row * kWidth + d] = static_cast<float>((row + d) % 7);
      input[row * kWidth + kHeadDim + d] = 0.125f * static_cast<float>(row);
    }
  }
  Tensor scores = UploadState(input, dtype, {kRows, kWidth});
  Tensor projected = Upload(ToBf16(input), TYPE_BF16, {kRows, kWidth});
  const std::vector<float> initial_state(2 * kWidth, -123.0f);
  Tensor state = UploadState(initial_state, dtype, {2, kWidth});
  CompressorBatchMeta meta;
  meta.token_num = kRows;
  meta.ring_size = 2;
  meta.state_blocks = 1;
  meta.layer_state_ptr_tensor = Tensor(LOCATION_HOST, TYPE_INT64, {1});
  meta.layer_state_ptr_tensor.GetPtr<void*>()[0] = state.GetPtr<void>();
  meta.positions_tensor = Upload<int64_t>({0, 1, 2, 3, 4, 5}, TYPE_INT64, {kRows});
  meta.state_slot_tensor = Upload<int64_t>({0, 1, 0, 1, 0, 1}, TYPE_INT64, {kRows});
  meta.query_start_loc_tensor = Upload<int32_t>({0, kRows}, TYPE_INT32, {2});
  meta.token_to_req_tensor = Upload(std::vector<int32_t>(kRows, 0), TYPE_INT32, {kRows});
  meta.pcp_state_copies = Upload<int64_t>({4, 0, 5, 1}, TYPE_INT64, {2, 2});
  Tensor reference(LOCATION_DEVICE, TYPE_BF16, {kRows, kHeadDim});
  ASSERT_TRUE(layer_.PoolC2(scores, norm_, meta, reference).OK());
  const auto reference_output = Download<uint16_t>(reference);
  const auto reference_state = DownloadState(state);

  for (size_t rank = 0; rank < 2; ++rank) {
    SCOPED_TRACE(rank);
    WriteState(state, initial_state);
    C2PcpRange range;
    range.begin = rank == 0 ? 0 : 2;
    range.count = rank == 0 ? 3 : 4;
    range.query_start_loc = Upload<int32_t>({0, static_cast<int32_t>(range.count)}, TYPE_INT32, {2});
    range.token_to_req = Upload(std::vector<int32_t>(range.count, 0), TYPE_INT32, {range.count});
    Tensor shard_scores = scores.GetView({range.count, kWidth}, range.begin * kWidth);
    Tensor shard_output(LOCATION_DEVICE, TYPE_BF16, {range.count, kHeadDim});
    ASSERT_TRUE(layer_.PoolC2(shard_scores, norm_, meta, shard_output, &range).OK());
    ASSERT_TRUE(layer_.RestorePcpC2State(projected, meta).OK());
    auto local = Download<uint16_t>(shard_output);
    for (size_t row = 3 * rank; row < 3 * (rank + 1); ++row) {
      if ((row & 1) == 0) continue;
      const auto expected = reference_output.begin() + row * kHeadDim;
      EXPECT_TRUE(std::equal(expected, expected + kHeadDim, local.begin() + (row - range.begin) * kHeadDim));
    }
    EXPECT_EQ(DownloadState(state), reference_state);
  }
}

TEST_P(CompressorC2LayerTest, MixedBatchMatchesSeparateRequests) {
  const DataType dtype = GetParam();
  ASSERT_NO_FATAL_FAILURE(Init(2, 0, dtype));
  // Request 0 prefills positions 0..3 (wrapping the ring); request 1 decodes a parked pair at 3.
  // Two source layers per request: this invocation reads only layer 0's ring.
  std::vector<float> initial_state(2 * 2 * 2 * 2 * kHeadDim, 0.0f);
  std::fill_n(initial_state.begin() + 8 * kHeadDim, kHeadDim, 2.0f);
  Tensor state = UploadState(initial_state, dtype, {2, 2, 2, 2 * kHeadDim});
  Tensor state_ptr(LOCATION_HOST, TYPE_INT64, {1});
  state_ptr.GetPtr<void*>()[0] = state.GetPtr<void>();
  std::vector<float> input(5 * 2 * kHeadDim, 0.0f);
  for (int t = 0; t < 5; ++t) {
    for (int h = 0; h < kHeadDim; ++h) input[t * 2 * kHeadDim + h] = (h % 2 ? 1.0f : 2.0f) + t;
  }
  Tensor scores = UploadState(input, dtype, {5, 2 * kHeadDim});
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {5, kHeadDim});
  CompressorBatchMeta batch;
  batch.positions_tensor = Upload<int64_t>({0, 1, 2, 3, 3}, TYPE_INT64, {5});
  batch.state_slot_tensor = Upload<int64_t>({0, 1, 0, 1, 5}, TYPE_INT64, {5});
  batch.c2_out_loc_tensor = Upload<int64_t>({-1, 0, -1, 1, 3}, TYPE_INT64, {5});
  batch.query_start_loc_tensor = Upload<int32_t>({0, 4, 5}, TYPE_INT32, {3});
  batch.token_to_req_tensor = Upload<int32_t>({0, 0, 0, 0, 1}, TYPE_INT32, {5});
  batch.layer_state_ptr_tensor = state_ptr;
  batch.state_blocks = 4;
  batch.token_num = 5;
  ASSERT_TRUE(layer_.ForwardC2Decode(&scores, &norm_, &cache_ptr_, batch, &output).OK());
  const auto mixed_output = Download<uint16_t>(output);
  const auto mixed_state = DownloadState(state);
  const auto mixed_cache = Download<uint16_t>(cache_);

  WriteState(state, initial_state);
  const std::vector<uint16_t> empty_cache(kBlocks * kBlockStride, 0);
  Memcpy(cache_.GetPtr<void>(), empty_cache.data(), cache_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  for (int req = 0; req < 2; ++req) {
    const size_t offset = req == 0 ? 0 : 4, count = req == 0 ? 4 : 1;
    auto single = batch;
    single.positions_tensor = batch.positions_tensor.GetView({count}, offset);
    single.state_slot_tensor = batch.state_slot_tensor.GetView({count}, offset);
    single.c2_out_loc_tensor = batch.c2_out_loc_tensor.GetView({count}, offset);
    single.query_start_loc_tensor = Upload<int32_t>({0, static_cast<int32_t>(count)}, TYPE_INT32, {2});
    single.token_to_req_tensor = Upload(std::vector<int32_t>(count, 0), TYPE_INT32, {count});
    single.token_num = count;
    Tensor score_view = scores.GetView({count, 2 * kHeadDim}, offset * 2 * kHeadDim);
    Tensor output_view = output.GetView({count, kHeadDim}, offset * kHeadDim);
    ASSERT_TRUE(layer_.ForwardC2Decode(&score_view, &norm_, &cache_ptr_, single, &output_view).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }
  const auto separate_output = Download<uint16_t>(output);
  // Completed pairs publish latents; an open pair's output is not consumed.
  for (int t : {1, 3, 4}) {
    EXPECT_EQ(
        std::vector<uint16_t>(mixed_output.begin() + t * kHeadDim, mixed_output.begin() + (t + 1) * kHeadDim),
        std::vector<uint16_t>(separate_output.begin() + t * kHeadDim, separate_output.begin() + (t + 1) * kHeadDim));
  }
  EXPECT_EQ(mixed_state, DownloadState(state));
  EXPECT_EQ(mixed_cache, Download<uint16_t>(cache_));
}

INSTANTIATE_TEST_SUITE_P(StateDtypes, CompressorC2LayerTest, testing::Values(TYPE_BF16, TYPE_FP32));

TEST_F(CompressorLayerTest, IndexerStoreUsesIndexerRopeInPlace) {
  ASSERT_NO_FATAL_FAILURE(Init(1));
  constexpr int kIndexHeadDim = 128;
  std::vector<float> input(kIndexHeadDim), expected(kIndexHeadDim);
  for (int h = 0; h < kIndexHeadDim; ++h) {
    input[h] = h % 2 ? -4.0f : 2.0f;
    expected[h] = (h % 2 ? -2.0f : 2.0f) / std::sqrt(10.0f + kEps);
  }
  Tensor key = Upload(ToBf16(input), TYPE_BF16, {1, kIndexHeadDim});
  Tensor norm = norm_.GetView({kIndexHeadDim});
  Tensor positions = Upload<int64_t>({1}, TYPE_INT64, {1});
  Tensor slots = Upload<int64_t>({5}, TYPE_INT64, {1});

  ASSERT_TRUE(layer_.ForwardIndexerStore(&key, &norm, kEps, &positions, &cache_ptr_, &slots).OK());
  expected = RotateTail(expected, /*inverse=*/true);
  EXPECT_EQ(Download<uint16_t>(key), ToBf16(expected));
  ExpectIndexerCacheFp32(expected, 5, kBlockSize);
}

TEST_F(CompressorLayerTest, IndexerStoreC2KeepsNegativeSlotScratchAndLayerOffset) {
  ASSERT_NO_FATAL_FAILURE(Init(2, /*layer_idx=*/1));
  constexpr int kIndexHeadDim = 128;
  std::vector<float> input(2 * kIndexHeadDim), expected(input.size());
  for (size_t h = 0; h < input.size(); ++h) {
    input[h] = h % 2 ? -4.f : 2.f;
    expected[h] = (h % 2 ? -2.f : 2.f) / std::sqrt(10.f + kEps);
  }
  Tensor key = Upload(ToBf16(input), TYPE_BF16, {2, kIndexHeadDim});
  Tensor norm = norm_.GetView({kIndexHeadDim});
  Tensor positions = Upload<int64_t>({0, 2}, TYPE_INT64, {2});
  Tensor slots = Upload<int64_t>({-1, 3}, TYPE_INT64, {2});
  ASSERT_TRUE(layer_.ForwardIndexerStore(&key, &norm, kEps, &positions, &cache_ptr_, &slots).OK());
  std::vector<float> rotated;
  for (int t = 0; t < 2; ++t) {
    std::vector<float> row(expected.begin() + t * kIndexHeadDim, expected.begin() + (t + 1) * kIndexHeadDim);
    row = RotateTail(row, /*inverse=*/true);
    rotated.insert(rotated.end(), row.begin(), row.end());
  }
  EXPECT_EQ(Download<uint16_t>(key), ToBf16(rotated));
  ExpectIndexerCacheFp32(std::vector<float>(rotated.begin() + kIndexHeadDim, rotated.end()), 3, kBlockSize / 2);
}

TEST_F(CompressorLayerTest, IndexerStoreEmptyBatchKeepsCache) {
  ASSERT_NO_FATAL_FAILURE(Init(1));
  Tensor key(LOCATION_DEVICE, TYPE_BF16, {0, 128});
  Tensor positions(LOCATION_DEVICE, TYPE_INT64, {0});
  Tensor slots(LOCATION_DEVICE, TYPE_INT64, {0});
  Tensor norm = norm_.GetView({128});
  ASSERT_TRUE(layer_.ForwardIndexerStore(&key, &norm, kEps, &positions, &cache_ptr_, &slots).OK());
  EXPECT_EQ(Download<uint16_t>(cache_), std::vector<uint16_t>(kBlocks * kBlockStride, 0));
}

}  // namespace
}  // namespace ksana_llm
