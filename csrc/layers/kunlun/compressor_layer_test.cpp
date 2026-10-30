/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/compressor_layer.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/position_encoding.h"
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

class CompressorLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
  }

  void Init(uint32_t ratio) {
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
                                          0,  // layer_idx
                                          ROPE,
                                          10000.0f,
                                          cos_sin_.GetPtr<void>(),
                                          indexer_cos_sin_.GetPtr<void>(),
                                          scaling,
                                          kMaxPosition,
                                          kBlockSize,
                                          int64_t{kBlockStride * sizeof(uint16_t)},
                                          TYPE_BF16,
                                          TYPE_FP32};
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
    cache_ptr_ = Tensor(LOCATION_HOST, TYPE_INT64, {3});
    cache_ptr_.GetPtr<int64_t>()[0] = kBlocks;
    cache_ptr_.GetPtr<void*>()[1] = cache_.GetPtr<void>();
    cache_ptr_.GetPtr<void*>()[2] = nullptr;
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

  void ExpectCache(const std::vector<float>& rotated, int slot, int page_size) {
    const size_t offset = slot / page_size * kBlockStride + slot % page_size * rotated.size();
    std::vector<uint16_t> expected(kBlocks * kBlockStride, 0);
    for (size_t h = 0; h < rotated.size(); ++h) {
      // Kunlun's XBF16 cache uses the FP16 bit layout after BF16 rounding.
      expected[offset + h] = kunlun_host::Fp32ToHalf<float16>(
          kunlun_host::HalfToFp32<bfloat16>(kunlun_host::Fp32ToBf16Rounded(rotated[h])));
    }
    EXPECT_EQ(Download<uint16_t>(cache_), expected);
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
  ExpectCache(RotateTail(expected), 5, kBlockSize);
}

TEST_F(CompressorLayerTest, C2CompletesPrefillPairDuringDecode) {
  ASSERT_NO_FATAL_FAILURE(Init(2));
  constexpr uint32_t kRingSize = 2;
  Tensor state = Upload(std::vector<float>(kRingSize * 2 * kHeadDim, 0.0f), TYPE_FP32, {kRingSize, 2 * kHeadDim});
  Tensor state_ptr(LOCATION_HOST, TYPE_INT64, {1});
  state_ptr.GetPtr<void*>()[0] = state.GetPtr<void>();
  Tensor query_starts = Upload<int32_t>({0, 1}, TYPE_INT32, {2});
  Tensor token_to_req = Upload<int32_t>({0}, TYPE_INT32, {1});
  layer_.SetKunlunRequestGeometry(&query_starts, &token_to_req, 1);
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {kHeadDim});

  for (int step = 0; step < 2; ++step) {
    SCOPED_TRACE(step);
    std::vector<float> input(2 * kHeadDim, step == 0 ? 0.0f : std::log(3.0f));
    for (int h = 0; h < kHeadDim; ++h) input[h] = (h + step) % 2 ? 3.0f : 1.0f;
    Tensor kv_score = Upload(input, TYPE_FP32, {1, 2 * kHeadDim});
    Tensor positions = Upload<int64_t>({2 + step}, TYPE_INT64, {1});
    Tensor indices = Upload<int64_t>({step}, TYPE_INT64, {1});
    Tensor slots = Upload<int64_t>({step == 0 ? -1 : 3}, TYPE_INT64, {1});
    if (step == 0) {
      ASSERT_TRUE(layer_
                      .ForwardC2Prefill(&kv_score, &positions, &indices, &state_ptr, kRingSize, &norm_, &cache_ptr_,
                                        &slots, &output)
                      .OK());
      EXPECT_EQ(Download<uint16_t>(cache_), std::vector<uint16_t>(kBlocks * kBlockStride, 0));
      const auto saved = Download<float>(state);
      EXPECT_EQ(std::vector<float>(saved.begin(), saved.begin() + input.size()), input);
    } else {
      ASSERT_TRUE(layer_
                      .ForwardC2Decode(&kv_score, &positions, &indices, &state_ptr, kRingSize, &norm_, &cache_ptr_,
                                       &slots, &output)
                      .OK());
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
    }
  }

  // Scores 0 and log(3) give pooling weights 1/4 and 3/4, followed by weighted RMSNorm.
  std::vector<float> expected(kHeadDim);
  for (int h = 0; h < kHeadDim; ++h) expected[h] = (h % 2 ? 0.75f : 2.5f) / std::sqrt(4.25f + kEps);
  EXPECT_EQ(output.shape, (std::vector<size_t>{1, kHeadDim}));
  EXPECT_EQ(Download<uint16_t>(output), ToBf16(expected));
  // Position 3 must use the pair's starting position 2 for RoPE.
  ExpectCache(RotateTail(expected), 3, kBlockSize / 2);
}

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
  ExpectCache(expected, 5, kBlockSize);
}

}  // namespace
}  // namespace ksana_llm
