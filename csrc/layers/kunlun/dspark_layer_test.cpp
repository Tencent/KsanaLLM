/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/dspark_layer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "test.h"

namespace ksana_llm {
namespace {

class DSparkLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    ASSERT_TRUE(layer_.Init({}, config, context_, 0).OK());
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

  std::shared_ptr<Context> context_;
  DSparkLayer layer_;
};

TEST_F(DSparkLayerTest, CaptureMeanPreservesOtherLayers) {
  constexpr size_t kTokens = 2, kHcMult = 4, kHidden = 8, kPitch = 3 * kHidden;
  std::vector<uint16_t> input(kTokens * kHcMult * kHidden);
  std::vector<uint16_t> expected(kTokens * kPitch, kunlun_host::Fp32ToBf16Rounded(-1.0f));
  Tensor output = Upload(expected, TYPE_BF16, {kTokens, kPitch});
  for (size_t t = 0; t < kTokens; ++t) {
    for (size_t h = 0; h < kHidden; ++h) {
      for (size_t m = 0; m < kHcMult; ++m) {
        input[(t * kHcMult + m) * kHidden + h] = kunlun_host::Fp32ToBf16Rounded(t + h + m);
      }
      expected[t * kPitch + kHidden + h] = kunlun_host::Fp32ToBf16Rounded(t + h + 1.5f);
    }
  }
  Tensor source = Upload(input, TYPE_BF16, {kTokens, kHcMult, kHidden});

  // Capture into the middle layer of each token row.
  ASSERT_TRUE(layer_
                  .ForwardCaptureMeanReduce(output.GetPtr<uint16_t>() + kHidden, source.GetPtr<void>(), kTokens,
                                            kHcMult, kHidden, kPitch * sizeof(uint16_t))
                  .OK());
  EXPECT_EQ(Download<uint16_t>(output), expected);
}

TEST_F(DSparkLayerTest, ConfidenceUsesPreNormHiddenAndMarkovWithStridedOutput) {
  for (const size_t hidden : {size_t{17}, size_t{5120}}) {
    constexpr size_t rank = 256, batch = 4, stride = 5;
    const std::vector<uint32_t> ids = {3, 0, 3, 1};
    std::vector<uint16_t> features(batch * hidden), embed(batch * rank), weights(hidden + rank);
    for (size_t i = 0; i < weights.size(); ++i)
      weights[i] = kunlun_host::Fp32ToBf16Rounded((static_cast<int>(i % 13) - 6) / 128.0f);
    for (size_t i = 0; i < features.size(); ++i)
      features[i] = kunlun_host::Fp32ToBf16Rounded((static_cast<int>(i % 17) - 8) / 16.0f);
    for (size_t i = 0; i < embed.size(); ++i)
      embed[i] = kunlun_host::Fp32ToBf16Rounded((static_cast<int>(i % 7) - 3) / 8.0f);
    Tensor h = Upload(features, TYPE_BF16, {batch, hidden});
    Tensor table = Upload(embed, TYPE_BF16, {batch, rank});
    Tensor tokens = Upload(ids, TYPE_UINT32, {batch});
    Tensor e(LOCATION_DEVICE, TYPE_BF16, {batch, rank});
    Tensor w = Upload(weights, TYPE_BF16, {hidden + rank, 1});
    Tensor out = Upload(std::vector<float>(batch * stride, -7.0f), TYPE_FP32, {batch, stride});
    ASSERT_TRUE(layer_
                    .ForwardMarkovEmbedConfidence(e.GetPtr<void>(), out.GetPtr<float>() + 2, tokens.GetPtr<uint32_t>(),
                                                  h.GetPtr<void>(), table.GetPtr<void>(), w.GetPtr<void>(), batch,
                                                  hidden, rank, batch, stride)
                    .OK());
    const auto result = Download<float>(out);
    const auto actual_embed = Download<uint16_t>(e);
    for (size_t row = 0; row < batch; ++row) {
      double dot = 0;
      for (size_t i = 0; i < hidden; ++i)
        dot += kunlun_host::HalfToFp32<bfloat16>(features[row * hidden + i]) *
               kunlun_host::HalfToFp32<bfloat16>(weights[i]);
      for (size_t i = 0; i < rank; ++i) {
        EXPECT_EQ(actual_embed[row * rank + i], embed[ids[row] * rank + i]);
        dot += kunlun_host::HalfToFp32<bfloat16>(embed[ids[row] * rank + i]) *
               kunlun_host::HalfToFp32<bfloat16>(weights[hidden + i]);
      }
      for (size_t p = 0; p < stride; ++p) {
        if (p == 2)
          EXPECT_NEAR(result[row * stride + p], 1.0 / (1.0 + std::exp(-dot)), 2e-5);
        else
          EXPECT_EQ(result[row * stride + p], -7.0f);
      }
    }
  }
}

TEST_F(DSparkLayerTest, ConfidenceSigmoidRemainsFiniteForExtremeLogits) {
  Tensor h =
      Upload(std::vector<uint16_t>{kunlun_host::Fp32ToBf16Rounded(1000.0f), kunlun_host::Fp32ToBf16Rounded(-1000.0f)},
             TYPE_BF16, {2, 1});
  Tensor table = Upload(std::vector<uint16_t>{0, 0}, TYPE_BF16, {2, 1});
  Tensor tokens = Upload(std::vector<uint32_t>{1, 0}, TYPE_UINT32, {2});
  Tensor e(LOCATION_DEVICE, TYPE_BF16, {2, 1});
  Tensor w = Upload(std::vector<uint16_t>{kunlun_host::Fp32ToBf16Rounded(1.0f), 0}, TYPE_BF16, {2, 1});
  Tensor out(LOCATION_DEVICE, TYPE_FP32, {2});
  ASSERT_TRUE(layer_
                  .ForwardMarkovEmbedConfidence(e.GetPtr<void>(), out.GetPtr<float>(), tokens.GetPtr<uint32_t>(),
                                                h.GetPtr<void>(), table.GetPtr<void>(), w.GetPtr<void>(), 2, 1, 1, 2, 1)
                  .OK());
  EXPECT_EQ(Download<float>(out), std::vector<float>({1.0f, 0.0f}));
}

TEST_F(DSparkLayerTest, MarkovLookupSelectsTokenRows) {
  constexpr size_t kVocab = 4, kHidden = 8;
  const std::vector<uint32_t> ids = {3, 0, 3};
  std::vector<uint16_t> table(kVocab * kHidden), expected;
  for (size_t i = 0; i < table.size(); ++i) table[i] = kunlun_host::Fp32ToBf16Rounded(i * 0.25f);
  for (uint32_t id : ids) {
    expected.insert(expected.end(), table.begin() + id * kHidden, table.begin() + (id + 1) * kHidden);
  }
  Tensor embeddings = Upload(table, TYPE_BF16, {kVocab, kHidden});
  Tensor tokens = Upload(ids, TYPE_UINT32, {ids.size()});
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {ids.size(), kHidden});

  ASSERT_TRUE(layer_
                  .ForwardMarkovEmbedConfidence(output.GetPtr<void>(), nullptr, tokens.GetPtr<uint32_t>(), nullptr,
                                                embeddings.GetPtr<void>(), nullptr, ids.size(), 0, kHidden, kVocab, 1)
                  .OK());
  EXPECT_EQ(Download<uint16_t>(output), expected);
}

TEST_F(DSparkLayerTest, LogitsAddProducesFp32) {
  constexpr size_t kBatch = 2, kVocab = 5;
  std::vector<uint16_t> logits(kBatch * kVocab), bias(logits.size());
  std::vector<float> expected(logits.size());
  for (size_t i = 0; i < logits.size(); ++i) {
    logits[i] = kunlun_host::Fp32ToBf16Rounded(static_cast<float>(i) - 4.0f);
    bias[i] = kunlun_host::Fp32ToBf16Rounded((i + 1) / 256.0f);
    expected[i] = kunlun_host::HalfToFp32<bfloat16>(logits[i]) + kunlun_host::HalfToFp32<bfloat16>(bias[i]);
  }
  Tensor input = Upload(logits, TYPE_BF16, {kBatch, kVocab});
  Tensor correction = Upload(bias, TYPE_BF16, {kBatch, kVocab});
  Tensor output(LOCATION_DEVICE, TYPE_FP32, {kBatch, kVocab});

  ASSERT_TRUE(
      layer_.ForwardLogitsAdd(input.GetPtr<void>(), correction.GetPtr<void>(), output.GetPtr<float>(), kBatch, kVocab)
          .OK());
  EXPECT_EQ(Download<float>(output), expected);
}

TEST_F(DSparkLayerTest, InjectKvNormalizesRotatesAndStoresPagedCache) {
  constexpr size_t kTokens = 2, kHidden = 512, kRope = 64, kBlockSize = 4, kBlocks = 2;
  constexpr size_t kBlockStride = (kBlockSize + 1) * kHidden;
  constexpr float kEps = 1e-6f;
  const std::vector<int32_t> slots = {5, 1};
  std::vector<uint16_t> input(kTokens * kHidden), weights(kHidden);
  for (size_t i = 0; i < input.size(); ++i) input[i] = kunlun_host::Fp32ToBf16Rounded(i < kHidden ? 2.0f : -2.0f);
  for (size_t h = 0; h < kHidden; ++h) weights[h] = kunlun_host::Fp32ToBf16Rounded(h % 2 ? 0.5f : 1.0f);
  // Position 0 is the identity; position 1 rotates each pair by pi/2.
  std::vector<float> cos_sin(2 * kRope, 0.0f);
  std::fill_n(cos_sin.begin(), kRope / 2, 1.0f);
  std::fill_n(cos_sin.begin() + kRope + kRope / 2, kRope / 2, 1.0f);
  Tensor kv = Upload(input, TYPE_BF16, {kTokens, kHidden});
  Tensor norm = Upload(weights, TYPE_BF16, {kHidden});
  Tensor positions = Upload<int64_t>({0, 1}, TYPE_INT64, {kTokens});
  Tensor rope = Upload(cos_sin, TYPE_FP32, {2, kRope});
  Tensor locations = Upload(slots, TYPE_INT32, {kTokens});
  Tensor cache = Upload(std::vector<uint16_t>(kBlocks * kBlockStride, 0), TYPE_BF16, {kBlocks, kBlockStride});

  ASSERT_TRUE(layer_
                  .ForwardInjectKV(kv.GetPtr<void>(), norm.GetPtr<void>(), cache.GetPtr<void>(),
                                   positions.GetPtr<int64_t>(), rope.GetPtr<void>(), locations.GetPtr<int32_t>(), kEps,
                                   kTokens, kBlockStride * sizeof(uint16_t), 2, TYPE_BF16, kBlocks)
                  .OK());
  const auto actual_kv = Download<uint16_t>(kv);
  const auto actual_cache = Download<uint16_t>(cache);
  std::vector<uint16_t> expected_cache(actual_cache.size(), 0);
  for (size_t t = 0; t < kTokens; ++t) {
    for (size_t h = 0; h < kHidden; ++h) {
      float expected = (t == 0 ? 2.0f : -2.0f) / std::sqrt(4.0f + kEps);
      if (t == 1 && h >= kHidden - kRope) {
        expected *= h % 2 ? 1.0f : -0.5f;
      } else {
        expected *= h % 2 ? 0.5f : 1.0f;
      }
      EXPECT_NEAR(kunlun_host::HalfToFp32<bfloat16>(actual_kv[t * kHidden + h]), expected, 1e-2f);
      const size_t offset = slots[t] / kBlockSize * kBlockStride + slots[t] % kBlockSize * kHidden + h;
      // Kunlun's XBF16 cache uses the FP16 bit layout.
      expected_cache[offset] =
          kunlun_host::Fp32ToHalf<float16>(kunlun_host::HalfToFp32<bfloat16>(kunlun_host::Fp32ToBf16Rounded(expected)));
    }
  }
  EXPECT_EQ(actual_cache, expected_cache);
}

}  // namespace
}  // namespace ksana_llm
