/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <xpu/refactor/xpukernel_aten.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "test.h"

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/dspark_kernels_launcher.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"

namespace ksana_llm {

class DSparkKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
  }

  // Keep the context and stream alive until process exit, as in the other Kunlun kernel fixtures.
  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  static XPUStream stream_;
  static xdnn::Context* ctx_;
};

XPUStream DSparkKernelTest::stream_ = nullptr;
xdnn::Context* DSparkKernelTest::ctx_ = nullptr;

TEST_F(DSparkKernelTest, EmptyInputsAreNoOps) {
  EXPECT_EQ(launch_dspark_capture_mean_reduce(nullptr, nullptr, 0, 4, 513, 1026, stream_), 0);
  EXPECT_EQ(launch_dspark_logits_add(nullptr, nullptr, nullptr, 0, 513, stream_), 0);
  EXPECT_EQ(launch_dspark_embed_confidence(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 5120, 256, 257, 5,
                                           stream_),
            0);
}

TEST_F(DSparkKernelTest, EmbedConfidenceRejectsInvalidLaunchArguments) {
  EXPECT_EQ(launch_dspark_embed_confidence(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, -1, 5120, 256, 257, 5,
                                           stream_),
            -1);
  uint16_t* bf16_ptr = reinterpret_cast<uint16_t*>(uintptr_t{1});
  float* out = reinterpret_cast<float*>(uintptr_t{1});
  uint32_t* ids = reinterpret_cast<uint32_t*>(uintptr_t{1});
  for (const auto& dims :
       {std::vector<int>{0, 256, 257, 5}, {5120, 0, 257, 5}, {5120, 256, 0, 5}, {5120, 256, 257, 0}}) {
    EXPECT_EQ(launch_dspark_embed_confidence(bf16_ptr, out, ids, bf16_ptr, bf16_ptr, bf16_ptr, 1, dims[0], dims[1],
                                             dims[2], dims[3], stream_),
              -1);
  }
  EXPECT_EQ(
      launch_dspark_embed_confidence(nullptr, out, ids, bf16_ptr, bf16_ptr, bf16_ptr, 1, 5120, 256, 257, 5, stream_),
      -1);
}

TEST_F(DSparkKernelTest, EmbedConfidencePreservesLookupAndStridedScores) {
  struct Shape {
    int batch, hidden, rank;
  };
  const Shape shapes[] = {{1, 5120, 256},    {24, 5120, 256},  {25, 5120, 256},  {48, 5120, 256},  {49, 5120, 256},
                          {96, 5120, 256},   {97, 5120, 256},  {192, 5120, 256}, {193, 5120, 256}, {384, 5120, 256},
                          {385, 5120, 256},  {511, 5120, 256}, {512, 5120, 256}, {577, 5120, 256}, {769, 5120, 256},
                          {1024, 5120, 256}, {1, 1, 1},        {13, 65, 17},     {24, 513, 4099},  {25, 4096, 128},
                          {48, 6145, 1537},  {49, 16387, 33},  {96, 17, 4099},   {97, 4096, 128},  {193, 17, 4099},
                          {385, 16387, 33}};
  constexpr int kVocab = 257, kStride = 5, kOffset = 2, kGuard = 32;
  std::mt19937 random(402);
  std::uniform_real_distribution<float> values(-1.f, 1.f);
  std::unique_ptr<xpytorch::xpu::api::Context> sdk_ctx(xpytorch::xpu::api::create_context());
  ASSERT_NE(sdk_ctx, nullptr);
  sdk_ctx->set_stream(stream_);
  for (const auto& [batch, hidden, rank] : shapes) {
    SCOPED_TRACE(testing::Message() << "batch=" << batch << " hidden=" << hidden << " rank=" << rank);
    std::vector<uint32_t> ids(batch);
    for (auto& id : ids) id = random() % kVocab;
    ids[0] = 0;
    if (batch > 1) ids[1] = kVocab - 1;
    if (batch > 2) ids[2] = ids[1];
    std::vector<uint16_t> features(batch * hidden), table(kVocab * rank), weights(hidden + rank);
    for (auto& value : features) value = kunlun_host::Fp32ToBf16Rounded(values(random));
    for (auto& value : table) value = kunlun_host::Fp32ToBf16Rounded(values(random));
    for (auto& value : weights) value = kunlun_host::Fp32ToBf16Rounded(values(random) / 32.f);
    std::vector<uint16_t> actual_embed(batch * rank + 2 * kGuard, 0x5a5a);
    std::vector<uint16_t> sdk_embed(batch * rank);
    std::vector<float> actual(batch * kStride + kOffset + kGuard, -7.f);
    xdnn::ctx_guard guard(ctx_);
    auto* d_ids = guard.alloc_l3_or_gm<uint32_t>(ids.size());
    auto* h = guard.alloc_l3_or_gm<uint16_t>(features.size());
    auto* t = guard.alloc_l3_or_gm<uint16_t>(table.size());
    auto* w = guard.alloc_l3_or_gm<uint16_t>(weights.size());
    auto* e = guard.alloc_l3_or_gm<uint16_t>(actual_embed.size());
    auto* ref_e = guard.alloc_l3_or_gm<uint16_t>(sdk_embed.size());
    auto* out = guard.alloc_l3_or_gm<float>(actual.size());
    ASSERT_TRUE(d_ids && h && t && w && e && ref_e && out);
    ASSERT_EQ(xpu_memcpy(d_ids, ids.data(), ids.size() * sizeof(uint32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(h, features.data(), features.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(t, table.data(), table.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(w, weights.data(), weights.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(e, actual_embed.data(), actual_embed.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(out, actual.data(), actual.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(launch_dspark_embed_confidence(e + kGuard, out + kOffset, d_ids, h, t, w, batch, hidden, rank, kVocab,
                                             kStride, stream_),
              0);
    // Use the SDK primitive behind XpuEmbeddingLookup with the same table and token IDs.
    ASSERT_EQ((xpytorch::xpu::api::embedding<::bfloat16, int32_t>(
                  sdk_ctx.get(), reinterpret_cast<const ::bfloat16*>(t), reinterpret_cast<const int32_t*>(d_ids),
                  reinterpret_cast<::bfloat16*>(ref_e), kVocab, rank, batch, -1)),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(actual_embed.data(), e, actual_embed.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(sdk_embed.data(), ref_e, sdk_embed.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(actual.data(), out, actual.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    for (int row = 0; row < batch; ++row) {
      double dot = 0;
      for (int i = 0; i < hidden; ++i)
        dot += static_cast<double>(kunlun_host::HalfToFp32<bfloat16>(features[row * hidden + i])) *
               kunlun_host::HalfToFp32<bfloat16>(weights[i]);
      for (int i = 0; i < rank; ++i) {
        const uint16_t expected = table[ids[row] * rank + i];
        EXPECT_EQ(actual_embed[kGuard + row * rank + i], expected);
        // Compare BF16 bits directly to catch lane order or conversion changes.
        EXPECT_EQ(actual_embed[kGuard + row * rank + i], sdk_embed[row * rank + i])
            << "row=" << row << " token_id=" << ids[row] << " column=" << i;
        dot += static_cast<double>(kunlun_host::HalfToFp32<bfloat16>(expected)) *
               kunlun_host::HalfToFp32<bfloat16>(weights[hidden + i]);
      }
      EXPECT_NEAR(actual[kOffset + row * kStride], 1. / (1. + std::exp(-dot)), 2e-5);
    }
    for (size_t i = 0; i < actual_embed.size(); ++i)
      if (i < kGuard || i >= kGuard + batch * rank) EXPECT_EQ(actual_embed[i], 0x5a5a);
    for (size_t i = 0; i < actual.size(); ++i)
      if (!(i >= kOffset && (i - kOffset) % kStride == 0 && (i - kOffset) / kStride < batch))
        EXPECT_EQ(actual[i], -7.f);
  }
}

TEST_F(DSparkKernelTest, CaptureRejectsUnsupportedHc) {
  EXPECT_EQ(launch_dspark_capture_mean_reduce(nullptr, nullptr, 1, 2, 513, 1026, stream_), -1);
}

TEST_F(DSparkKernelTest, CaptureMeanMatchesReference) {
  constexpr int kHcMult = 4, kHiddenDim = 513;
  constexpr int kRowStride = 3 * kHiddenDim + 7;  // Capture into the middle layer of each padded token row.
  // Select 128/256/512-element tiles; the last case also gives a core multiple tasks.
  for (int num_tokens : {1, 154, 385}) {
    SCOPED_TRACE(num_tokens);
    std::vector<uint16_t> input(num_tokens * kHcMult * kHiddenDim);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = kunlun_host::Fp32ToBf16Rounded(std::sin(i * 0.37f) * std::ldexp(1.0f, static_cast<int>(i % 9) - 4));
    }
    std::vector<uint16_t> actual(num_tokens * kRowStride, 0x5a5a), expected(actual);
    for (int t = 0; t < num_tokens; ++t) {
      for (int h = 0; h < kHiddenDim; ++h) {
        float sum = 0.0f;
        for (int m = 0; m < kHcMult; ++m) {
          sum += kunlun_host::HalfToFp32<bfloat16>(input[(t * kHcMult + m) * kHiddenDim + h]);
        }
        expected[t * kRowStride + kHiddenDim + h] = kunlun_host::Fp32ToBf16Rounded(sum / kHcMult);
      }
    }

    xdnn::ctx_guard guard(ctx_);
    auto* src = guard.alloc_l3_or_gm<uint16_t>(input.size());
    auto* dst = guard.alloc_l3_or_gm<uint16_t>(actual.size());
    ASSERT_TRUE(src && dst);
    ASSERT_EQ(xpu_memcpy(src, input.data(), input.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(dst, actual.data(), actual.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(launch_dspark_capture_mean_reduce(dst + kHiddenDim, src, num_tokens, kHcMult, kHiddenDim,
                                                kRowStride * sizeof(uint16_t), stream_),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(actual.data(), dst, actual.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    EXPECT_EQ(actual, expected);  // Exact BF16 mean; neighboring layers and row padding remain untouched.
  }
}

TEST_F(DSparkKernelTest, LogitsAddMatchesReference) {
  // Scalar, full tile with a tail, and a second pass over the 768-core grid.
  for (auto [batch_size, vocab_size] : {std::pair{1, 1}, std::pair{2, 257}, std::pair{3, 131073}}) {
    SCOPED_TRACE(testing::Message() << "batch=" << batch_size << " vocab=" << vocab_size);
    const int num_elements = batch_size * vocab_size;
    std::vector<uint16_t> logits(num_elements), bias(num_elements);
    std::vector<float> actual(num_elements + 2, -123.0f), expected(actual);
    for (int i = 0; i < num_elements; ++i) {
      logits[i] = kunlun_host::Fp32ToBf16Rounded((i % 1024 - 512) * 0.0625f);
      bias[i] = kunlun_host::Fp32ToBf16Rounded((i % 31 - 15) * 0.00390625f);
      expected[i + 1] = kunlun_host::HalfToFp32<bfloat16>(logits[i]) + kunlun_host::HalfToFp32<bfloat16>(bias[i]);
    }

    xdnn::ctx_guard guard(ctx_);
    auto* device_logits = guard.alloc_l3_or_gm<uint16_t>(logits.size());
    auto* device_bias = guard.alloc_l3_or_gm<uint16_t>(bias.size());
    auto* out = guard.alloc_l3_or_gm<float>(actual.size());
    ASSERT_TRUE(device_logits && device_bias && out);
    ASSERT_EQ(xpu_memcpy(device_logits, logits.data(), logits.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(device_bias, bias.data(), bias.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(out, actual.data(), actual.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(launch_dspark_logits_add(device_logits, device_bias, out + 1, batch_size, vocab_size, stream_), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(actual.data(), out, actual.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    EXPECT_EQ(actual, expected);  // Exact FP32 sum, with guards at both ends of the output.
  }
}

TEST_F(DSparkKernelTest, EmbedConfidencePreservesExtremeAndNonfiniteLogits) {
  constexpr int kBatch = 5;
  for (const auto& dims : {std::vector<int>{1, 17}, {65, 17}, {5120, 256}}) {
    const int kHidden = dims[0], kRank = dims[1];
    SCOPED_TRACE(kHidden);
    std::vector<uint16_t> features(kBatch * kHidden, 0), table(kRank, 0);
    std::vector<uint16_t> weights(kHidden + kRank, kunlun_host::Fp32ToBf16Rounded(1.f));
    features[0] = kunlun_host::Fp32ToBf16Rounded(1000.f);
    features[kHidden] = kunlun_host::Fp32ToBf16Rounded(-1000.f);
    features[2 * kHidden] = 0x7f80;
    features[3 * kHidden] = 0xff80;
    features[4 * kHidden] = 0x7fc1;
    const std::vector<uint32_t> ids(kBatch, 0);
    xdnn::ctx_guard guard(ctx_);
    auto* d_ids = guard.alloc_l3_or_gm<uint32_t>(ids.size());
    auto* h = guard.alloc_l3_or_gm<uint16_t>(features.size());
    auto* t = guard.alloc_l3_or_gm<uint16_t>(table.size());
    auto* w = guard.alloc_l3_or_gm<uint16_t>(weights.size());
    auto* e = guard.alloc_l3_or_gm<uint16_t>(kBatch * kRank);
    auto* out = guard.alloc_l3_or_gm<float>(kBatch);
    ASSERT_TRUE(d_ids && h && t && w && e && out);
    ASSERT_EQ(xpu_memcpy(d_ids, ids.data(), ids.size() * sizeof(uint32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(h, features.data(), features.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(t, table.data(), table.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(w, weights.data(), weights.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(launch_dspark_embed_confidence(e, out, d_ids, h, t, w, kBatch, kHidden, kRank, 1, 1, stream_), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<float> actual(kBatch);
    ASSERT_EQ(xpu_memcpy(actual.data(), out, actual.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    EXPECT_EQ(actual[0], 1.f);
    EXPECT_EQ(actual[1], 0.f);
    EXPECT_EQ(actual[2], 1.f);
    EXPECT_EQ(actual[3], 0.f);
    EXPECT_TRUE(std::isnan(actual[4]));
  }
}

}  // namespace ksana_llm
