/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <infer_ops.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "test.h"

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/rms_norm_quant_launcher.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"

namespace ksana_llm {

class RmsNormQuantTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
  }

  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  static XPUStream stream_;
  static xdnn::Context* ctx_;
};

XPUStream RmsNormQuantTest::stream_ = nullptr;
xdnn::Context* RmsNormQuantTest::ctx_ = nullptr;

TEST_F(RmsNormQuantTest, MatchesSdkFp32NormThenQuantAcrossDispatchBoundaries) {
  struct Shape {
    int rows, width;
  };
  const Shape shapes[] = {{1, 128},   {33, 1024}, {7, 1553},   {33, 4096},  {7, 4097},   {1, 5120},
                          {32, 5120}, {33, 5120}, {255, 5120}, {256, 5120}, {257, 5120}, {513, 5120},
                          {7, 8192},  {7, 8193},  {33, 16384}, {8193, 128}};
  constexpr float kEps = 1e-5f;
  constexpr int kGuard = 16;
  std::mt19937 rng(20261202);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  for (const auto& [rows, width] : shapes) {
    SCOPED_TRACE(testing::Message() << "rows=" << rows << " width=" << width);
    std::vector<uint16_t> input(rows * width), weight(width);
    std::vector<float> fp32_input(input.size()), fp32_weight(weight.size());
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = kunlun_host::Fp32ToBf16Rounded(rows > 1 && i / width % 97 == 0 ? 0.f : dist(rng));
      fp32_input[i] = kunlun_host::HalfToFp32<bfloat16>(input[i]);
    }
    for (int j = 0; j < width; ++j) {
      weight[j] = kunlun_host::Fp32ToBf16Rounded(dist(rng));
      fp32_weight[j] = kunlun_host::HalfToFp32<bfloat16>(weight[j]);
    }
    xdnn::ctx_guard guard(ctx_);
    auto* x = guard.alloc_l3_or_gm<uint16_t>(input.size());
    auto* w = guard.alloc_l3_or_gm<uint16_t>(weight.size());
    auto* xf = guard.alloc_l3_or_gm<float>(fp32_input.size());
    auto* wf = guard.alloc_l3_or_gm<float>(fp32_weight.size());
    auto* norm = guard.alloc_l3_or_gm<float>(input.size());
    auto* quantized = guard.alloc_l3_or_gm<int8_t>(input.size() + 2 * kGuard);
    auto* ref_quantized = guard.alloc_l3_or_gm<int8_t>(input.size());
    auto* scales = guard.alloc_l3_or_gm<float>(rows + 2 * kGuard);
    auto* ref_scales = guard.alloc_l3_or_gm<float>(rows);
    ASSERT_TRUE(x && w && xf && wf && norm && quantized && ref_quantized && scales && ref_scales);
    ASSERT_EQ(xpu_memcpy(x, input.data(), input.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(w, weight.data(), weight.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(xf, fp32_input.data(), fp32_input.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(wf, fp32_weight.data(), fp32_weight.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    std::vector<int8_t> actual(input.size() + 2 * kGuard, 0x55), expected(input.size());
    std::vector<float> actual_scales(rows + 2 * kGuard, -123.f), expected_scales(rows);
    ASSERT_EQ(xpu_memcpy(quantized, actual.data(), actual.size(), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(scales, actual_scales.data(), actual_scales.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    // A single cluster makes 8193 rows cross the 8192-row scale staging boundary.
    const int clusters = rows == 8193 ? 1 : ctx_->ncluster();
    ASSERT_EQ(launch_rms_norm_quant(x, w, quantized + kGuard, scales + kGuard, rows, width, kEps, clusters, stream_),
              0);
    // The fused kernel retains FP32 products until quantization. Widen the same
    // BF16 inputs before SDK RMSNorm to avoid introducing a BF16 intermediate.
    ASSERT_EQ((infer_ops::rms_layer_norm<float, float>(ctx_, xf, norm, rows, width, kEps, wf, nullptr)), 0);
    ASSERT_EQ(infer_ops::quant2d<float>(ctx_, norm, ref_quantized, ref_scales, rows, width, -1, true), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(actual.data(), quantized, actual.size(), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(expected.data(), ref_quantized, expected.size(), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(actual_scales.data(), scales, actual_scales.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(
        xpu_memcpy(expected_scales.data(), ref_scales, expected_scales.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    int max_quant_error = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      // SDK quant2d's zero-absmax path differs from the fused kernel's explicit
      // zero output; verify these rows independently of the SDK INT8 values.
      if (rows > 1 && i / width % 97 == 0) {
        ASSERT_EQ(actual[i + kGuard], 0) << "zero row at element=" << i;
      } else {
        max_quant_error = std::max(max_quant_error,
                                   std::abs(static_cast<int>(actual[i + kGuard]) - static_cast<int>(expected[i])));
      }
    }
    // Different FP32 reduction orders may move a half-integer by one INT8 unit.
    EXPECT_LE(max_quant_error, 1);
    for (int row = 0; row < rows; ++row) {
      ASSERT_TRUE(std::isfinite(actual_scales[row + kGuard]));
      EXPECT_NEAR(actual_scales[row + kGuard], expected_scales[row], 1e-5f * std::max(1.f, expected_scales[row]))
          << "row=" << row;
      if (rows > 1 && row % 97 == 0) {
        EXPECT_EQ(actual_scales[row + kGuard], 0.f);
      }
    }
    for (int j = 0; j < kGuard; ++j) {
      EXPECT_EQ(actual[j], 0x55);
      EXPECT_EQ(actual[kGuard + input.size() + j], 0x55);
      EXPECT_EQ(actual_scales[j], -123.f);
      EXPECT_EQ(actual_scales[kGuard + rows + j], -123.f);
    }
  }
}

TEST_F(RmsNormQuantTest, HalfwayValuesUseRoundToNearestEvenAcrossDecodeAndPrefill) {
  constexpr int kWidth = 5120;
  constexpr float kEps = 1e-3f;
  const float values[] = {1.f, .5f, -.5f, 0.f, -1.f};
  const int8_t expected[] = {127, 64, -64, 0, -127};
  std::vector<uint16_t> weight(kWidth);
  for (int j = 0; j < kWidth; ++j) weight[j] = kunlun_host::Fp32ToBf16Rounded(values[j % 5]);
  for (int rows : {1, 32, 33, 255, 256, 257}) {
    SCOPED_TRACE(rows);
    xdnn::ctx_guard guard(ctx_);
    std::vector<uint16_t> input(rows * kWidth, kunlun_host::Fp32ToBf16Rounded(1.f));
    auto* x = guard.alloc_l3_or_gm<uint16_t>(input.size());
    auto* w = guard.alloc_l3_or_gm<uint16_t>(weight.size());
    auto* q = guard.alloc_l3_or_gm<int8_t>(input.size());
    auto* s = guard.alloc_l3_or_gm<float>(rows);
    ASSERT_TRUE(x && w && q && s);
    ASSERT_EQ(xpu_memcpy(x, input.data(), input.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(w, weight.data(), weight.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(launch_rms_norm_quant(x, w, q, s, rows, kWidth, kEps, ctx_->ncluster(), stream_), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<int8_t> actual(input.size());
    std::vector<float> scales(rows);
    ASSERT_EQ(xpu_memcpy(actual.data(), q, actual.size(), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(scales.data(), s, scales.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    for (size_t i = 0; i < actual.size(); ++i) ASSERT_EQ(actual[i], expected[i % kWidth % 5]) << "element=" << i;
    for (float scale : scales) EXPECT_NEAR(scale, 1.f / std::sqrt(1.f + kEps), 1e-6f);
  }
}

TEST_F(RmsNormQuantTest, EmptyBatchIsNoOp) {
  EXPECT_EQ(launch_rms_norm_quant(nullptr, nullptr, nullptr, nullptr, 0, 5120, 1e-5f, ctx_->ncluster(), stream_), 0);
}

}  // namespace ksana_llm
