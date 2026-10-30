/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <cmath>
#include <cstdint>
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

}  // namespace ksana_llm
