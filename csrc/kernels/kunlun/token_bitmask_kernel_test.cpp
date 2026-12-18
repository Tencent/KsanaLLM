/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "test.h"

namespace ksana_llm {
namespace {

class TokenBitmaskTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    int count = 0;
    XPU_CHECK(xpu_device_count(&count));
    if (count == 0) {
      GTEST_SKIP() << "Token bitmask tests require a Kunlun device";
    }
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ASSERT_NE(ctx_, nullptr);
    ctx_->set_stream(stream_);
  }

  // Match KunlunKernelWrapperTest: the SDK retains stream/context references,
  // so their lifetime is the test process rather than individual test cases.
  static void TearDownTestSuite() {
    if (stream_ != nullptr) XPU_CHECK(xpu_wait(stream_));
  }

  template <typename T>
  void CheckMask(int vocab_size, bool indexed, int mask_rows = 4, bool padded = true) {
    constexpr int kRows = 4;
    if (indexed) mask_rows = 2;
    const int stride = (vocab_size + 31) / 32 + (padded ? 1 : 0);  // Exercise padded mask rows.
    const std::vector<int32_t> indices{3, 1};
    std::vector<xdnn_t<T>> original((kRows + 1) * vocab_size, xdnn_t<T>(2.0f));
    std::vector<xdnn_t<T>> actual(original.size());
    std::vector<int32_t> mask(mask_rows * stride, -1);
    for (int r = 0; r < mask_rows; ++r) {
      for (int v = 0; v < vocab_size; ++v) {
        // Include all-denied, all-allowed, alternating, bit 31 and tail cases.
        const bool allowed = r == 1 || ((r > 1 || mask_rows == 1) && v % 3 == 1);
        if (!allowed) {
          const uint32_t word = static_cast<uint32_t>(mask[r * stride + v / 32]) & ~(uint32_t{1} << (v % 32));
          std::memcpy(&mask[r * stride + v / 32], &word, sizeof(word));
        }
      }
    }
    T* logits = nullptr;
    int32_t* device_mask = nullptr;
    int32_t* device_indices = nullptr;
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&logits), original.size() * sizeof(T), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&device_mask), mask.size() * sizeof(int32_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&device_indices), indices.size() * sizeof(int32_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_memcpy(logits, original.data(), original.size() * sizeof(T), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(device_indices, indices.data(), indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    // Same stream orders the mask upload before the in-place kernel.
    XPU_CHECK(xpu_memcpy_async(device_mask, mask.data(), mask.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE, stream_));
    const int result = XpuApplyTokenBitmaskInplace<T>(ctx_, logits, device_mask, mask_rows, vocab_size, stride,
                                                      indexed ? device_indices : nullptr);
    XPU_CHECK(xpu_wait(stream_));
    XPU_CHECK(xpu_memcpy(actual.data(), logits, actual.size() * sizeof(T), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_free(device_indices));
    XPU_CHECK(xpu_free(device_mask));
    XPU_CHECK(xpu_free(logits));
    ASSERT_EQ(result, 0);  // Stop comparisons on launch failure, after freeing device storage.
    for (int row = 0; row <= kRows; ++row) {
      int mask_row = indexed ? -1 : row;
      if (indexed) {
        for (int r = 0; r < mask_rows; ++r) {
          if (indices[r] == row) mask_row = r;
        }
      }
      for (int v = 0; v < vocab_size; ++v) {
        const bool allowed = mask_row < 0 || mask_row >= mask_rows ||
                             ((static_cast<uint32_t>(mask[mask_row * stride + v / 32]) >> (v % 32)) & 1);
        const float value = static_cast<float>(actual[row * vocab_size + v]);
        if (allowed) {
          ASSERT_EQ(value, 2.0f) << "row=" << row << " token=" << v;
        } else {
          ASSERT_TRUE(std::isinf(value) && value < 0) << "row=" << row << " token=" << v << " value=" << value;
        }
      }
    }
  }

  static XPUStream stream_;
  static xdnn::Context* ctx_;
};

XPUStream TokenBitmaskTest::stream_ = nullptr;
xdnn::Context* TokenBitmaskTest::ctx_ = nullptr;

TEST_F(TokenBitmaskTest, FloatMaskAndTail) {
  for (int vocab_size : {1, 31, 32, 33, 65, 163840}) CheckMask<float>(vocab_size, false);
}

TEST_F(TokenBitmaskTest, HalfMaskAndTail) {
  for (int vocab_size : {1, 31, 32, 33, 65}) CheckMask<float16>(vocab_size, false);
}

TEST_F(TokenBitmaskTest, Bfloat16MaskAndTail) {
  for (int vocab_size : {1, 31, 32, 33, 65}) CheckMask<bfloat16>(vocab_size, false);
}

TEST_F(TokenBitmaskTest, IndexedRowsLeaveOtherRequestsUnchanged) {
  CheckMask<float>(65, true);
  CheckMask<float16>(65, true);
  CheckMask<bfloat16>(65, true);
}

TEST_F(TokenBitmaskTest, SingleRowWithExactStride) {
  for (int vocab_size : {1, 32, 33, 65}) {
    CheckMask<float>(vocab_size, false, 1, false);
    CheckMask<float16>(vocab_size, false, 1, false);
    CheckMask<bfloat16>(vocab_size, false, 1, false);
  }
}

TEST_F(TokenBitmaskTest, InvalidArgumentsReturnErrorWithoutLaunching) {
  float logits = 0;
  int32_t mask = 0;
  EXPECT_EQ(XpuApplyTokenBitmaskInplace<float>(nullptr, &logits, &mask, 1, 1, 1), -1);
  EXPECT_EQ(XpuApplyTokenBitmaskInplace<float>(ctx_, nullptr, &mask, 1, 1, 1), -1);
  EXPECT_EQ(XpuApplyTokenBitmaskInplace<float>(ctx_, &logits, nullptr, 1, 1, 1), -1);
  EXPECT_EQ(XpuApplyTokenBitmaskInplace<float>(ctx_, &logits, &mask, 1, 33, 1), -1);
  EXPECT_EQ(XpuApplyTokenBitmaskInplace<float>(ctx_, nullptr, nullptr, -1, 0, 1), -1);
  EXPECT_EQ(XpuApplyTokenBitmaskInplace<float>(ctx_, nullptr, nullptr, 0, -1, 1), -1);
  EXPECT_EQ(XpuApplyTokenBitmaskInplace<float>(ctx_, nullptr, nullptr, 0, 1, -1), -1);
}

TEST_F(TokenBitmaskTest, EmptyBatch) {
  EXPECT_EQ(XpuApplyTokenBitmaskInplace<float>(ctx_, nullptr, nullptr, 0, 65, 3), 0);
}

}  // namespace
}  // namespace ksana_llm
