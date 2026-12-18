/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <xpu/runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/argmax_kernels_launcher.h"
#include "test.h"

namespace ksana_llm {
namespace {

template <typename T>
struct DeviceBuffer {
  explicit DeviceBuffer(size_t count) { XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&data), count * sizeof(T))); }
  ~DeviceBuffer() { xpu_free(data); }
  T* data = nullptr;
};

uint16_t ToBf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffU) > 0x7f800000U) return static_cast<uint16_t>((bits >> 16) | 0x40U);
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

uint16_t ToFp16(float value) {
  _Float16 half = static_cast<_Float16>(value);
  uint16_t result;
  std::memcpy(&result, &half, sizeof(result));
  return result;
}

float FromFp16(uint16_t value) {
  _Float16 half;
  std::memcpy(&half, &value, sizeof(value));
  return static_cast<float>(half);
}

float FromBf16(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

}  // namespace

class GreedyArgMaxKernelTest : public testing::Test {
 protected:
  void SetUp() override {
    XPU_CHECK(xpu_set_device(0));
    for (auto& stream : streams_) XPU_CHECK(xpu_stream_create(&stream));
  }
  void TearDown() override {
    for (auto stream : streams_) {
      XPU_CHECK(xpu_wait(stream));
      XPU_CHECK(xpu_stream_destroy(stream));
    }
  }

  void Check(int dtype) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> random(-4.0f, 4.0f);
    constexpr int kSentinel = -1234567;
    for (int vocab : {1, 17, 31, 33, 128, 513, 1025, 129280}) {
      SCOPED_TRACE(vocab);
      for (int batch : {1, 6, 12, 36, 37, 64, 65, 128, 256, 384, 780}) {
        if (batch == 780 && vocab != 513) continue;
        SCOPED_TRACE(batch);
        std::vector<float> logits(static_cast<size_t>(batch) * vocab);
        for (auto& value : logits) value = random(rng);
        for (int row = 0; row < batch; ++row) {
          auto begin = logits.begin() + static_cast<size_t>(row) * vocab;
          auto end = begin + vocab;
          switch (row % 8) {
            case 0:
              begin[std::min(17, vocab - 1)] = begin[vocab - 1] = 16.0f;
              break;
            case 1:
              begin[std::min(32, vocab - 1)] = begin[vocab - 1] = INFINITY;
              break;
            case 2:
              std::fill(begin, end, -INFINITY);
              break;
            case 3:
              std::fill(begin, end, -0.0f);
              begin[vocab - 1] = 0.0f;
              break;
            case 4:
              std::fill(begin, end, NAN);
              begin[std::min(16, vocab - 1)] = 7.0f;
              break;
            case 5:
              std::fill(begin, end, NAN);
              break;
            case 6:
              std::fill(begin, end, -INFINITY);
              begin[vocab - 1] = std::numeric_limits<float>::min();
              break;
          }
        }
        std::vector<uint16_t> bits(logits.size());
        if (dtype != 0) {
          for (size_t i = 0; i < logits.size(); ++i) {
            bits[i] = dtype == 1 ? ToBf16(logits[i]) : ToFp16(logits[i]);
            logits[i] = dtype == 1 ? FromBf16(bits[i]) : FromFp16(bits[i]);
          }
        }
        std::vector<int32_t> expected(batch);
        for (int row = 0; row < batch; ++row) {
          float best = -std::numeric_limits<float>::max();
          for (int column = 0; column < vocab; ++column) {
            float value = logits[static_cast<size_t>(row) * vocab + column];
            if (value > best) {
              best = value;
              expected[row] = column;
            }
          }
        }
        DeviceBuffer<float> input(logits.size());
        DeviceBuffer<int32_t> output(batch + 4);
        const void* host_input = dtype != 0 ? static_cast<const void*>(bits.data()) : logits.data();
        const size_t input_bytes = logits.size() * (dtype != 0 ? sizeof(uint16_t) : sizeof(float));
        XPU_CHECK(xpu_memcpy(input.data, host_input, input_bytes, XPU_HOST_TO_DEVICE));
        for (auto stream : streams_) {
          std::vector<int32_t> actual(batch + 4, kSentinel);
          XPU_CHECK(xpu_memcpy(output.data, actual.data(), actual.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE));
          if (dtype == 1) {
            ASSERT_EQ(LaunchGreedyArgMax(reinterpret_cast<const uint16_t*>(input.data), output.data + 2, batch, vocab,
                                         12, stream),
                      0);
          } else if (dtype == 2) {
            ASSERT_EQ(LaunchGreedyArgMax(reinterpret_cast<const int16_t*>(input.data), output.data + 2, batch, vocab,
                                         12, stream),
                      0);
          } else {
            ASSERT_EQ(LaunchGreedyArgMax(input.data, output.data + 2, batch, vocab, 12, stream), 0);
          }
          XPU_CHECK(xpu_wait(stream));
          XPU_CHECK(xpu_memcpy(actual.data(), output.data, actual.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST));
          EXPECT_EQ(actual[0], kSentinel);
          EXPECT_EQ(actual[1], kSentinel);
          EXPECT_EQ(actual[batch + 2], kSentinel);
          EXPECT_EQ(actual[batch + 3], kSentinel);
          for (int row = 0; row < batch; ++row) EXPECT_EQ(actual[row + 2], expected[row]) << "row=" << row;
        }
      }
    }
  }

  XPUStream streams_[2]{};
};

TEST_F(GreedyArgMaxKernelTest, Fp32PreservesFirstIndexAndBounds) { Check(0); }
TEST_F(GreedyArgMaxKernelTest, Bf16PreservesFirstIndexAndBounds) { Check(1); }

TEST_F(GreedyArgMaxKernelTest, Fp16PreservesFirstIndexAndBounds) { Check(2); }

TEST_F(GreedyArgMaxKernelTest, Fp32OrdersSubnormalLogits) {
  constexpr int kBatch = 4;
  constexpr int kVocab = 129280;
  const float tiny = std::numeric_limits<float>::denorm_min();
  std::vector<float> logits(kBatch * kVocab, -INFINITY);
  logits[0] = 4 * tiny;
  logits[kVocab - 1] = tiny;
  logits[kVocab + 16] = 4 * tiny;
  logits[2 * kVocab - 1] = tiny;
  logits[2 * kVocab + 17] = -4 * tiny;
  logits[3 * kVocab - 1] = -tiny;
  logits[3 * kVocab + 17] = -tiny;
  logits[4 * kVocab - 1] = -4 * tiny;
  const std::vector<int32_t> expected{0, 16, kVocab - 1, 17};
  DeviceBuffer<float> input(logits.size());
  DeviceBuffer<int32_t> output(kBatch);
  XPU_CHECK(xpu_memcpy(input.data, logits.data(), logits.size() * sizeof(float), XPU_HOST_TO_DEVICE));
  for (auto stream : streams_) {
    ASSERT_EQ(LaunchGreedyArgMax(input.data, output.data, kBatch, kVocab, 12, stream), 0);
    XPU_CHECK(xpu_wait(stream));
    std::vector<int32_t> actual(kBatch);
    XPU_CHECK(xpu_memcpy(actual.data(), output.data, kBatch * sizeof(int32_t), XPU_DEVICE_TO_HOST));
    EXPECT_EQ(actual, expected);
  }
}

}  // namespace ksana_llm
