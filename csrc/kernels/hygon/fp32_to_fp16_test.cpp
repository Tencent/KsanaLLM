/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "kernels/hygon/basic_kernel_wrapper.h"

namespace ksana_llm {
namespace {

TEST(HygonFp32ToFp16Test, EmptyInputDoesNotLaunch) {
  EXPECT_TRUE(CastFp32ToFp16(nullptr, nullptr, 0, nullptr).OK());
  EXPECT_TRUE(CastBf16ToFp16(nullptr, nullptr, 0, nullptr).OK());
}

class HygonFp32ToFp16DeviceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count == 0) {
      GTEST_SKIP() << "no HYGON DCU device visible";
    }
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ASSERT_EQ(hipStreamCreate(&stream_), hipSuccess);
    ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&input_), kElementCount * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&output_), (kElementCount + 1) * sizeof(uint16_t)), hipSuccess);
  }

  void TearDown() override {
    if (stream_ != nullptr) {
      EXPECT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    }
    if (input_ != nullptr) {
      EXPECT_EQ(hipFree(input_), hipSuccess);
    }
    if (output_ != nullptr) {
      EXPECT_EQ(hipFree(output_), hipSuccess);
    }
    if (stream_ != nullptr) {
      EXPECT_EQ(hipStreamDestroy(stream_), hipSuccess);
    }
  }

  static constexpr size_t kElementCount = 65536;
  hipStream_t stream_ = nullptr;
  float* input_ = nullptr;
  uint16_t* output_ = nullptr;
};

TEST_F(HygonFp32ToFp16DeviceTest, WeightConversionsMatchTorchAcrossFloatingDtypes) {
  const std::array<std::pair<DataType, torch::ScalarType>, 3> types = {std::make_pair(TYPE_FP32, torch::kFloat32),
                                                                       std::make_pair(TYPE_FP16, torch::kFloat16),
                                                                       std::make_pair(TYPE_BF16, torch::kBFloat16)};
  for (const auto& source : types) {
    for (const auto& target : types) {
      for (const size_t count : {1u, 16u, 255u}) {
        SCOPED_TRACE(::testing::Message() << source.first << ',' << target.first << ',' << count);
        auto input = (torch::arange(static_cast<int64_t>(count), torch::kFloat32) / 37 - 2).to(source.second);
        auto actual = torch::empty({static_cast<int64_t>(count)}, target.second);
        ASSERT_EQ(hipMemcpyAsync(input_, input.data_ptr(), input.nbytes(), hipMemcpyHostToDevice, stream_), hipSuccess);
        ASSERT_EQ(hipMemsetAsync(output_, 0x5a, count * sizeof(float) + 16, stream_), hipSuccess);
        ASSERT_TRUE(CastWeightType(input_, source.first, output_, target.first, count, stream_).OK());
        ASSERT_EQ(hipMemcpyAsync(actual.data_ptr(), output_, actual.nbytes(), hipMemcpyDeviceToHost, stream_),
                  hipSuccess);
        std::array<uint8_t, 16> guard{};
        ASSERT_EQ(hipMemcpyAsync(guard.data(), reinterpret_cast<uint8_t*>(output_) + actual.nbytes(), guard.size(),
                                 hipMemcpyDeviceToHost, stream_),
                  hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
        EXPECT_TRUE(torch::equal(actual, input.to(target.second)));
        for (uint8_t byte : guard) EXPECT_EQ(byte, 0x5a);
      }
    }
  }
  EXPECT_EQ(CastWeightType(input_, TYPE_INT8, output_, TYPE_FP32, 1, stream_).GetCode(), RET_INVALID_ARGUMENT);
}

TEST_F(HygonFp32ToFp16DeviceTest, MatchesTorchCpuAtBlockBoundaries) {
  const std::array<float, 24> values = {-1.25f,
                                        0.0f,
                                        -0.0f,
                                        1.0f,
                                        1.00048828125f,
                                        -1.00048828125f,
                                        0.333333333f,
                                        -0.333333333f,
                                        65504.0f,
                                        -65504.0f,
                                        0.00006103515625f,
                                        -0.00006103515625f,
                                        0.000000059604644775390625f,
                                        -0.000000059604644775390625f,
                                        0.00000001f,
                                        -0.00000001f,
                                        std::numeric_limits<float>::infinity(),
                                        -std::numeric_limits<float>::infinity(),
                                        std::numeric_limits<float>::quiet_NaN(),
                                        -std::numeric_limits<float>::quiet_NaN(),
                                        65520.0f,
                                        -65520.0f,
                                        std::numeric_limits<float>::max(),
                                        -std::numeric_limits<float>::max()};
  std::vector<float> input(kElementCount);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = values[i % values.size()];
  }
  auto reference = torch::from_blob(input.data(), {static_cast<int64_t>(input.size())},
                                    torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32))
                       .to(torch::kFloat16);
  std::vector<uint16_t> expected(input.size());
  std::memcpy(expected.data(), reference.data_ptr(), expected.size() * sizeof(uint16_t));
  ASSERT_EQ(hipMemcpyAsync(input_, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice, stream_),
            hipSuccess);

  for (const size_t element_count : {size_t{1}, size_t{256}, size_t{257}, kElementCount}) {
    SCOPED_TRACE(element_count);
    ASSERT_EQ(hipMemsetAsync(output_, 0x5a, (kElementCount + 1) * sizeof(uint16_t), stream_), hipSuccess);
    const Status status = CastFp32ToFp16(input_, output_, element_count, stream_);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
    std::vector<uint16_t> actual(element_count + 1);
    ASSERT_EQ(hipMemcpyAsync(actual.data(), output_, actual.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream_),
              hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    for (size_t i = 0; i < element_count; ++i) {
      if ((expected[i] & 0x7c00) == 0x7c00 && (expected[i] & 0x03ff) != 0) {
        EXPECT_EQ(actual[i] & 0x7c00, 0x7c00) << i;
        EXPECT_NE(actual[i] & 0x03ff, 0) << i;
      } else {
        EXPECT_EQ(actual[i], expected[i]) << "element " << i;
      }
    }
    EXPECT_EQ(actual.back(), 0x5a5a) << "conversion wrote beyond the requested element count";
  }
}

TEST_F(HygonFp32ToFp16DeviceTest, Bf16MatchesTorchCpuForAllBitPatterns) {
  std::vector<uint16_t> input(kElementCount);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint16_t>(i);
  }
  auto reference = torch::from_blob(input.data(), {static_cast<int64_t>(input.size())},
                                    torch::TensorOptions().device(torch::kCPU).dtype(torch::kBFloat16))
                       .to(torch::kFloat16);
  std::vector<uint16_t> expected(input.size());
  std::memcpy(expected.data(), reference.data_ptr(), expected.size() * sizeof(uint16_t));
  ASSERT_EQ(hipMemcpyAsync(input_, input.data(), input.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream_),
            hipSuccess);
  for (const size_t element_count : {size_t{1}, size_t{256}, size_t{257}, kElementCount}) {
    SCOPED_TRACE(element_count);
    ASSERT_EQ(hipMemsetAsync(output_, 0x5a, (kElementCount + 1) * sizeof(uint16_t), stream_), hipSuccess);
    ASSERT_TRUE(CastBf16ToFp16(input_, output_, element_count, stream_).OK());
    std::vector<uint16_t> actual(element_count + 1);
    ASSERT_EQ(hipMemcpyAsync(actual.data(), output_, actual.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream_),
              hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    for (size_t i = 0; i < element_count; ++i) {
      if ((input[i] & 0x7f80) == 0x7f80 && (input[i] & 0x007f) != 0) {
        // NaN payloads may differ between CPU and device conversion.
        EXPECT_EQ(actual[i] & 0x7c00, 0x7c00) << i;
        EXPECT_NE(actual[i] & 0x03ff, 0) << i;
      } else {
        EXPECT_EQ(actual[i], expected[i]) << i;
      }
    }
    EXPECT_EQ(actual.back(), 0x5a5a);
  }
}

TEST(HygonFp32ToFp16Test, RejectsNullAndAliasedNonEmptyBuffers) {
  auto* input = reinterpret_cast<float*>(uintptr_t{16});
  auto* output = reinterpret_cast<void*>(uintptr_t{32});
  EXPECT_FALSE(CastFp32ToFp16(nullptr, output, 1, nullptr).OK());
  EXPECT_FALSE(CastFp32ToFp16(input, nullptr, 1, nullptr).OK());
  EXPECT_FALSE(CastFp32ToFp16(input, input, 1, nullptr).OK());
  EXPECT_FALSE(CastBf16ToFp16(nullptr, output, 1, nullptr).OK());
  EXPECT_FALSE(CastBf16ToFp16(input, nullptr, 1, nullptr).OK());
  EXPECT_FALSE(CastBf16ToFp16(input, input, 1, nullptr).OK());
}

TEST_F(HygonFp32ToFp16DeviceTest, GridStrideBeyondLaunchCapMatchesTorchAndKeepsTail) {
  constexpr size_t count = size_t{65535} * 256 + 257;
  std::vector<float> input(count);
  for (size_t i = 0; i < count; ++i) input[i] = static_cast<float>(static_cast<int>(i % 101) - 50) / 7;
  auto reference = torch::from_blob(input.data(), {static_cast<int64_t>(count)},
                                    torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32))
                       .to(torch::kFloat16);
  float* large_input = nullptr;
  uint16_t* large_output = nullptr;
  ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&large_input), count * sizeof(float)), hipSuccess);
  ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&large_output), (count + 1) * sizeof(uint16_t)), hipSuccess);
  ASSERT_EQ(hipMemcpyAsync(large_input, input.data(), count * sizeof(float), hipMemcpyHostToDevice, stream_),
            hipSuccess);
  ASSERT_EQ(hipMemsetAsync(large_output, 0x5a, (count + 1) * sizeof(uint16_t), stream_), hipSuccess);
  ASSERT_TRUE(CastFp32ToFp16(large_input, large_output, count, stream_).OK());
  std::vector<uint16_t> actual(count + 1);
  ASSERT_EQ(
      hipMemcpyAsync(actual.data(), large_output, actual.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream_),
      hipSuccess);
  ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
  EXPECT_EQ(std::memcmp(actual.data(), reference.data_ptr(), count * sizeof(uint16_t)), 0);
  EXPECT_EQ(actual.back(), 0x5a5a);
  EXPECT_EQ(hipFree(large_input), hipSuccess);
  EXPECT_EQ(hipFree(large_output), hipSuccess);
}

}  // namespace
}  // namespace ksana_llm
