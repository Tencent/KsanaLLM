/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "kernels/prompt_score.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <vector>

#include "gtest/gtest.h"

namespace ksana_llm {
namespace {

struct DeviceBuffer {
  explicit DeviceBuffer(size_t bytes) { Malloc(&pointer, bytes); }
  ~DeviceBuffer() { Free(pointer); }
  void* pointer = nullptr;
};

struct TestStream {
  ~TestStream() { stream.Destroy(); }
  Stream stream;
};

TEST(PromptScoreWrapperTest, ReducesPaddedFp16AndCompactFp32ThenExpandsLogicalOutputs) {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) GTEST_SKIP() << "No DCU device";
  const PromptScoreKernels* kernels = GetPromptScoreKernels();
  ASSERT_NE(kernels, nullptr);
  ASSERT_EQ(kernels->probabilities, PromptScoreProbabilities);
  ASSERT_EQ(kernels->expand, PromptScoreExpand);
  TestStream test_stream;
  auto& stream = test_stream.stream;
  const std::vector<float> logits{0.0f, 1.0f, 2.0f, 2.0f, 1.0f, 0.0f};
  const std::vector<__half> padded_logits{__float2half(0.0f),   __float2half(1.0f),  __float2half(2.0f),
                                          __float2half(100.0f), __float2half(2.0f),  __float2half(1.0f),
                                          __float2half(0.0f),   __float2half(100.0f)};
  const std::vector<int32_t> targets{2, 1};
  const std::vector<int32_t> output_map{1, 0, 1};
  DeviceBuffer input(logits.size() * sizeof(float));
  DeviceBuffer padded_input(padded_logits.size() * sizeof(__half));
  DeviceBuffer target_ids(targets.size() * sizeof(int32_t));
  DeviceBuffer unique_scores(targets.size() * sizeof(float));
  DeviceBuffer output_indices(output_map.size() * sizeof(int32_t));
  DeviceBuffer output(output_map.size() * sizeof(float));
  MemcpyAsync(input.pointer, logits.data(), logits.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(padded_input.pointer, padded_logits.data(), padded_logits.size() * sizeof(__half), MEMCPY_HOST_TO_DEVICE,
              stream);
  MemcpyAsync(target_ids.pointer, targets.data(), targets.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(output_indices.pointer, output_map.data(), output_map.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              stream);

  for (DataType dtype : {TYPE_FP32, TYPE_FP16}) {
    ASSERT_TRUE(kernels
                    ->probabilities(dtype == TYPE_FP32 ? input.pointer : padded_input.pointer, dtype,
                                    static_cast<const int32_t*>(target_ids.pointer), 2, 3, dtype == TYPE_FP32 ? 3 : 4,
                                    static_cast<float*>(unique_scores.pointer), stream)
                    .OK());
    ASSERT_TRUE(kernels
                    ->expand(static_cast<const float*>(unique_scores.pointer),
                             static_cast<const int32_t*>(output_indices.pointer), 3,
                             static_cast<float*>(output.pointer), stream)
                    .OK());
    std::vector<float> actual(output_map.size());
    MemcpyAsync(actual.data(), output.pointer, actual.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST, stream);
    StreamSynchronize(stream);
    const float denominator = 1.0f + std::exp(1.0f) + std::exp(2.0f);
    const std::vector<float> expected{std::exp(1.0f) / denominator, std::exp(2.0f) / denominator,
                                      std::exp(1.0f) / denominator};
    for (size_t index = 0; index < actual.size(); ++index) EXPECT_NEAR(actual[index], expected[index], 2e-6f);
  }

  EXPECT_EQ(kernels
                ->probabilities(input.pointer, TYPE_FP32, static_cast<const int32_t*>(target_ids.pointer), 2, 3, 4,
                                static_cast<float*>(unique_scores.pointer), stream)
                .GetCode(),
            RET_INVALID_ARGUMENT);
  EXPECT_EQ(kernels
                ->probabilities(input.pointer, TYPE_BF16, static_cast<const int32_t*>(target_ids.pointer), 2, 3, 3,
                                static_cast<float*>(unique_scores.pointer), stream)
                .GetCode(),
            RET_INVALID_ARGUMENT);
  EXPECT_TRUE(kernels->expand(nullptr, nullptr, 0, nullptr, stream).OK());
}

}  // namespace
}  // namespace ksana_llm
