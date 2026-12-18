/*
 * Copyright 2026 Tencent Inc. All rights reserved.
 */
#include "csrc/kernels/nvidia/vision/vision.h"

#include <cuda_bf16.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "csrc/utils/nvidia/cuda_utils.h"

using llm_kernels::utils::CheckNvidiaCUDAError;

namespace llm_kernels {
namespace nvidia {
namespace test {
namespace {

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t count) : count_(count) {
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&data_, count * sizeof(T)));
  }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* data() { return data_; }
  void Upload(const std::vector<T>& values) {
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(data_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> Download() {
    std::vector<T> values(count_);
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(values.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    return values;
  }

 private:
  size_t count_;
  T* data_ = nullptr;
};

TEST(VisionKernelTest, PixelsMatchCpuNormalizationAndPatchLayout) {
  // 两图分别为 14x14 和 28x28，覆盖全部 uint8 取值、图间偏移和非整 tile。
  constexpr int64_t kCount = 588 + 2352;
  std::vector<uint8_t> rgb(kCount);
  for (int64_t i = 0; i < kCount; ++i) rgb[i] = i % 256;
  DeviceBuffer<uint8_t> input(kCount);
  DeviceBuffer<int64_t> descriptors(8);
  DeviceBuffer<__nv_bfloat16> output(kCount);
  input.Upload(rgb);
  descriptors.Upload({0, 0, 14, 14, 588, 588, 28, 28});
  InvokeVisionPixels(input.data(), descriptors.data(), 2, 2352, kCount, output.data(), kCount, nullptr);
  const auto actual = output.Download();
  for (int image = 0; image < 2; ++image) {
    const int width = image == 0 ? 14 : 28;
    const int start = image == 0 ? 0 : 588;
    for (int i = 0; i < width * width * 3; ++i) {
      const int pixel = i % 196, channel = (i / 196) % 3, patch = i / 588;
      const int row = patch / (width / 14) * 14 + pixel / 14;
      const int col = patch % (width / 14) * 14 + pixel % 14;
      const float normalized = ((float(rgb[start + (row * width + col) * 3 + channel]) / 255.f) - .5f) / .5f;
      EXPECT_EQ(__bfloat162float(actual[start + i]), __bfloat162float(__float2bfloat16_rn(normalized))) << i;
    }
  }
}

TEST(VisionKernelTest, InvalidDeviceDescriptorsDoNotAccessBuffers) {
  DeviceBuffer<uint8_t> input(2352);
  DeviceBuffer<int64_t> descriptors(4);
  DeviceBuffer<__nv_bfloat16> output(2352);
  const std::vector<__nv_bfloat16> sentinel(2352, __float2bfloat16_rn(7.f));
  const std::vector<std::array<int64_t, 4>> invalid = {{0, 0, 14, 7},
                                                       {0, 0, 0, 14},
                                                       {2352, 0, 28, 28},
                                                       {0, -1, 28, 28},
                                                       {0, 0, std::numeric_limits<int64_t>::max(), 28}};
  for (const auto& d : invalid) {
    descriptors.Upload(std::vector<int64_t>(d.begin(), d.end()));
    output.Upload(sentinel);
    InvokeVisionPixels(input.data(), descriptors.data(), 1, 2352, 2352, output.data(), 2352, nullptr);
    for (const auto value : output.Download()) EXPECT_EQ(__bfloat162float(value), 7.f);
  }
  descriptors.Upload({0, 0, 28, 28});
  output.Upload(sentinel);
  InvokeVisionPixels(input.data(), descriptors.data(), 1, 588, 2352, output.data(), 2352, nullptr);
  for (const auto value : output.Download()) EXPECT_EQ(__bfloat162float(value), 7.f);
}

TEST(VisionKernelTest, SwiGLURejectsMisalignedInputAndOutput) {
  DeviceBuffer<__nv_bfloat16> input(17), output(9);
  EXPECT_THROW(InvokeVisionSwiGLU(input.data() + 1, output.data(), 1, 8, nullptr), std::runtime_error);
  EXPECT_THROW(InvokeVisionSwiGLU(input.data(), output.data() + 1, 1, 8, nullptr), std::runtime_error);
  CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());
}

TEST(VisionKernelTest, SwiGLUPreservesTwoBf16RoundingSteps) {
  constexpr int kHidden = 256;
  std::vector<__nv_bfloat16> x(kHidden * 2);
  for (int i = 0; i < kHidden; ++i) {
    x[i] = __float2bfloat16_rn((i - 128) / 13.f);
    x[kHidden + i] = __float2bfloat16_rn((i % 17 - 8) / 3.f);
  }
  x[0] = __float2bfloat16_rn(std::ldexp(1.f, -132));
  x[kHidden] = __float2bfloat16_rn(1.f);
  DeviceBuffer<__nv_bfloat16> input(x.size()), output(kHidden);
  input.Upload(x);
  InvokeVisionSwiGLU(input.data(), output.data(), 1, kHidden, nullptr);
  const auto actual = output.Download();
  for (int i = 0; i < kHidden; ++i) {
    const float gate = __bfloat162float(x[i]);
    const auto activated = __float2bfloat16_rn(gate / (1.f + std::exp(-gate)));
    const auto expected = __float2bfloat16_rn(__bfloat162float(activated) * __bfloat162float(x[kHidden + i]));
    EXPECT_EQ(__bfloat162float(actual[i]), __bfloat162float(expected)) << i;
  }
}

TEST(VisionKernelTest, RmsNormUsesAtEnReductionOrderAndFp32Weight) {
  std::vector<__nv_bfloat16> x(1024);
  std::vector<float> weight(1024);
  float sums[32] = {};
  for (int lane = 0; lane < 32; ++lane) {
    float acc[4] = {};
    for (int step = 0; step < 8; ++step) {
      for (int j = 0; j < 4; ++j) {
        const int d = step * 128 + lane * 4 + j;
        x[d] = __float2bfloat16_rn(std::ldexp(float(d % 19 - 9), d % 7 - 4));
        weight[d] = 0.50317f + d * 0.000391f;
        const float value = __bfloat162float(x[d]);
        acc[j] += value * value;
      }
    }
    sums[lane] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
  }
  for (int offset = 1; offset < 32; offset *= 2) {
    for (int lane = 0; lane + offset < 32; ++lane) sums[lane] += sums[lane + offset];
  }
  const float inv = 1.f / std::sqrt(sums[0] / 1024.f + 1e-6f);
  DeviceBuffer<__nv_bfloat16> input(1024), output(1024);
  DeviceBuffer<float> weights(1024);
  input.Upload(x);
  weights.Upload(weight);
  InvokeVisionRmsNormBF16FP32Weight(input.data(), weights.data(), output.data(), 1, nullptr);
  const auto actual = output.Download();
  for (int i = 0; i < 1024; ++i) {
    const auto expected = __float2bfloat16_rn((__bfloat162float(x[i]) * inv) * weight[i]);
    EXPECT_EQ(__bfloat162float(actual[i]), __bfloat162float(expected)) << i;
  }
}

TEST(VisionKernelTest, RopeReordersQkvAndPreservesVForDifferentHeadCounts) {
  constexpr int kRows = 3;
  for (int heads : {16, 8, 4}) {
    const int width = heads * 64;
    std::vector<__nv_bfloat16> x(kRows * 3 * width);
    for (int i = 0; i < int(x.size()); ++i) x[i] = __float2bfloat16_rn((i % 37 - 18) / 8.f);
    // 第二图的第一个 token 重新使用第一图起点的位置表。
    std::vector<float> cos(kRows * 32), sin(kRows * 32);
    for (int i = 0; i < kRows * 32; ++i) {
      const float angle = (i / 32 == 1 ? 0.4f : 0.2f) + (i % 32) * 0.01f;
      cos[i] = std::cos(angle);
      sin[i] = std::sin(angle);
    }
    DeviceBuffer<__nv_bfloat16> input(x.size()), output(x.size());
    DeviceBuffer<float> cosine(cos.size()), sine(sin.size());
    input.Upload(x);
    cosine.Upload(cos);
    sine.Upload(sin);
    InvokeVisionQkvRopeHeads(input.data(), cosine.data(), sine.data(), output.data(), kRows, heads, nullptr);
    const auto actual = output.Download();
    for (int token = 0; token < kRows; ++token) {
      for (int group = 0; group < 3; ++group) {
        for (int c = 0; c < width; ++c) {
          const int base = token * 3 * width + group * width + c / 64 * 64;
          const int d = c % 64, r = d % 32;
          float value = __bfloat162float(x[base + d]);
          if (group < 2) {
            const float a = __bfloat162float(x[base + r]), b = __bfloat162float(x[base + r + 32]);
            value = d < 32 ? a * cos[token * 32 + r] - b * sin[token * 32 + r]
                           : b * cos[token * 32 + r] + a * sin[token * 32 + r];
          }
          EXPECT_EQ(__bfloat162float(actual[group * kRows * width + token * width + c]),
                    __bfloat162float(__float2bfloat16_rn(value)));
        }
      }
    }
  }
}

TEST(VisionKernelTest, EmptyWorkDoesNotLaunchKernels) {
  InvokeVisionRmsNormBF16FP32Weight(nullptr, nullptr, nullptr, 0, nullptr);
  InvokeVisionSwiGLU(nullptr, nullptr, 0, 8, nullptr);
  InvokeVisionQkvRope(nullptr, nullptr, nullptr, nullptr, 0, nullptr);
  InvokeVisionPixels(nullptr, nullptr, 0, 0, 0, nullptr, 0, nullptr);
  CHECK_NVIDIA_CUDA_ERROR(cudaGetLastError());
}

}  // namespace
}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
