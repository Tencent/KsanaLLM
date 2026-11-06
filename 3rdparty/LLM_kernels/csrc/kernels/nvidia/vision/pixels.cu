// Copyright 2026 Tencent Inc. All rights reserved.
// 将 uint8 RGB 归一化并排成 DeepSeek V4.1 使用的 P14 patches。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include "csrc/kernels/nvidia/vision/vision.h"
#include "csrc/utils/nvidia/cuda_utils.h"

using llm_kernels::utils::CheckNvidiaCUDAError;
namespace llm_kernels::nvidia {

namespace {
constexpr int kThreads = 256;
constexpr int kValues = 4;
constexpr int kTile = kThreads * kValues;

__device__ __forceinline__ uint32_t SourceIndex(uint32_t i, uint32_t width) {
  constexpr uint32_t p = 14;
  constexpr uint32_t area = p * p;
  uint32_t pixel = i % area;
  uint32_t channel = (i / area) % 3;
  uint32_t patch = i / (area * 3);
  uint32_t row = patch / (width / p) * p + pixel / p;
  uint32_t col = patch % (width / p) * p + pixel % p;
  return (row * width + col) * 3 + channel;
}
__global__ void Pixels(const uint8_t* input, const int64_t* descriptors, int64_t max_elements, int64_t input_elements,
                       __nv_bfloat16* output, int64_t output_elements) {
  const int64_t* d = descriptors + int64_t(blockIdx.y) * 4;
  const int64_t height = d[2], width = d[3];
  // descriptor 位于设备上；主机负责报错，设备仍保护尺寸和地址以避免非法访问。
  if (height < 14 || width < 14 || height % 14 || width % 14 || height > max_elements / 3 / width) return;
  const int64_t elements = height * width * 3;
  if (d[0] < 0 || d[1] < 0 || d[0] > input_elements - elements || d[1] > output_elements - elements) return;
  const uint32_t count = static_cast<uint32_t>(elements);
  uint32_t base = blockIdx.x * kTile;
  input += d[0];
  output += d[1];
#pragma unroll
  for (int j = 0; j < kValues; ++j) {
    uint32_t i = base + threadIdx.x + j * kThreads;
    if (i < count) {
      int centered = 2 * static_cast<int>(input[SourceIndex(i, d[3])]) - 255;
      // 与原 CPU 的 (pixel / 255 - 0.5) / 0.5 在全部 256 个取值上的 BF16 舍入一致。
      output[i] = __float2bfloat16_rn(__fmul_rn(static_cast<float>(centered), 1.f / 255.f));
    }
  }
}
}  // namespace
void InvokeVisionPixels(const uint8_t* input, const int64_t* descriptors, int64_t batch, int64_t max_elements,
                        int64_t input_elements, void* output, int64_t output_elements, cudaStream_t stream) {
  if (batch < 0 || batch > 65535 || input_elements < 0 || output_elements < 0) {
    throw std::runtime_error("Vision pixels: invalid batch or buffer element counts");
  }
  if (batch == 0) return;
  if (!input || !descriptors || !output || max_elements <= 0 || max_elements > std::numeric_limits<int32_t>::max()) {
    throw std::runtime_error("Vision pixels requires nonnull buffers and max_elements within int32 limits");
  }
  const dim3 grid(static_cast<unsigned>((max_elements + kTile - 1) / kTile), static_cast<unsigned>(batch));
  Pixels<<<grid, kThreads, 0, stream>>>(input, descriptors, max_elements, input_elements,
                                        static_cast<__nv_bfloat16*>(output), output_elements);
  CHECK_NVIDIA_CUDA_ERROR(cudaGetLastError());
}
}  // namespace llm_kernels::nvidia
