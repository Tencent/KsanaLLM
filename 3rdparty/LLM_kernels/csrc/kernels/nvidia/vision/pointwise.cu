// Copyright 2026 Tencent Inc. All rights reserved.

#include <cuda_bf16.h>
#include <limits>
#include <stdexcept>
#include "csrc/kernels/nvidia/others/sglang/main/elementwise/vision_activation.cuh"
#include "csrc/kernels/nvidia/vision/vision.h"
#include "csrc/utils/nvidia/cuda_utils.h"

using llm_kernels::utils::CheckNvidiaCUDAError;
namespace llm_kernels::nvidia {
namespace {
// 保留 ATen 对 1024 维输入的 FP32 mean 归约顺序：每个 warp 一行，
// 四个独立累加器合并后按 1、2、4、8、16 的顺序进行 shuffle。
__global__ void norm(const __nv_bfloat16* input, const float* weight, __nv_bfloat16* output, int32_t rows) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  float acc[4] = {0, 0, 0, 0};
  float values[8][4];
#pragma unroll
  for (int step = 0; step < 8; ++step) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float value = __bfloat162float(input[row * 1024 + step * 128 + lane * 4 + j]);
      values[step][j] = value;
      acc[j] += value * value;
    }
  }
  float sum = ((acc[0] + acc[1]) + acc[2]) + acc[3];
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
  const float inv = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / 1024.f + 1.e-6f);
#pragma unroll
  for (int step = 0; step < 8; ++step) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = step * 128 + lane * 4 + j;
      output[row * 1024 + d] = __float2bfloat16_rn((values[step][j] * inv) * weight[d]);
    }
  }
}
// 二维图片的位置表按 token 排列，QKV 输出按 Q/K/V 分组。
template <int FixedWidth>
__global__ void qkv_rope(const __nv_bfloat16* qkv, const float* cos, const float* sin, __nv_bfloat16* out,
                         int32_t tokens, int32_t dynamic_width) {
  const int width = FixedWidth ? FixedWidth : dynamic_width;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens * width) return;
  const int token = i / width, c = i % width, head = c / 64, d = c % 64, r = d % 32;
  const float cv = cos[token * 32 + r], sv = sin[token * 32 + r];
#pragma unroll
  for (int qk = 0; qk < 2; ++qk) {
    const int base = token * (3 * width) + qk * width + head * 64;
    const float a = __bfloat162float(qkv[base + r]);
    const float b = __bfloat162float(qkv[base + r + 32]);
    const float value = d < 32 ? a * cv - b * sv : b * cv + a * sv;
    out[qk * tokens * width + i] = __float2bfloat16_rn(value);
  }
  out[2 * tokens * width + i] = qkv[token * (3 * width) + 2 * width + c];
}
}  // namespace
void InvokeVisionRmsNormBF16FP32Weight(const void* input, const float* weight, void* output, int32_t rows,
                                       cudaStream_t stream) {
  if (rows < 0 || rows > std::numeric_limits<int32_t>::max() / 1024) {
    throw std::runtime_error("Vision RMSNorm: rows * 1024 exceeds int32 indexing limits");
  }
  if (rows == 0) return;
  if (!input || !weight || !output) throw std::runtime_error("Vision RMSNorm requires nonnull buffers");
  norm<<<(rows + 7) / 8, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(input), weight,
                                           static_cast<__nv_bfloat16*>(output), rows);
  CHECK_NVIDIA_CUDA_ERROR(cudaGetLastError());
}

void InvokeVisionQkvRope(const void* input, const float* cos, const float* sin, void* output, int32_t rows,
                         cudaStream_t stream) {
  InvokeVisionQkvRopeHeads(input, cos, sin, output, rows, 16, stream);
}

void InvokeVisionQkvRopeHeads(const void* input, const float* cos, const float* sin, void* output, int32_t rows,
                              int32_t heads, cudaStream_t stream) {
  if (rows < 0 || heads <= 0 || heads > std::numeric_limits<int32_t>::max() / 192 ||
      int64_t(rows) * heads * 192 > std::numeric_limits<int32_t>::max()) {
    throw std::runtime_error("Vision RoPE requires positive heads and rows * heads * 192 within int32 limits");
  }
  if (rows == 0) return;
  if (!input || !cos || !sin || !output) throw std::runtime_error("Vision RoPE requires nonnull buffers");
  const int32_t width = heads * 64;
  const int32_t blocks = (int64_t(rows) * width + 255) / 256;
  if (heads == 16) {
    qkv_rope<1024><<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(input), cos, sin,
                                               static_cast<__nv_bfloat16*>(output), rows, width);
  } else {
    qkv_rope<0><<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(input), cos, sin,
                                            static_cast<__nv_bfloat16*>(output), rows, width);
  }
  CHECK_NVIDIA_CUDA_ERROR(cudaGetLastError());
}

void InvokeVisionSwiGLU(const void* input, void* output, int32_t rows, int32_t hidden, cudaStream_t stream) {
  constexpr int32_t kVectorElements = sglang_vision::device::kMaxVecBytes / sizeof(sglang_vision::bf16_t);
  if (rows < 0 || hidden <= 0 || hidden % kVectorElements ||
      int64_t(rows) * hidden * 2 > std::numeric_limits<int32_t>::max()) {
    throw std::runtime_error("Vision SwiGLU requires positive hidden divisible by 8 and int32 input indexing");
  }
  if (rows == 0) return;
  if (!input || !output || reinterpret_cast<uintptr_t>(input) % sglang_vision::device::kMaxVecBytes ||
      reinterpret_cast<uintptr_t>(output) % sglang_vision::device::kMaxVecBytes) {
    throw std::runtime_error("Vision SwiGLU requires nonnull input/output with 16-byte alignment");
  }
  sglang_vision::ActivationParams params{input, output, static_cast<uint32_t>(hidden), static_cast<uint32_t>(rows)};
  const int32_t vectors = hidden / kVectorElements;
  sglang_vision::act_and_mul_kernel<sglang_vision::bf16_t>
      <<<(int64_t(rows) * vectors + 255) / 256, 256, 0, stream>>>(params);
  CHECK_NVIDIA_CUDA_ERROR(cudaGetLastError());
}
}  // namespace llm_kernels::nvidia
