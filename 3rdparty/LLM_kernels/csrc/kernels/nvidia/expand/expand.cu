/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include "expand.h"

#include <cuda_runtime.h>
#include "csrc/utils/nvidia/cuda_type_utils.cuh"

namespace llm_kernels {
namespace nvidia {

template <typename T>
__global__ void InvokeExpandKernel(const T* input, T* output, const int32_t m, const int32_t expand_num,
                                   const int32_t n, const size_t stride) {
  int t = blockIdx.x;
  int h = blockIdx.y;

  for (int d = threadIdx.x; d < n; d += blockDim.x) {
    if (t < m && h < expand_num) {
      size_t input_idx = t * n + d;
      size_t output_idx = t * (expand_num * (n + stride)) + h * (n + stride) + d + stride;
      output[output_idx] = input[input_idx];
    }
  }
}

template <typename T>
void InvokeExpand(const T* input, T* output, const int32_t m, const int32_t expand_num, const int32_t n,
                  const size_t stride, cudaStream_t stream) {
  int threads_per_block = min(n, 1024);
  dim3 block_size(threads_per_block);
  dim3 grid_size(m, expand_num);
  InvokeExpandKernel<T><<<grid_size, block_size, 0, stream>>>(input, output, m, expand_num, n, stride);
}

template void InvokeExpand(const float* input, float* output, const int32_t m, const int32_t expand_num,
                           const int32_t n, const size_t stride, cudaStream_t stream);
template void InvokeExpand(const half* input, half* output, const int32_t m, const int32_t expand_num, const int32_t n,
                           const size_t stride, cudaStream_t stream);
#ifdef ENABLE_BF16
template void InvokeExpand(const __nv_bfloat16* input, __nv_bfloat16* output, const int32_t m, const int32_t expand_num,
                           const int32_t n, const size_t stride, cudaStream_t stream);
#endif

}  // namespace nvidia
}  // namespace llm_kernels
