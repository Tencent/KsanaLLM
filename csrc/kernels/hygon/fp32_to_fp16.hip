/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>

#include "device/hygon/hip_utils.h"
#include "kernels/hygon/basic_kernel_wrapper.h"

namespace ksana_llm {

template <typename T>
__global__ void CastToFp16Kernel(const T* input, __half* output, size_t element_count) {
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < element_count; i += stride) {
    output[i] = __float2half(static_cast<float>(input[i]));
  }
}

template <typename T>
Status CastToFp16(const T* input, void* output, size_t element_count, hipStream_t stream) {
  if (element_count == 0) {
    return Status();
  }
  if (input == nullptr || output == nullptr || static_cast<const void*>(input) == output) {
    return Status(RET_INVALID_ARGUMENT, "FP16 conversion requires distinct, non-null device buffers.");
  }
  constexpr size_t kBlockSize = 256;
  const size_t block_count = std::min<size_t>(element_count / kBlockSize + (element_count % kBlockSize != 0), 65535);
  hipLaunchKernelGGL(CastToFp16Kernel<T>, dim3(static_cast<unsigned int>(block_count)), dim3(kBlockSize), 0, stream,
                     input, static_cast<__half*>(output), element_count);
  HIP_CHECK(hipGetLastError());
  return Status();
}

Status CastFp32ToFp16(const float* input, void* output, size_t element_count, hipStream_t stream) {
  return CastToFp16(input, output, element_count, stream);
}

Status CastBf16ToFp16(const void* input, void* output, size_t element_count, hipStream_t stream) {
  return CastToFp16(static_cast<const hip_bfloat16*>(input), output, element_count, stream);
}

}  // namespace ksana_llm
