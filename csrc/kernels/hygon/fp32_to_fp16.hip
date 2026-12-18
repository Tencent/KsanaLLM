/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>

#include "device/hygon/hip_utils.h"
#include "kernels/hygon/basic_kernel_wrapper.h"

namespace ksana_llm {

template <typename T, typename U>
__global__ void CastWeightKernel(const T* input, U* output, size_t element_count) {
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < element_count; i += stride) {
    output[i] = static_cast<U>(static_cast<float>(input[i]));
  }
}

template <typename T, typename U>
Status CastWeight(const T* input, void* output, size_t element_count, hipStream_t stream) {
  if (element_count == 0) {
    return Status();
  }
  if (input == nullptr || output == nullptr || static_cast<const void*>(input) == output) {
    return Status(RET_INVALID_ARGUMENT, "Weight conversion requires distinct, non-null device buffers.");
  }
  constexpr size_t kBlockSize = 256;
  const size_t block_count = std::min<size_t>(element_count / kBlockSize + (element_count % kBlockSize != 0), 65535);
  hipLaunchKernelGGL((CastWeightKernel<T, U>), dim3(static_cast<unsigned int>(block_count)), dim3(kBlockSize), 0,
                     stream, input, static_cast<U*>(output), element_count);
  HIP_CHECK(hipGetLastError());
  return Status();
}

Status CastFp32ToFp16(const float* input, void* output, size_t element_count, hipStream_t stream) {
  return CastWeight<float, __half>(input, output, element_count, stream);
}

Status CastBf16ToFp16(const void* input, void* output, size_t element_count, hipStream_t stream) {
  return CastWeight<hip_bfloat16, __half>(static_cast<const hip_bfloat16*>(input), output, element_count, stream);
}

template <typename T>
Status CastWeightOutput(const void* input, void* output, DataType output_dtype, size_t element_count,
                        hipStream_t stream) {
  switch (output_dtype) {
    case TYPE_FP32:
      return CastWeight<T, float>(static_cast<const T*>(input), output, element_count, stream);
    case TYPE_FP16:
      return CastWeight<T, __half>(static_cast<const T*>(input), output, element_count, stream);
    case TYPE_BF16:
      return CastWeight<T, hip_bfloat16>(static_cast<const T*>(input), output, element_count, stream);
    default:
      return Status(RET_INVALID_ARGUMENT, "DCU weight conversion requires FP32, FP16 or BF16 output.");
  }
}

Status CastWeightType(const void* input, DataType input_dtype, void* output, DataType output_dtype,
                      size_t element_count, hipStream_t stream) {
  switch (input_dtype) {
    case TYPE_FP32:
      return CastWeightOutput<float>(input, output, output_dtype, element_count, stream);
    case TYPE_FP16:
      return CastWeightOutput<__half>(input, output, output_dtype, element_count, stream);
    case TYPE_BF16:
      return CastWeightOutput<hip_bfloat16>(input, output, output_dtype, element_count, stream);
    default:
      return Status(RET_INVALID_ARGUMENT, "DCU weight conversion requires FP32, FP16 or BF16 input.");
  }
}

}  // namespace ksana_llm
