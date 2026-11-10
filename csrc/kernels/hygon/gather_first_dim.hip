/* Copyright 2026 Tencent Inc.  All rights reserved. */

#include "kernels/hygon/gather_first_dim.h"

#include <hip/hip_runtime.h>

namespace ksana_llm {
namespace {

__global__ void GatherFirstDimBytesKernel(const uint8_t* input, const int32_t* indices, size_t gathered_rows,
                                          size_t row_bytes, uint8_t* output) {
  const size_t row = blockIdx.x;
  if (row >= gathered_rows) {
    return;
  }
  const size_t source_row = static_cast<size_t>(indices[row]);
  const uint8_t* source = input + source_row * row_bytes;
  uint8_t* destination = output + row * row_bytes;

  const uintptr_t combined_address = reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination);
  if ((combined_address & (alignof(uint4) - 1)) == 0) {
    const size_t vector_count = row_bytes / sizeof(uint4);
    const auto* vector_source = reinterpret_cast<const uint4*>(source);
    auto* vector_destination = reinterpret_cast<uint4*>(destination);
    for (size_t vector = threadIdx.x; vector < vector_count; vector += blockDim.x) {
      vector_destination[vector] = vector_source[vector];
    }
    const size_t vector_bytes = vector_count * sizeof(uint4);
    for (size_t byte = vector_bytes + threadIdx.x; byte < row_bytes; byte += blockDim.x) {
      destination[byte] = source[byte];
    }
  } else {
    for (size_t byte = threadIdx.x; byte < row_bytes; byte += blockDim.x) {
      destination[byte] = source[byte];
    }
  }
}

}  // namespace

hipError_t InvokeHygonGatherFirstDim(const void* input, const int32_t* indices, size_t gathered_rows, size_t row_bytes,
                                     void* output, hipStream_t stream) {
  if (gathered_rows == 0 || row_bytes == 0) {
    return hipSuccess;
  }
  const size_t vector_work_items = (row_bytes + sizeof(uint4) - 1) / sizeof(uint4);
  unsigned int kThreads = 256;
  if (vector_work_items <= 64) {
    kThreads = 64;
  } else if (vector_work_items <= 128) {
    kThreads = 128;
  }
  hipLaunchKernelGGL(GatherFirstDimBytesKernel, dim3(gathered_rows), dim3(kThreads), 0, stream,
                     static_cast<const uint8_t*>(input), indices, gathered_rows, row_bytes,
                     static_cast<uint8_t*>(output));
  return hipGetLastError();
}

}  // namespace ksana_llm
