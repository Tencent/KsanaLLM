/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/engram_gather.h"

namespace ksana_llm {
namespace {

constexpr int kGatherThreads = 256;

template <typename VecT>
__global__ void EngramGatherKernel(const VecT* __restrict__ table, const int32_t* __restrict__ indices,
                                   int64_t vec_per_row, VecT* __restrict__ out) {
  const int64_t row = blockIdx.x;
  const VecT* src = table + static_cast<int64_t>(indices[row]) * vec_per_row;
  VecT* dst = out + row * vec_per_row;
  for (int64_t i = threadIdx.x; i < vec_per_row; i += blockDim.x) {
    dst[i] = src[i];
  }
}

}  // namespace

void LaunchEngramGather(const void* table, const int32_t* indices, int64_t count, int64_t row_bytes, void* out,
                        void* stream) {
  if (count <= 0 || row_bytes <= 0) {
    return;
  }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  // One block per gathered row. Row sizes are tiny (a few hundred bytes), so the block stays
  // well below occupancy limits even for large token counts.
  if (row_bytes % sizeof(int4) == 0) {
    const int64_t vec = row_bytes / sizeof(int4);
    EngramGatherKernel<int4><<<static_cast<unsigned int>(count), kGatherThreads, 0, cuda_stream>>>(
        static_cast<const int4*>(table), indices, vec, static_cast<int4*>(out));
  } else if (row_bytes % sizeof(int2) == 0) {
    const int64_t vec = row_bytes / sizeof(int2);
    EngramGatherKernel<int2><<<static_cast<unsigned int>(count), kGatherThreads, 0, cuda_stream>>>(
        static_cast<const int2*>(table), indices, vec, static_cast<int2*>(out));
  } else {
    EngramGatherKernel<unsigned char><<<static_cast<unsigned int>(count), kGatherThreads, 0, cuda_stream>>>(
        static_cast<const unsigned char*>(table), indices, row_bytes, static_cast<unsigned char*>(out));
  }
}

}  // namespace ksana_llm
