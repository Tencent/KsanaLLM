/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/nvidia/expert_load_monitor.h"

namespace ksana_llm {
namespace {

constexpr int kThreads = 256;

// One atomicAdd per route. Negative ids are padding or remapped away: ignored.
__global__ void ExpertLoadCountKernel(const int32_t* ids, int routes, int experts, uint64_t* counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) return;
  const int32_t expert = ids[i];
  // atomicAdd only declares its 64-bit overload for unsigned long long.
  if (expert >= 0 && expert < experts) {
    atomicAdd(reinterpret_cast<unsigned long long*>(counts + expert), 1ULL);  // NOLINT(runtime/int)
  }
}

}  // namespace

cudaError_t InvokeExpertLoadCount(const int32_t* ids, int routes, int experts, uint64_t* counts,
                                  cudaStream_t stream) {
  if (routes <= 0) return cudaSuccess;
  const int blocks = (routes + kThreads - 1) / kThreads;
  // Clear any prior sticky error on this thread so unrelated CUDA failures do not disable the monitor.
  (void)cudaGetLastError();
  ExpertLoadCountKernel<<<blocks, kThreads, 0, stream>>>(ids, routes, experts, counts);
  // Returned for the caller to disable the monitor; the forward path must not abort.
  return cudaGetLastError();
}

}  // namespace ksana_llm
