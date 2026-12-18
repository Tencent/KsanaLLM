/*
 * Adapted from
 * https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/csrc/distributed/nvlink_comm.cuh
 * https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/include/sgl_kernel/distributed/communicator.cuh
 *
 * Copyright 2023-2024 SGLang Team
 * Copyright (c) 2026, Tencent Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "csrc/kernels/nvidia/all_gather/custom_all_gather.h"

#include "csrc/kernels/nvidia/all_reduce/custom_all_reduce_v2.cuh"
#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {
namespace {

using custom_all_reduce_v2::PushEpoch;

struct PushParams : custom_all_reduce_v2::PushParams<kCustomAllGatherRanks> {
  const void* residual;
  uint32_t row_vectors;
};

template <typename T, bool HasResidual, bool Permute, bool UsePDL>
__global__ __launch_bounds__(1024, 1) void PushAllGather(const __grid_constant__ PushParams params) {
#if __CUDACC_VER_MAJOR__ >= 13 && __CUDA_ARCH__ >= 900
  asm(".pragma \"enable_smem_spilling\";");
#endif
  using P = typename packed_t<T>::P;
  const uint32_t tid = (blockIdx.x + gridDim.x * (threadIdx.x / 32)) * 32 + threadIdx.x % 32;
  const uint32_t stride = blockDim.x * gridDim.x;
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
  if constexpr (UsePDL) asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const PushEpoch<kCustomAllGatherRanks> epoch(params);
  void* push_ptrs[kCustomAllGatherRanks];
  // slot(peer, 0) is the phase base; AllGather uses all four slots contiguously.
  // Rank r writes [r * bytes, (r + 1) * bytes) within a phase of four * slot_bytes.
#pragma unroll
  for (uint32_t peer = 0; peer < kCustomAllGatherRanks; ++peer) {
    push_ptrs[peer] = static_cast<P*>(epoch.slot(peer, 0)) + params.rank * params.num_vecs;
  }
  for (uint32_t i = tid; i < params.num_vecs; i += stride) {
    P value = static_cast<const P*>(params.input)[i];
    if constexpr (HasResidual) {
      P values[2] = {value, static_cast<const P*>(params.residual)[i]};
      value = custom_all_reduce_v2::reduce<T>(values);
    }
    custom_all_reduce_v2::encode(value);
#pragma unroll
    for (uint32_t peer = 0; peer < kCustomAllGatherRanks; ++peer) {
      custom_all_reduce_v2::store(push_ptrs[peer], i, value);
    }
  }
  void* poll_base = epoch.slot(params.rank, 0);
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
  if constexpr (UsePDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  for (uint32_t i = tid; i < kCustomAllGatherRanks * params.num_vecs; i += stride) {
    P value;
    do {
      value = custom_all_reduce_v2::load<P>(poll_base, i);
    } while (custom_all_reduce_v2::empty(value));
    uint32_t output_index = i;
    if constexpr (Permute) {
      const uint32_t source_rank = i / params.num_vecs;
      const uint32_t source_index = i % params.num_vecs;
      const uint32_t row = source_index / params.row_vectors;
      const uint32_t column = source_index % params.row_vectors;
      output_index = (row * kCustomAllGatherRanks + source_rank) * params.row_vectors + column;
    }
    static_cast<P*>(params.output)[output_index] = value;
    asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};"
                 :
                 : "l"(static_cast<P*>(poll_base) + i), "r"(0u)
                 : "memory");
  }
  epoch.commit();
}

template <typename T, bool Permute>
cudaError_t Launch(const PushParams& params, int blocks, int threads, cudaStream_t stream) {
  const bool use_pdl = llm_kernels::utils::GetEnablePDL();
  auto kernel = params.residual != nullptr
                    ? (use_pdl ? PushAllGather<T, true, Permute, true> : PushAllGather<T, true, Permute, false>)
                    : (use_pdl ? PushAllGather<T, false, Permute, true> : PushAllGather<T, false, Permute, false>);
  LAUNCH_KERNEL_WITH_PDL(kernel, dim3(blocks), dim3(threads), 0, stream, params);
  return cudaGetLastError();
}

}  // namespace

template <typename T>
cudaError_t InvokeCustomAllGather(const void* input, void* output, size_t bytes, const CustomAllreduce& comm,
                                  int blocks, cudaStream_t stream, size_t row_bytes, const void* residual) {
  KLLM_KERNEL_CHECK_WITH_INFO(bytes > 0 && bytes % kAllReducePackBytes == 0 && bytes <= comm.push_slot_bytes_,
                              "Custom AllGather requires packed bytes within the per-rank slot capacity");
  KLLM_KERNEL_CHECK_WITH_INFO(row_bytes == 0 || (row_bytes % kAllReducePackBytes == 0 && bytes % row_bytes == 0),
                              "Invalid Custom AllGather row layout");
  PushParams params{};
  params.input = input;
  params.output = output;
  params.residual = residual;
  params.counter = comm.push_counter_;
  params.slot_bytes = comm.push_slot_bytes_;
  params.rank = comm.rank_;
  params.num_vecs = bytes / kAllReducePackBytes;
  params.row_vectors = row_bytes / kAllReducePackBytes;
  for (uint32_t peer = 0; peer < kCustomAllGatherRanks; ++peer) {
    params.workspaces[peer] = comm.push_workspaces_[peer];
  }
  int threads = 1024;
  for (const int candidate : {128, 256, 384, 512}) {
    if ((kCustomAllGatherRanks * params.num_vecs + candidate - 1) / candidate <= static_cast<uint32_t>(blocks)) {
      threads = candidate;
      break;
    }
  }
  return row_bytes == 0 ? Launch<T, false>(params, blocks, threads, stream)
                        : Launch<T, true>(params, blocks, threads, stream);
}

template cudaError_t InvokeCustomAllGather<float>(const void*, void*, size_t, const CustomAllreduce&, int, cudaStream_t,
                                                  size_t, const void*);
template cudaError_t InvokeCustomAllGather<half>(const void*, void*, size_t, const CustomAllreduce&, int, cudaStream_t,
                                                 size_t, const void*);
template cudaError_t InvokeCustomAllGather<__nv_bfloat16>(const void*, void*, size_t, const CustomAllreduce&, int,
                                                          cudaStream_t, size_t, const void*);

}  // namespace nvidia
}  // namespace llm_kernels
