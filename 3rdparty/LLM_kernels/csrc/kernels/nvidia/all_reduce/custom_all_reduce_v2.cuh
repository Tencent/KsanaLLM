/*
 * Adapted from
 * https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/csrc/distributed/custom_all_reduce.cuh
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

#pragma once

#include "csrc/kernels/nvidia/all_reduce/custom_all_reduce_common.cuh"
#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels::nvidia::custom_all_reduce_v2 {

template <int NRanks>
struct PushParams {
  const void* input;
  void* output;
  uint8_t* workspaces[NRanks];
  uint64_t* counter;
  uint32_t slot_bytes;
  uint32_t rank;
  uint32_t num_vecs;
};

template <int NRanks>
struct PushEpoch {
  const PushParams<NRanks>& params;
  uint32_t phase;

  DINLINE explicit PushEpoch(const PushParams<NRanks>& p)
      : params(p), phase(reinterpret_cast<const uint32_t*>(p.counter)[1] & 1u) {}

  DINLINE void* slot(uint32_t dst, uint32_t src) const {
    return params.workspaces[dst] + (phase * NRanks + src) * params.slot_bytes;
  }

  DINLINE void commit() const {
    __syncthreads();
    if (threadIdx.x == 0) {
      const uint64_t delta = blockIdx.x == 0 ? (uint64_t{1} << 32) - (gridDim.x - 1) : uint64_t{1};
      asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" : : "l"(params.counter), "l"(delta) : "memory");
    }
  }
};

template <typename P>
DINLINE P load(const void* ptr, uint32_t index) {
  uint4 v;
  ptr = static_cast<const uint8_t*>(ptr) + kAllReducePackBytes * index;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return *reinterpret_cast<const P*>(&v);
}

template <typename P>
DINLINE void store(void* ptr, uint32_t index, const P& value) {
  const uint4 v = *reinterpret_cast<const uint4*>(&value);
  ptr = static_cast<uint8_t*>(ptr) + kAllReducePackBytes * index;
  asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

// A zero 32-bit word is the empty marker. Encode it as -0 without changing its value.
template <typename P>
DINLINE void encode(P& value) {
  auto* words = reinterpret_cast<uint32_t*>(&value);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (words[i] == 0) words[i] = sizeof(typename P::type) == 4 ? 0x80000000u : 0x8000u;
  }
}

template <typename P>
DINLINE bool empty(const P& value) {
  const auto* words = reinterpret_cast<const uint32_t*>(&value);
  return words[0] == 0 || words[1] == 0 || words[2] == 0 || words[3] == 0;
}

template <typename T, int NRanks>
DINLINE typename packed_t<T>::P reduce(typename packed_t<T>::P (&values)[NRanks]) {
  using P = typename packed_t<T>::P;
  auto sum = upcast(values[0]);
#pragma unroll
  for (int i = 1; i < NRanks; ++i) packed_assign_add(sum, upcast(values[i]));
  return downcast<P>(sum);
}

template <typename T, int NRanks>
__global__ void __launch_bounds__(1024, 1) one_shot(const __grid_constant__ PushParams<NRanks> params) {
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  using P = typename packed_t<T>::P;
  const PushEpoch<NRanks> epoch(params);
  const uint32_t tid = (blockIdx.x + gridDim.x * (threadIdx.x / 32)) * 32 + threadIdx.x % 32;
  const uint32_t stride = blockDim.x * gridDim.x;
  const auto* input = static_cast<const P*>(params.input);
  auto* output = static_cast<P*>(params.output);
  for (uint32_t i = tid; i < params.num_vecs; i += stride) {
    P value = input[i];
    encode(value);
#pragma unroll
    for (int r = 0; r < NRanks; ++r) store(epoch.slot(r, params.rank), i, value);
  }
  for (uint32_t i = tid; i < params.num_vecs; i += stride) {
    P values[NRanks];
    bool pending;
    do {
      pending = false;
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        values[r] = load<P>(epoch.slot(params.rank, r), i);
        pending |= empty(values[r]);
      }
    } while (pending);
    output[i] = reduce<T>(values);
#pragma unroll
    for (int r = 0; r < NRanks; ++r) static_cast<P*>(epoch.slot(params.rank, r))[i] = P{};
  }
  epoch.commit();
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename T, int NRanks>
__global__ void __launch_bounds__(1024, 1) two_shot(const __grid_constant__ PushParams<NRanks> params) {
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  using P = typename packed_t<T>::P;
  const PushEpoch<NRanks> epoch(params);
  const uint32_t chunk = (params.num_vecs + NRanks - 1) / NRanks;
  const auto chunk_length = [&](uint32_t r) { return min(chunk, params.num_vecs - min(params.num_vecs, r * chunk)); };
  const uint32_t warp = blockIdx.x + gridDim.x * (threadIdx.x / 32);
  const uint32_t tid = warp * 32 + threadIdx.x % 32;
  const uint32_t stride = blockDim.x * gridDim.x;
  const uint32_t peer = (params.rank + 1 + warp % (NRanks - 1)) % NRanks;
  const uint32_t warps = stride / 32;
  const uint32_t group_stride = 32 * (warps / (NRanks - 1) + (warp % (NRanks - 1) < warps % (NRanks - 1)));
  const uint32_t group_tid = (warp / (NRanks - 1)) * 32 + threadIdx.x % 32;
  const auto* input = static_cast<const P*>(params.input);
  auto* output = static_cast<P*>(params.output);
  for (uint32_t j = group_tid; j < chunk_length(peer); j += group_stride) {
    P value = input[peer * chunk + j];
    encode(value);
    store(epoch.slot(peer, params.rank), j, value);
  }
  for (uint32_t j = tid; j < chunk_length(params.rank); j += stride) {
    P values[NRanks];
    values[params.rank] = input[params.rank * chunk + j];
    bool pending;
    do {
      pending = false;
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        if (r != params.rank) {
          values[r] = load<P>(epoch.slot(params.rank, r), j);
          pending |= empty(values[r]);
        }
      }
    } while (pending);
    P value = reduce<T>(values);
    encode(value);
    output[params.rank * chunk + j] = value;
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if (r != params.rank) {
        store(epoch.slot(r, params.rank), chunk + j, value);
        static_cast<P*>(epoch.slot(params.rank, r))[j] = P{};
      }
    }
  }
  for (uint32_t j = group_tid; j < chunk_length(peer); j += group_stride) {
    P value;
    do {
      value = load<P>(epoch.slot(params.rank, peer), chunk + j);
    } while (empty(value));
    output[peer * chunk + j] = value;
    static_cast<P*>(epoch.slot(params.rank, peer))[chunk + j] = P{};
  }
  // AllGather also uses these slots and this epoch on the same stream.
  epoch.commit();
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename T, int NRanks>
void Launch(CustomAllreduce& comm, const T* input, T* output, uint32_t num_vecs, cudaStream_t stream) {
  using llm_kernels::utils::CheckNvidiaCUDAError;
  PushParams<NRanks> params{};
  params.input = input;
  params.output = output;
  params.counter = comm.push_counter_;
  params.slot_bytes = comm.push_slot_bytes_;
  params.rank = comm.rank_ - comm.root_rank_;
  params.num_vecs = num_vecs;
  for (int r = 0; r < NRanks; ++r) params.workspaces[r] = comm.push_workspaces_[r];
  uint32_t threads = 1024;
  for (uint32_t candidate : {128u, 256u, 512u}) {
    if ((num_vecs + candidate - 1) / candidate <= comm.push_blocks_) {
      threads = candidate;
      break;
    }
  }
  const size_t message_bytes = size_t{num_vecs} * kAllReducePackBytes;
  auto kernel =
      message_bytes <= CustomAllreduce::GetOneShotMaxMessageBytes(NRanks) ? one_shot<T, NRanks> : two_shot<T, NRanks>;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = llm_kernels::utils::GetEnablePDL();
  cudaLaunchConfig_t config{};
  config.gridDim = comm.push_blocks_;
  config.blockDim = threads;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  CHECK_NVIDIA_CUDA_ERROR(cudaLaunchKernelEx(&config, kernel, params));
}

}  // namespace llm_kernels::nvidia::custom_all_reduce_v2
