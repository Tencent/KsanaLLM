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

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace nvidia {

class CustomAllreduce;

constexpr uint32_t kCustomAllGatherRanks = 4;
// Per-rank input limit and minimum push slot size; each phase holds all ranks' inputs contiguously.
constexpr size_t kCustomAllGatherMaxBytes = 6 * 1024 * 1024;

// Prepared TP4/root-0 communicator; shares AllReduce's zero-filled slots/epoch on one stream.
// bytes/blocks > 0; bytes is 16-byte aligned and <= min(push_slot_bytes_, per-rank message limit).
// Each phase spans four slots for four inputs. All-zero 32-bit words are encoded as negative zero of T.
// Buffers are 16-byte aligned; input and optional shard-shaped residual must not overlap output.
// row_bytes=0 gathers along dim0; otherwise it is 16-byte aligned, divides bytes, and writes [row, rank, column].
template <typename T>
cudaError_t InvokeCustomAllGather(const void* input, void* output, size_t bytes, const CustomAllreduce& comm,
                                  int blocks, cudaStream_t stream, size_t row_bytes = 0,
                                  const void* residual = nullptr);

}  // namespace nvidia
}  // namespace llm_kernels
