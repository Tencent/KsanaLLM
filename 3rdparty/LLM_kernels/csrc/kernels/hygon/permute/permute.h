/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace llm_kernels {
namespace hygon {

// Permute (1, 0, 2) on a row-major tensor of shape [tp_size, h, row_bytes] —
// i.e. swap the outer two dims. The last dim is treated as opaque bytes so a
// single kernel covers fp16/bf16/fp32/int32 without per-dtype dispatch. Used
// by the DCU TP=2 AllGather path (csrc/layers/hygon/rccl_all_gather_layer.cpp)
// to fold the gathered tp-major buffer into the model's h-major layout.
//
// Preconditions:
//   - `in` and `out` are 16-byte aligned device pointers (KsanaLLM device
//     allocations satisfy this).
//   - `in` and `out` do not overlap.
//   - `row_bytes`, `tp_size`, `h` are all > 0.
// If `row_bytes % 16 == 0` (always true for Qwen2 / Llama hidden dims at
// supported TP), the kernel streams 128-bit `uint4` chunks. Otherwise it
// falls back to a per-byte loop.
void InvokePermute102Bytes(const void* in, void* out, int tp_size, int h, size_t row_bytes, hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
