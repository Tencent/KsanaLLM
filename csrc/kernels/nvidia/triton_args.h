/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <cuda.h>
#include <fmt/format.h>

#include <array>
#include <cstddef>
#include <string>
#include <type_traits>

namespace ksana_llm {

// Ceiling division, used by the triton kernel wrappers to compute grid dims
// from tile sizes: ceil(a / b) without floating point.
template <typename T>
inline T CeilDiv(T a, T b) {
  return (a + b - 1) / b;
}

// Smallest power of two >= v, mirroring triton.next_power_of_2.
template <typename T>
inline T NextPowerOfTwo(T v) {
  T p = 1;
  while (p < v) {
    p <<= 1;
  }
  return p;
}

// Triton >= 3.x appends two implicit CUdeviceptr params (global_scratch,
// profile_scratch) to the compiled kernel's .param list; supplying NULL is
// safe for kernels that don't reference them. The value is zero and never
// modified, so all callers may share a single instance.
inline CUdeviceptr kTritonScratchZero = 0;

// Append the two Triton >= 3.x implicit scratch params to an args list.
// Usage:
//   auto args = TritonArgs(&a, &b, &n);
//   InvokeTritonKernel(kernel_name, args.data(), ...);
// Returns a stack-allocated std::array; no overhead vs. hand-writing the two
// extra slots.
template <typename... Args>
inline std::array<void*, sizeof...(Args) + 2> TritonArgs(Args*... pointers) {
  return {static_cast<void*>(pointers)..., &kTritonScratchZero, &kTritonScratchZero};
}

// Format a kernel specialization-key value into the token expected by the AOT
// artifact file name (see TritonWrapper::ConstructKernelName). Single shared
// definition for all triton kernel wrappers: the spelling must stay in sync
// with the cubin generator scripts, and a diverging copy only fails at run
// time (ResolveKernelArtifact throws), so never fork it.
template <typename T>
inline std::string ConvertToString(const T& value) {
  if constexpr (std::is_same_v<T, int>) {
    return std::to_string(value);
  } else if constexpr (std::is_same_v<T, bool>) {
    return value ? "True" : "False";
  } else if constexpr (std::is_same_v<T, size_t>) {
    return std::to_string(value);
  } else if constexpr (std::is_same_v<T, float>) {
    return fmt::format("{:g}", value);
  } else {
    return "Unknown";
  }
}

}  // namespace ksana_llm
