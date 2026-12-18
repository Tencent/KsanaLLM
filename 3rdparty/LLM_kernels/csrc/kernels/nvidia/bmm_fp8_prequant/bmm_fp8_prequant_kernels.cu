/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "csrc/kernels/nvidia/bmm_fp8_prequant/bmm_fp8_prequant_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

#include "csrc/utils/nvidia/cuda_utils.h"

#ifdef ENABLE_FP8
#  include <cuda_fp8.h>
#endif

namespace llm_kernels {
namespace nvidia {
namespace {

#ifdef ENABLE_FP8

constexpr float kLocalAbsmaxFloor = 1e-10f;
constexpr float kFp8E4m3Max = 448.0f;
// DeepGEMM's block-32 activation scales group the contraction dim in strides of 32
// and the eager quantizer spends one int4 (16 bf16) per thread, so a 32-element
// group is exactly two lanes wide.
constexpr int kScaleGroupSize = 32;
constexpr int kLanesPerGroup = 2;
constexpr int kElementsPerLane = kScaleGroupSize / kLanesPerGroup;
constexpr int kSubwarpsPerBlock = 128;
constexpr int kThreadsPerBlock = kSubwarpsPerBlock * kLanesPerGroup;
constexpr int kVecBytes = sizeof(int4);

static_assert(kElementsPerLane == 16, "the eager quantizer consumes 16 elements per lane");

// One CTA per activation row. Every subwarp of two lanes owns one 32-element scale
// group of the row, so the row is a strided loop over `k / 32` groups.
template <typename T, bool GROUP_MAJOR_INPUT = false>
__global__ void bmm_grouped_prequant_kernel(const T* __restrict__ input, uint8_t* __restrict__ a_q,
                                            float* __restrict__ a_s, int tokens, int group_num, int group, int k,
                                            int scale_pitch, int grouped_rows = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
#endif
  const int t = static_cast<int>(blockIdx.x);
  const int scale_groups = k / kScaleGroupSize;
  const int subwarp = threadIdx.x / kLanesPerGroup;
  const int lane = threadIdx.x % kLanesPerGroup;
  uint8_t* q_row = a_q + static_cast<size_t>(t) * k;

  if (t >= tokens) {
    // Tail rows only keep the workspace (and the canary) deterministic: DeepGEMM's
    // activation TMA stops at `tokens` rows, its scale TMA at align(tokens, 4).
    for (int i = threadIdx.x * kVecBytes; i < k; i += kThreadsPerBlock * kVecBytes) {
      *reinterpret_cast<int4*>(q_row + i) = int4{0, 0, 0, 0};
    }
    if (lane == 0) {
      for (int c = subwarp; c < scale_groups; c += kSubwarpsPerBlock) {
        a_s[static_cast<size_t>(c) * scale_pitch + t] = 0.0f;
      }
    }
    return;
  }

  const T* row = input;
  if constexpr (!GROUP_MAJOR_INPUT) {
    row += (static_cast<int64_t>(t) * group_num + group) * k;
  }
  for (int c = subwarp; c < scale_groups; c += kSubwarpsPerBlock) {
    const int offset = c * kScaleGroupSize + lane * kElementsPerLane;
    const T* src = row + offset;
    if constexpr (GROUP_MAJOR_INPUT) {
      const int width = k / group_num;
      src = input + (static_cast<int64_t>(offset / width) * grouped_rows + t) * width + offset % width;
    }
    // Alias an int4 array (not a T array) so the vector loads stay 16-byte aligned.
    constexpr int kVecsPerLane = kElementsPerLane * sizeof(T) / kVecBytes;
    static_assert(kElementsPerLane * sizeof(T) == kVecsPerLane * kVecBytes, "one lane reads whole int4s");
    int4 raw[kVecsPerLane];
    T* vals = reinterpret_cast<T*>(raw);
#  pragma unroll
    for (int v = 0; v < kVecsPerLane; ++v) {
      raw[v] = reinterpret_cast<const int4*>(src)[v];
    }

    float local_absmax = kLocalAbsmaxFloor;
#  pragma unroll
    for (int i = 0; i < kElementsPerLane; ++i) {
      local_absmax = fmaxf(local_absmax, fabsf(static_cast<float>(vals[i])));
    }
    // Both lanes of the pair hold the group amax afterwards.
    local_absmax = fmaxf(local_absmax, __shfl_xor_sync(0xffffffffu, local_absmax, 1));

    // The eager quantizer divides by amax / 448 (instead of multiplying by the
    // reciprocal) to keep the rounding identical; so does this kernel.
    const float y_scale_inv = local_absmax / kFp8E4m3Max;
    if (lane == 0) {
      a_s[static_cast<size_t>(c) * scale_pitch + t] = y_scale_inv;
    }

    int4 q_vec;
    auto* pairs = reinterpret_cast<__nv_fp8x2_storage_t*>(&q_vec);
#  pragma unroll
    for (int i = 0; i < kElementsPerLane / 2; ++i) {
      const float2 scaled = {static_cast<float>(vals[2 * i]) / y_scale_inv,
                             static_cast<float>(vals[2 * i + 1]) / y_scale_inv};
      pairs[i] = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<int4*>(q_row + offset) = q_vec;
  }
}

template <typename T>
void LaunchBmmGroupedPrequant(const void* input, void* a_q, void* a_s, int tokens, int rows, int group_num, int group,
                              int k, cudaStream_t stream) {
  LAUNCH_KERNEL_WITH_PDL(bmm_grouped_prequant_kernel<T>, dim3(static_cast<unsigned>(rows)), dim3(kThreadsPerBlock),
                         0, stream, static_cast<const T*>(input), static_cast<uint8_t*>(a_q),
                         static_cast<float*>(a_s), tokens, group_num, group, k, rows, 0);
}

// All-group variant: one CTA per (group, row), so a single launch quantizes the whole
// [tokens, group_num, k] activation into [group_num, rows, k] FP8 with MN-major scales. The
// group's live row count goes to masked_m on the way, because the masked grouped GEMM masks
// whole M tiles on it and a per-step host memcpy would serialize the compute stream.
template <typename T>
__global__ void bmm_all_groups_prequant_kernel(const T* __restrict__ input, uint8_t* __restrict__ a_q,
                                               float* __restrict__ a_s, int* __restrict__ masked_m, int tokens,
                                               int group_num, int k, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
#endif
  const int group = blockIdx.y;
  const int t = blockIdx.x;
  const int scale_groups = k / kScaleGroupSize;
  const int subwarp = threadIdx.x / kLanesPerGroup;
  const int lane = threadIdx.x % kLanesPerGroup;
  uint8_t* q_row = a_q + (static_cast<size_t>(group) * rows + t) * k;
  float* s_group = a_s + static_cast<size_t>(group) * scale_groups * rows;

  if (t == 0 && threadIdx.x == 0) {
    masked_m[group] = tokens;
  }

  if (t >= tokens) {
    // Only the rows of the last (at most one M tile tall) tile are ever read back, so the tail is
    // zeroed row by row; stale activations and non-finite scales never reach the promotion.
    for (int i = threadIdx.x * kVecBytes; i < k; i += kThreadsPerBlock * kVecBytes) {
      *reinterpret_cast<int4*>(q_row + i) = int4{0, 0, 0, 0};
    }
    if (lane == 0) {
      for (int c = subwarp; c < scale_groups; c += kSubwarpsPerBlock) {
        s_group[static_cast<size_t>(c) * rows + t] = 0.0f;
      }
    }
    return;
  }

  const T* row = input + (static_cast<int64_t>(t) * group_num + group) * k;
  for (int c = subwarp; c < scale_groups; c += kSubwarpsPerBlock) {
    const int offset = c * kScaleGroupSize + lane * kElementsPerLane;
    constexpr int kVecsPerLane = kElementsPerLane * sizeof(T) / kVecBytes;
    static_assert(kElementsPerLane * sizeof(T) == kVecsPerLane * kVecBytes, "one lane reads whole int4s");
    int4 raw[kVecsPerLane];
    T* vals = reinterpret_cast<T*>(raw);
#  pragma unroll
    for (int v = 0; v < kVecsPerLane; ++v) {
      raw[v] = reinterpret_cast<const int4*>(row + offset)[v];
    }

    float local_absmax = kLocalAbsmaxFloor;
#  pragma unroll
    for (int i = 0; i < kElementsPerLane; ++i) {
      local_absmax = fmaxf(local_absmax, fabsf(static_cast<float>(vals[i])));
    }
    local_absmax = fmaxf(local_absmax, __shfl_xor_sync(0xffffffffu, local_absmax, 1));

    const float y_scale_inv = local_absmax / kFp8E4m3Max;
    if (lane == 0) {
      s_group[static_cast<size_t>(c) * rows + t] = y_scale_inv;
    }

    int4 q_vec;
    auto* pairs = reinterpret_cast<__nv_fp8x2_storage_t*>(&q_vec);
#  pragma unroll
    for (int i = 0; i < kElementsPerLane / 2; ++i) {
      const float2 scaled = {static_cast<float>(vals[2 * i]) / y_scale_inv,
                             static_cast<float>(vals[2 * i + 1]) / y_scale_inv};
      pairs[i] = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<int4*>(q_row + offset) = q_vec;
  }
}

template <typename T>
void LaunchBmmAllGroupsPrequant(const void* input, void* a_q, void* a_s, int* masked_m, int tokens, int rows,
                                int group_num, int k, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(group_num));
  LAUNCH_KERNEL_WITH_PDL(bmm_all_groups_prequant_kernel<T>, grid, dim3(kThreadsPerBlock), 0, stream,
                         static_cast<const T*>(input), static_cast<uint8_t*>(a_q), static_cast<float*>(a_s), masked_m,
                         tokens, group_num, k, rows);
}

// [group_num, rows, n] group-major -> [tokens, group_num, n] token-major. At decode sizes the
// payload is a few hundred KiB, so one 16-byte vectorized copy per (row, group) is enough; the
// grouped GEMM cannot store there directly because its D base must be one contiguous group column.
template <typename T>
__global__ void bmm_unpack_grouped_output_kernel(const T* __restrict__ grouped, T* __restrict__ output, int group_num,
                                                 int n, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
#endif
  const int t = blockIdx.x;
  const int group = blockIdx.y;
  const int vecs = n * static_cast<int>(sizeof(T)) / kVecBytes;
  const int4* src = reinterpret_cast<const int4*>(grouped + (static_cast<size_t>(group) * rows + t) * n);
  int4* dst = reinterpret_cast<int4*>(output + (static_cast<size_t>(t) * group_num + group) * n);
  for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
    dst[i] = src[i];
  }
}

#endif  // ENABLE_FP8

}  // namespace

template <typename T>
void InvokeBmmGroupedPrequantFp8E4m3(const void* input, void* a_q, void* a_s, int tokens, int rows, int group_num,
                                     int group, int k, int block_size, cudaStream_t stream) {
#ifdef ENABLE_FP8
  if (block_size != kScaleGroupSize) {
    throw std::runtime_error("The fused grouped Bmm pre-quant only supports block " + std::to_string(kScaleGroupSize) +
                             " activations, got " + std::to_string(block_size));
  }
  if (tokens <= 0 || rows <= 0 || k <= 0) {
    return;
  }
  if (!(rows >= tokens && rows % 4 == 0 && k % kScaleGroupSize == 0 && group >= 0 && group < group_num)) {
    throw std::runtime_error("Invalid grouped pre-quant request: tokens=" + std::to_string(tokens) +
                             ", rows=" + std::to_string(rows) + ", k=" + std::to_string(k) +
                             ", group=" + std::to_string(group) + "/" + std::to_string(group_num));
  }
  LaunchBmmGroupedPrequant<T>(input, a_q, a_s, tokens, rows, group_num, group, k, stream);
#else
  throw std::runtime_error("FP8 is not supported in this build. Please enable FP8 support.");
#endif
}

template <typename T>
void InvokeBmmAllGroupsPrequantFp8E4m3(const void* input, void* a_q, void* a_s, int* masked_m, int tokens, int rows,
                                       int group_num, int k, int block_size, cudaStream_t stream) {
#ifdef ENABLE_FP8
  if (block_size != kScaleGroupSize) {
    throw std::runtime_error("The fused grouped Bmm pre-quant only supports block " + std::to_string(kScaleGroupSize) +
                             " activations, got " + std::to_string(block_size));
  }
  if (tokens <= 0) {
    return;
  }
  if (!(rows >= tokens && rows % 4 == 0 && k % kScaleGroupSize == 0 && group_num > 0)) {
    throw std::runtime_error("Invalid all-group pre-quant request: tokens=" + std::to_string(tokens) +
                             ", rows=" + std::to_string(rows) + ", k=" + std::to_string(k) +
                             ", groups=" + std::to_string(group_num));
  }
  LaunchBmmAllGroupsPrequant<T>(input, a_q, a_s, masked_m, tokens, rows, group_num, k, stream);
#else
  throw std::runtime_error("FP8 is not supported in this build. Please enable FP8 support.");
#endif
}

void InvokeBmmGroupedOutputQuantFp8E4m3(const void* input, void* a_q, void* a_s, int tokens, int rows, int group_num,
                                        int width, int grouped_rows, cudaStream_t stream) {
#ifdef ENABLE_FP8
  if (tokens <= 0) {
    return;
  }
  if (rows < tokens || rows % 4 != 0 || group_num <= 0 || width <= 0 || width % kScaleGroupSize != 0 ||
      grouped_rows < tokens) {
    throw std::runtime_error("Invalid group-major Bmm output quantization shape");
  }
  constexpr auto kernel = bmm_grouped_prequant_kernel<__nv_bfloat16, true>;
  LAUNCH_KERNEL_WITH_PDL(kernel, dim3(static_cast<unsigned>(rows)), dim3(kThreadsPerBlock), 0, stream,
                         static_cast<const __nv_bfloat16*>(input), static_cast<uint8_t*>(a_q),
                         static_cast<float*>(a_s), tokens, group_num, 0, group_num * width, rows, grouped_rows);
#else
  throw std::runtime_error("FP8 is not supported in this build. Please enable FP8 support.");
#endif
}

template <typename T>
void InvokeBmmUnpackGroupedOutput(const void* grouped, void* output, int tokens, int rows, int group_num, int n,
                                  cudaStream_t stream) {
#ifdef ENABLE_FP8
  if (tokens <= 0 || n <= 0) {
    return;
  }
  if (!(rows >= tokens && group_num > 0 && n % (kVecBytes / 2) == 0)) {
    throw std::runtime_error("Invalid grouped output unpack: tokens=" + std::to_string(tokens) +
                             ", rows=" + std::to_string(rows) + ", groups=" + std::to_string(group_num) +
                             ", n=" + std::to_string(n));
  }
  const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(group_num));
  constexpr int kUnpackThreads = 128;
  LAUNCH_KERNEL_WITH_PDL(bmm_unpack_grouped_output_kernel<T>, grid, dim3(kUnpackThreads), 0, stream,
                         static_cast<const T*>(grouped), static_cast<T*>(output), group_num, n, rows);
#else
  throw std::runtime_error("FP8 is not supported in this build. Please enable FP8 support.");
#endif
}

#define INSTANTIATE_BMM_FP8_PREQUANT(T)                                                                           \
  template void InvokeBmmGroupedPrequantFp8E4m3<T>(const void* input, void* a_q, void* a_s, int tokens, int rows, \
                                                   int group_num, int group, int k, int block_size,               \
                                                   cudaStream_t stream);                                          \
  template void InvokeBmmAllGroupsPrequantFp8E4m3<T>(const void* input, void* a_q, void* a_s, int* masked_m,      \
                                                     int tokens, int rows, int group_num, int k, int block_size,  \
                                                     cudaStream_t stream);                                        \
  template void InvokeBmmUnpackGroupedOutput<T>(const void* grouped, void* output, int tokens, int rows,          \
                                                int group_num, int n, cudaStream_t stream);

INSTANTIATE_BMM_FP8_PREQUANT(__nv_bfloat16)
INSTANTIATE_BMM_FP8_PREQUANT(half)

#undef INSTANTIATE_BMM_FP8_PREQUANT

}  // namespace nvidia
}  // namespace llm_kernels
