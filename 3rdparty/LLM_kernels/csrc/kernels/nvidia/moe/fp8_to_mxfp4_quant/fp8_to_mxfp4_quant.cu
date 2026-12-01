/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "fp8_to_mxfp4_quant.h"

#include <cuda_fp8.h>
#include <math.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace llm_kernels::nvidia::moe {
namespace {

// IEEE / OCP MXFP4 round-to-nearest-even (ties-to-even), matching hardware cvt.rn.satfinite.e2m1x2.f32:
// midpoints {0.25, 1.25, 2.5, 5.0} round to even codes {0, 2, 4, 6}; {0.75, 1.75, 3.5} round to {2, 4, 6}.
__device__ __forceinline__ int QuantizeAbsE2M1Code(float abs_norm) {
  if (abs_norm <= 0.25f) return 0;
  if (abs_norm < 0.75f) return 1;
  if (abs_norm <= 1.25f) return 2;
  if (abs_norm < 1.75f) return 3;
  if (abs_norm <= 2.5f) return 4;
  if (abs_norm < 3.5f) return 5;
  if (abs_norm <= 5.0f) return 6;
  return 7;
}

__device__ __forceinline__ float E2M1CodeToFloat(int code) {
  static constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return kGrid[code];
}

__global__ void QuantizeFp8BlockwiseToMxfp4Kernel(const __nv_fp8_e4m3* __restrict__ fp8_weight,
                                                  const float* __restrict__ fp32_block_scales,
                                                  uint8_t* __restrict__ out_fp4_packed,
                                                  uint8_t* __restrict__ out_e8m0_scales, int64_t rows, int64_t cols,
                                                  int64_t block_n, int64_t block_k, int64_t scale_cols,
                                                  int64_t dst_fp4_row_stride_bytes, int64_t dst_scale_row_stride) {
  // 1 warp (32 lanes) handles 1 MXFP4 group of 32 columns for one row.
  const int64_t group_linear = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int64_t groups_per_row = cols >> 5;
  const int64_t total_groups = rows * groups_per_row;
  if (group_linear >= total_groups) return;

  const int lane = threadIdx.x & 31;
  const int64_t r = group_linear / groups_per_row;
  const int64_t g = group_linear - r * groups_per_row;
  const int64_t c = (g << 5) + lane;

  const float block_scale = fp32_block_scales[(r / block_n) * scale_cols + (c / block_k)];
  const float val = static_cast<float>(fp8_weight[r * cols + c]) * block_scale;
  const float abs_val = fabsf(val);

  // Warp reduction for amax over the 32 elements of this group.
  float amax = abs_val;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
  }

  uint8_t chosen_exp = 120;
  uint8_t code = 0;
  if (amax > 0.0f) {
    const float target = amax / 6.0f;
    const uint32_t target_bits = __float_as_uint(fmaxf(target, 1e-37f));
    int exp_cov = static_cast<int>((target_bits + 0x7FFFFFu) >> 23);
    exp_cov = max(1, min(254, exp_cov));

    const int exp0 = exp_cov;
    const int exp1 = max(1, exp_cov - 1);
    const float scale0 = exp2f(static_cast<float>(exp0 - 127));
    const float scale1 = exp2f(static_cast<float>(exp1 - 127));

    const int code0 = QuantizeAbsE2M1Code(abs_val / scale0);
    const float diff0 = E2M1CodeToFloat(code0) * scale0 - abs_val;
    float mse0 = diff0 * diff0;

    const int code1 = QuantizeAbsE2M1Code(abs_val / scale1);
    const float diff1 = E2M1CodeToFloat(code1) * scale1 - abs_val;
    float mse1 = diff1 * diff1;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      mse0 += __shfl_xor_sync(0xFFFFFFFFu, mse0, offset);
      mse1 += __shfl_xor_sync(0xFFFFFFFFu, mse1, offset);
    }

    if (mse1 < mse0 && exp1 != exp0) {
      chosen_exp = static_cast<uint8_t>(exp1);
      code = static_cast<uint8_t>(code1);
    } else {
      chosen_exp = static_cast<uint8_t>(exp0);
      code = static_cast<uint8_t>(code0);
    }
  }

  const uint8_t nibble = (code == 0) ? 0u : static_cast<uint8_t>(((val < 0.0f) ? 8u : 0u) | code);
  const uint8_t odd_nibble = __shfl_down_sync(0xFFFFFFFFu, nibble, 1);
  if ((lane & 1) == 0) {
    const uint8_t packed = static_cast<uint8_t>(nibble | (odd_nibble << 4));
    out_fp4_packed[r * dst_fp4_row_stride_bytes + ((g << 4) + (lane >> 1))] = packed;
  }
  if (lane == 0) {
    out_e8m0_scales[r * dst_scale_row_stride + g] = chosen_exp;
  }
}

}  // namespace

cudaError_t LaunchQuantizeFp8BlockwiseToMxfp4(
    cudaStream_t stream, const void* fp8_weight, const float* fp32_block_scales, void* out_fp4_packed,
    uint8_t* out_e8m0_scales, int64_t rows, int64_t cols, int64_t block_n, int64_t block_k,
    int64_t dst_fp4_row_stride_bytes, int64_t dst_scale_row_stride, std::string* err_msg) {
  auto set_err = [&](const char* msg) {
    if (err_msg != nullptr) {
      *err_msg = msg;
    }
  };
  if (rows <= 0 || cols <= 0) return cudaSuccess;
  if (fp8_weight == nullptr || fp32_block_scales == nullptr || out_fp4_packed == nullptr ||
      out_e8m0_scales == nullptr || block_n <= 0 || block_k <= 0 || (cols % 32) != 0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "Invalid args (rows=%lld, cols=%lld, block_n=%lld, block_k=%lld, null_ptr=%d)",
                  static_cast<long long>(rows), static_cast<long long>(cols),
                  static_cast<long long>(block_n), static_cast<long long>(block_k),
                  (fp8_weight == nullptr || fp32_block_scales == nullptr || out_fp4_packed == nullptr ||
                   out_e8m0_scales == nullptr)
                      ? 1
                      : 0);
    set_err(buf);
    return cudaErrorInvalidValue;
  }
  const int64_t scale_cols = (cols + block_k - 1) / block_k;
  if (dst_fp4_row_stride_bytes <= 0) dst_fp4_row_stride_bytes = cols / 2;
  if (dst_scale_row_stride <= 0) dst_scale_row_stride = cols / 32;

  const int64_t total_groups = rows * (cols / 32);
  constexpr int kThreadsPerBlock = 256;  // 8 warps = 8 groups per CTA
  constexpr int kGroupsPerBlock = kThreadsPerBlock / 32;
  const int64_t blocks = (total_groups + kGroupsPerBlock - 1) / kGroupsPerBlock;
  // Grid dimension x must fit in 32-bit int (max ~2^31-1 blocks, i.e. 8 * INT_MAX * 32 elements).
  if (blocks <= 0 || blocks > std::numeric_limits<int>::max()) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "Grid blocks=%lld exceeds INT_MAX (rows=%lld, cols=%lld)",
                  static_cast<long long>(blocks), static_cast<long long>(rows), static_cast<long long>(cols));
    set_err(buf);
    return cudaErrorInvalidConfiguration;
  }
  QuantizeFp8BlockwiseToMxfp4Kernel<<<static_cast<int>(blocks), kThreadsPerBlock, 0, stream>>>(
      reinterpret_cast<const __nv_fp8_e4m3*>(fp8_weight), fp32_block_scales,
      reinterpret_cast<uint8_t*>(out_fp4_packed), out_e8m0_scales, rows, cols, block_n, block_k, scale_cols,
      dst_fp4_row_stride_bytes, dst_scale_row_stride);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    set_err(cudaGetErrorString(err));
  }
  return err;
}

}  // namespace llm_kernels::nvidia::moe
