/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "csrc/kernels/nvidia/mhc/mhc_kernel.h"

#include <limits>

#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {
namespace {

__device__ __forceinline__ float reciprocal(float x) {
  // One hardware reciprocal avoids the correction sequence for rounded division.
  // Coefficient error is checked against the existing FP32 tolerance (1e-5).
  float result;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}

template <int Group, int Delta>
__device__ __forceinline__ float shuffle(float x) {
  return __shfl_xor_sync(0xffffffffu, x, Delta, Group);
}

template <int Group, int Splits, int Repeat, int Threads>
__global__ void __launch_bounds__(Threads)
    reduce_sinkhorn_kernel(const float* __restrict__ mul, const float* __restrict__ sqrsum,
                           const float* __restrict__ scale, const float* __restrict__ base, float* __restrict__ pre,
                           float* __restrict__ post, float* __restrict__ comb, size_t tokens, float inv_hidden,
                           float rms_eps, float pre_eps, float sinkhorn_eps, float post_mult, int runtime_splits,
                           int runtime_repeat) {
  static_assert(Group == 4 || Group == 32);
  static_assert(Threads % 32 == 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  constexpr int kTokensPerBlock = Threads / Group;
  const size_t token = static_cast<size_t>(blockIdx.x) * kTokensPerBlock + threadIdx.x / Group;
  const int lane = threadIdx.x % Group;
  // Keep every lane alive for full-warp shuffle masks, including tail groups.
  const bool valid = token < tokens;
  const int splits = Splits ? Splits : runtime_splits;
  const int repeat = Repeat ? Repeat : runtime_repeat;
  float sumsq = 0.0f;
  float gate0 = 0.0f, gate1 = 0.0f;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  if (valid) {
#pragma unroll
    for (int s = 0; s < splits; ++s) {
      const size_t row = static_cast<size_t>(s) * tokens + token;
      if constexpr (Group == 32) {
        // One warp per token: coalesced projection loads, then a shuffle gathers
        // the matrix. Shared memory and block barriers are unnecessary.
        sumsq += sqrsum[row];
        c0 += mul[row * 24 + (lane < 24 ? lane : 0)];
      } else {
        // Four lanes per token: each lane keeps one complete matrix row in
        // registers, using float4 loads and stores for higher throughput.
        sumsq += sqrsum[row];
        const float4 v = reinterpret_cast<const float4*>(mul + row * 24 + 8)[lane];
        c0 += v.x;
        c1 += v.y;
        c2 += v.z;
        c3 += v.w;
        gate0 += mul[row * 24 + lane];
        gate1 += mul[row * 24 + 4 + lane];
      }
    }
  }
  const float rms = rsqrtf(__fadd_rn(__fmul_rn(sumsq, inv_hidden), rms_eps));
  const float scale0 = scale[0], scale1 = scale[1], scale2 = scale[2];
  if constexpr (Group == 32) {
    gate0 = c0;
    c0 = __shfl_sync(0xffffffffu, c0, 8 + (lane & 15));
    if (valid && lane < 8) {
      const float a = lane < 4 ? scale0 : scale1;
      const float z = __fadd_rn(__fmul_rn(gate0 * rms, a), base[lane]);
      const float gate = reciprocal(1.0f + __expf(-z));
      if (lane < 4)
        pre[token * 4 + lane] = gate + pre_eps;
      else
        post[token * 4 + lane - 4] = gate * post_mult;
    }
    c0 = __fadd_rn(__fmul_rn(c0 * rms, scale2), base[8 + (lane & 15)]);
    float row_max = fmaxf(c0, shuffle<16, 1>(c0));
    row_max = fmaxf(row_max, shuffle<16, 2>(row_max));
    c0 = __expf(c0 - row_max);
    float row_sum = c0 + shuffle<16, 1>(c0);
    row_sum += shuffle<16, 2>(row_sum);
    c0 = __fadd_rn(c0 * reciprocal(row_sum), sinkhorn_eps);
    float col_sum = c0 + shuffle<16, 4>(c0);
    col_sum += shuffle<16, 8>(col_sum);
    c0 *= reciprocal(col_sum + sinkhorn_eps);
#pragma unroll
    for (int i = 1; i < repeat; ++i) {
      row_sum = c0 + shuffle<16, 1>(c0);
      row_sum += shuffle<16, 2>(row_sum);
      c0 *= reciprocal(row_sum + sinkhorn_eps);
      col_sum = c0 + shuffle<16, 4>(c0);
      col_sum += shuffle<16, 8>(col_sum);
      c0 *= reciprocal(col_sum + sinkhorn_eps);
    }
    if (valid && lane < 16) comb[token * 16 + lane] = c0;
  } else {
    if (valid) {
      const float p = __fadd_rn(__fmul_rn(gate0 * rms, scale0), base[lane]);
      const float q = __fadd_rn(__fmul_rn(gate1 * rms, scale1), base[4 + lane]);
      pre[token * 4 + lane] = reciprocal(1.0f + __expf(-p)) + pre_eps;
      post[token * 4 + lane] = reciprocal(1.0f + __expf(-q)) * post_mult;
    }
    const float4 b = reinterpret_cast<const float4*>(base + 8)[lane];
    c0 = __fadd_rn(__fmul_rn(c0 * rms, scale2), b.x);
    c1 = __fadd_rn(__fmul_rn(c1 * rms, scale2), b.y);
    c2 = __fadd_rn(__fmul_rn(c2 * rms, scale2), b.z);
    c3 = __fadd_rn(__fmul_rn(c3 * rms, scale2), b.w);
    const float row_max = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
    c0 = __expf(c0 - row_max);
    c1 = __expf(c1 - row_max);
    c2 = __expf(c2 - row_max);
    c3 = __expf(c3 - row_max);
    float inv_row = reciprocal((c0 + c1) + (c2 + c3));
    c0 = __fadd_rn(c0 * inv_row, sinkhorn_eps);
    c1 = __fadd_rn(c1 * inv_row, sinkhorn_eps);
    c2 = __fadd_rn(c2 * inv_row, sinkhorn_eps);
    c3 = __fadd_rn(c3 * inv_row, sinkhorn_eps);
#pragma unroll
    for (int i = 0; i < repeat; ++i) {
      if (i > 0) {
        inv_row = reciprocal((c0 + c1) + (c2 + c3) + sinkhorn_eps);
        c0 *= inv_row;
        c1 *= inv_row;
        c2 *= inv_row;
        c3 *= inv_row;
      }
      float s0 = c0 + shuffle<4, 1>(c0);
      float s1 = c1 + shuffle<4, 1>(c1);
      float s2 = c2 + shuffle<4, 1>(c2);
      float s3 = c3 + shuffle<4, 1>(c3);
      s0 += shuffle<4, 2>(s0);
      s1 += shuffle<4, 2>(s1);
      s2 += shuffle<4, 2>(s2);
      s3 += shuffle<4, 2>(s3);
      c0 *= reciprocal(s0 + sinkhorn_eps);
      c1 *= reciprocal(s1 + sinkhorn_eps);
      c2 *= reciprocal(s2 + sinkhorn_eps);
      c3 *= reciprocal(s3 + sinkhorn_eps);
    }
    if (valid) reinterpret_cast<float4*>(comb + token * 16)[lane] = make_float4(c0, c1, c2, c3);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int Group, int Splits, int Repeat, int Threads>
void launch_reduce(const float* mul, const float* sqrsum, const float* scale, const float* base, float* pre,
                   float* post, float* comb, size_t tokens, int hidden_size, float rms_eps, float pre_eps,
                   float sinkhorn_eps, float post_mult, int repeat, int splits, cudaStream_t stream) {
  constexpr int kTokensPerBlock = Threads / Group;
  const size_t blocks = (tokens + kTokensPerBlock - 1) / kTokensPerBlock;
  KLLM_KERNEL_CHECK(blocks <= std::numeric_limits<int>::max());
  constexpr auto kernel = reduce_sinkhorn_kernel<Group, Splits, Repeat, Threads>;
  LAUNCH_KERNEL_WITH_PDL(kernel, static_cast<unsigned int>(blocks), Threads, 0, stream, mul, sqrsum, scale, base, pre,
                         post, comb, tokens, 1.0f / (4.0f * hidden_size), rms_eps, pre_eps, sinkhorn_eps, post_mult,
                         splits, repeat);
}

template <int Group, int Threads>
void dispatch_reduce(const float* mul, const float* sqrsum, const float* scale, const float* base, float* pre,
                     float* post, float* comb, size_t tokens, int hidden_size, float rms_eps, float pre_eps,
                     float sinkhorn_eps, float post_mult, int repeat, int splits, cudaStream_t stream) {
  if (repeat != 20) {
    launch_reduce<Group, 0, 0, Threads>(mul, sqrsum, scale, base, pre, post, comb, tokens, hidden_size, rms_eps,
                                        pre_eps, sinkhorn_eps, post_mult, repeat, splits, stream);
    return;
  }
  // Specialize the model's five split counts while preserving serial summation.
#define LAUNCH_SPLITS(S)                                                                                        \
  launch_reduce<Group, S, 20, Threads>(mul, sqrsum, scale, base, pre, post, comb, tokens, hidden_size, rms_eps, \
                                       pre_eps, sinkhorn_eps, post_mult, repeat, splits, stream)
  switch (splits) {
    case 1:
      LAUNCH_SPLITS(1);
      break;
    case 2:
      LAUNCH_SPLITS(2);
      break;
    case 16:
      LAUNCH_SPLITS(16);
      break;
    case 32:
      LAUNCH_SPLITS(32);
      break;
    case 64:
      LAUNCH_SPLITS(64);
      break;
    default:
      LAUNCH_SPLITS(0);
      break;
  }
#undef LAUNCH_SPLITS
}

}  // namespace

void mhc_reduce_sinkhorn(const float* mul, const float* sqrsum, const float* scale, const float* base, float* pre,
                         float* post, float* comb, size_t tokens, int hidden_size, float rms_eps, float pre_eps,
                         float sinkhorn_eps, float post_mult, int repeat, int splits, cudaStream_t stream) {
  if (tokens == 0) return;
  KLLM_KERNEL_CHECK(hidden_size > 0 && splits > 0 && repeat > 0);
  KLLM_KERNEL_CHECK(tokens <= std::numeric_limits<int>::max());
  const bool vector_aligned =
      ((reinterpret_cast<uintptr_t>(mul) | reinterpret_cast<uintptr_t>(base) | reinterpret_cast<uintptr_t>(comb)) &
       15) == 0;
  // Small split counts favor float4 throughput even for short batches. With
  // more splits, a full warp minimizes latency; use more warps per CTA once
  // there are enough tokens, and switch to four lanes for large batches.
  if (vector_aligned && (splits <= 2 || (tokens >= 4096 && splits <= 32))) {
    dispatch_reduce<4, 128>(mul, sqrsum, scale, base, pre, post, comb, tokens, hidden_size, rms_eps, pre_eps,
                            sinkhorn_eps, post_mult, repeat, splits, stream);
  } else if (tokens <= 512 || (splits >= 64 && tokens <= 1024)) {
    dispatch_reduce<32, 32>(mul, sqrsum, scale, base, pre, post, comb, tokens, hidden_size, rms_eps, pre_eps,
                            sinkhorn_eps, post_mult, repeat, splits, stream);
  } else {
    dispatch_reduce<32, 128>(mul, sqrsum, scale, base, pre, post, comb, tokens, hidden_size, rms_eps, pre_eps,
                             sinkhorn_eps, post_mult, repeat, splits, stream);
  }
}

}  // namespace nvidia
}  // namespace llm_kernels
