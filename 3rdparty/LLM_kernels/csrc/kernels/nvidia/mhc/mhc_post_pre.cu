/* Copyright 2026 Tencent Inc. All rights reserved. */

#include "csrc/kernels/nvidia/mhc/mhc_kernel.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cub/block/block_reduce.cuh>

#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels::nvidia {
namespace {

template <int Threads, int Slices, int Width, bool Packed, bool EarlyClusterSync, int Hidden = 5120>
__device__ __forceinline__ void TiledPostPreNormImpl(const __nv_bfloat16* x, __nv_bfloat16* residual, const float* pre,
                                                     const float* post, const float* comb, const __nv_bfloat16* weight,
                                                     __nv_bfloat16* out, float eps) {
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage reduce;
  __shared__ float inv_rms;
  static_assert(Hidden % (Slices * Width) == 0);
  const int t = blockIdx.x / Slices;
  unsigned slice = 0;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
  if constexpr (Slices > 1) slice = cooperative_groups::this_cluster().block_rank();
#else
  if constexpr (Slices > 1) {
    asm("trap;");
    return;
  }
#endif
  struct alignas(Width * 2) Vec {
    __nv_bfloat16 v[Width];
  };
  const int tid = threadIdx.x;
  constexpr int VectorsPerSlice = Hidden / (Slices * Width);
  constexpr int Passes = (VectorsPerSlice + Threads - 1) / Threads;
  Vec collapsed[Passes];
  float sumsq = 0.0f;
  float p[4], q[4], c[4][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
#endif
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    p[j] = pre[t * 4 + j];
    q[j] = post[t * 4 + j];
#pragma unroll
    for (int k = 0; k < 4; ++k) c[j][k] = comb[t * 16 + j * 4 + k];
  }
#pragma unroll
  for (int pass = 0; pass < Passes; ++pass) {
    const int local = pass * Threads + tid;
    const int h = (slice * VectorsPerSlice + local) * Width;
    if (local < VectorsPerSlice) {
      const Vec xv = *reinterpret_cast<const Vec*>(x + size_t(t) * Hidden + h);
      Vec r[4], y[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) r[j] = *reinterpret_cast<const Vec*>(residual + (size_t(t) * 4 + j) * Hidden + h);
      if constexpr (Packed) {
#pragma unroll
        for (int i = 0; i < Width; i += 2) {
          float2 z = {0.0f, 0.0f};
          const float x0 = __bfloat162float(xv.v[i]);
          const float x1 = __bfloat162float(xv.v[i + 1]);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float low = x0 * q[k];
            float high = x1 * q[k];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              low = fmaf(__bfloat162float(r[j].v[i]), c[j][k], low);
              high = fmaf(__bfloat162float(r[j].v[i + 1]), c[j][k], high);
            }
            const __nv_bfloat162 pair = __floats2bfloat162_rn(low, high);
            y[k].v[i] = pair.x;
            y[k].v[i + 1] = pair.y;
            z.x = fmaf(p[k], __bfloat162float(pair.x), z.x);
            z.y = fmaf(p[k], __bfloat162float(pair.y), z.y);
          }
          sumsq += z.x * z.x;
          sumsq += z.y * z.y;
          const __nv_bfloat162 pair = __floats2bfloat162_rn(z.x, z.y);
          collapsed[pass].v[i] = pair.x;
          collapsed[pass].v[i + 1] = pair.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < Width; ++i) {
          float z = 0.0f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float v = __bfloat162float(xv.v[i]) * q[k];
#pragma unroll
            for (int j = 0; j < 4; ++j) v = fmaf(__bfloat162float(r[j].v[i]), c[j][k], v);
            // Match mhc_post's BF16 store before applying pre.
            y[k].v[i] = __float2bfloat16_rn(v);
            z = fmaf(p[k], __bfloat162float(y[k].v[i]), z);
          }
          // Existing apply-pre uses FP32 z for variance, BF16 z for the numerator.
          sumsq += z * z;
          collapsed[pass].v[i] = __float2bfloat16_rn(z);
        }
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) *reinterpret_cast<Vec*>(residual + (size_t(t) * 4 + k) * Hidden + h) = y[k];
    }
  }
  const float total = Reduce(reduce).Sum(sumsq);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
  if constexpr (Slices > 1) {
    __shared__ float partial;
    const auto cluster = cooperative_groups::this_cluster();
    if (tid == 0) partial = total;
    cluster.sync();
    if (tid == 0) {
      float combined = 0.0f;
#  pragma unroll
      for (int rank = 0; rank < Slices; ++rank) combined += *cluster.map_shared_rank(&partial, rank);
      inv_rms = rsqrtf(combined / Hidden + eps);
    }
  } else
#endif
      if (tid == 0) {
    inv_rms = rsqrtf(total / Hidden + eps);
  }
  // Publish inv_rms. The early cluster barrier also waits for remote shared-memory reads.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
  if constexpr (Slices > 1 && EarlyClusterSync)
    cooperative_groups::this_cluster().sync();
  else
#endif
    __syncthreads();
#pragma unroll
  for (int pass = 0; pass < Passes; ++pass) {
    const int local = pass * Threads + tid;
    const int h = (slice * VectorsPerSlice + local) * Width;
    if (local < VectorsPerSlice) {
      const Vec w = *reinterpret_cast<const Vec*>(weight + h);
      Vec result;
      if constexpr (Packed) {
#pragma unroll
        for (int i = 0; i < Width; i += 2) {
          const float low = __bfloat162float(collapsed[pass].v[i]) * inv_rms * __bfloat162float(w.v[i]);
          const float high = __bfloat162float(collapsed[pass].v[i + 1]) * inv_rms * __bfloat162float(w.v[i + 1]);
          const __nv_bfloat162 pair = __floats2bfloat162_rn(low, high);
          result.v[i] = pair.x;
          result.v[i + 1] = pair.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < Width; ++i)
          result.v[i] =
              __float2bfloat16_rn(__bfloat162float(collapsed[pass].v[i]) * inv_rms * __bfloat162float(w.v[i]));
      }
      *reinterpret_cast<Vec*>(out + size_t(t) * Hidden + h) = result;
    }
  }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
  // Keep partial sums alive until all CTAs have read them.
  if constexpr (Slices > 1 && !EarlyClusterSync) cooperative_groups::this_cluster().sync();
#endif
}

template <int Threads, int Slices, int Width>
__global__ void TiledPostPreNorm(const __nv_bfloat16* x, __nv_bfloat16* residual, const float* pre, const float* post,
                                 const float* comb, const __nv_bfloat16* weight, __nv_bfloat16* out, float eps) {
  TiledPostPreNormImpl<Threads, Slices, Width, false, false>(x, residual, pre, post, comb, weight, out, eps);
}

// The packed and early-sync variants were tuned with explicit launch bounds.
template <int Threads, int Slices, int Width, bool Packed, bool EarlyClusterSync>
__global__ __launch_bounds__(Threads, 1) void TiledPostPreNormLaunchBound(const __nv_bfloat16* x,
                                                                          __nv_bfloat16* residual, const float* pre,
                                                                          const float* post, const float* comb,
                                                                          const __nv_bfloat16* weight,
                                                                          __nv_bfloat16* out, float eps) {
  TiledPostPreNormImpl<Threads, Slices, Width, Packed, EarlyClusterSync>(x, residual, pre, post, comb, weight, out,
                                                                         eps);
}

template <int Threads, int Width = 8, int Slices = 1, bool Packed = false, bool EarlyClusterSync = false>
cudaError_t LaunchPostPreNorm(const void* hidden, void* residual, const float* pre, const float* post,
                              const float* comb, const void* weight, void* out, unsigned tokens, float eps,
                              cudaStream_t stream) {
  const auto* x = static_cast<const __nv_bfloat16*>(hidden);
  auto* r = static_cast<__nv_bfloat16*>(residual);
  const auto* w = static_cast<const __nv_bfloat16*>(weight);
  auto* y = static_cast<__nv_bfloat16*>(out);
  constexpr auto kernel = [] {
    if constexpr (Packed || EarlyClusterSync) {
      return TiledPostPreNormLaunchBound<Threads, Slices, Width, Packed, EarlyClusterSync>;
    } else {
      return TiledPostPreNorm<Threads, Slices, Width>;
    }
  }();
  cudaLaunchAttribute attrs[2]{};
  unsigned int num_attrs = 0;
  if constexpr (Slices > 1) {
    auto& cluster = attrs[num_attrs++];
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim = {Slices, 1, 1};
  }
  if (utils::GetEnablePDL()) {
    auto& pdl = attrs[num_attrs++];
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
  }
  const cudaLaunchConfig_t config{dim3(tokens * Slices), dim3(Threads), 0, stream, attrs, num_attrs};
  return cudaLaunchKernelEx(&config, kernel, x, r, pre, post, comb, w, y, eps);
}

}  // namespace

cudaError_t mhc_post_pre_norm(const void* hidden, void* residual, const float* pre, const float* post,
                              const float* comb, const void* weight, void* out, unsigned tokens, float eps,
                              bool use_clusters, cudaStream_t stream) {
  if (tokens == 0) return cudaSuccess;
  // H20 token ranges selected by warm and cold L2 CUDA Graph measurements.
  if (use_clusters && tokens <= 15) {
    const auto launch = tokens <= 12 ? LaunchPostPreNorm<128, 8, 8> : LaunchPostPreNorm<128, 8, 8, false, true>;
    return launch(hidden, residual, pre, post, comb, weight, out, tokens, eps, stream);
  }
  constexpr auto launch_wide = LaunchPostPreNorm<640>;
  constexpr auto launch_small = LaunchPostPreNorm<512, 4>;
  constexpr auto launch_medium = LaunchPostPreNorm<256, 4>;
  constexpr auto launch_packed = LaunchPostPreNorm<128, 8, 1, true>;
  constexpr auto launch_legacy = LaunchPostPreNorm<128>;
  constexpr auto launch_legacy_small = LaunchPostPreNorm<256>;
  constexpr struct {
    unsigned max_tokens;
    decltype(launch_wide) launch;
  } plans[] = {{78, launch_wide},    {156, launch_small},   {192, launch_legacy_small}, {234, launch_medium},
               {312, launch_packed}, {390, launch_medium},  {468, launch_legacy},       {780, launch_medium},
               {943, launch_legacy}, {1170, launch_medium}, {1411, launch_legacy},      {1560, launch_medium}};
  auto launch = launch_legacy;
  for (const auto& plan : plans) {
    if (tokens <= plan.max_tokens) {
      launch = plan.launch;
      break;
    }
  }
  return launch(hidden, residual, pre, post, comb, weight, out, tokens, eps, stream);
}

}  // namespace llm_kernels::nvidia
