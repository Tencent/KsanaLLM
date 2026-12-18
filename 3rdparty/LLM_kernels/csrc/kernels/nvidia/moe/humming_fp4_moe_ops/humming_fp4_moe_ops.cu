/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#include "csrc/kernels/nvidia/moe/humming_fp4_moe_ops/humming_fp4_moe_ops.h"

#include <cstdint>
#include <algorithm>
#include <stdexcept>

namespace llm_kernels::nvidia::moe {

namespace {

// ===========================================================================
// Expert-contiguous layout + permute kernels (GROUPED_CONTIGUOUS data plane).
//
// The humming MXMMA GEMM consumes activations in an expert-contiguous layout
// described by expert_layout [E+1] (cumulative row offsets, no block padding).
// Each expert's row count is rounded up to 4: the m_major scale-factor loader
// issues int4 (4 x uint32) vector loads whose base is (word_group *
// total_shape_m + row_offset), so expert start offsets must be 4-aligned
// (mirrors humming 0.1.13 runner's M_MAJOR_INPUT_SCALE_M_ALIGNMENT = 4).
// ===========================================================================

// Single-block kernel: count pairs per expert (smem atomics), then produce
// expert_layout [E+1] (exclusive scan of align4 counts) and initialize
// rank_ctr [E] to each expert's segment start (consumed by the atomic rank
// claiming in AssignSrcPairKernel). Sequential scan by thread 0 is fine:
// E <= a few thousand smem ints.
__global__ void CountScanContiguousLayoutKernel(const int32_t* __restrict__ topk_ids,
                                                int32_t* __restrict__ expert_layout,
                                                int32_t* __restrict__ rank_ctr, int32_t numel, int32_t num_experts,
                                                int32_t* src_pair, int max_rows, int tail_rows) {
  extern __shared__ int32_t smem[];
  int32_t* counts = smem;
  int32_t* aligned = smem + num_experts;
  for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
    counts[e] = 0;
  }
  __syncthreads();
  for (int32_t p = threadIdx.x; p < numel; p += blockDim.x) {
    int32_t e = topk_ids[p];
    if (e >= 0 && e < num_experts) {
      atomicAdd(&counts[e], 1);
    }
  }
  __syncthreads();
  for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
    aligned[e] = (counts[e] + 3) & ~3;  // align4
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t acc = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      expert_layout[e] = acc;
      rank_ctr[e] = acc;
      acc += aligned[e];
    }
    expert_layout[num_experts] = acc;  // total_m (always a multiple of 4)
  }
  if (src_pair) {
    __syncthreads();
    // AssignPairs writes every valid row; initialize only expert padding and
    // the final GEMM tile's inactive rows instead of clearing the pair bound.
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
      for (int r = counts[e]; r < aligned[e]; ++r) src_pair[expert_layout[e] + r] = -1;
    }
    int total = expert_layout[num_experts];
    for (int r = threadIdx.x; r < tail_rows && total + r < max_rows; r += blockDim.x) src_pair[total + r] = -1;
  }
}

// Claim a contiguous row for each valid (non-EP-dropped) pair. rank_ctr[e]
// starts at the expert's segment start (written by the count/scan kernel)
// and is atomically bumped per claim; the returned old value is the row.
// Pad rows keep the -1 initialized by BuildLayout (or the legacy memset).
__global__ void AssignSrcPairKernel(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ rank_ctr,
                                    int32_t* __restrict__ src_pair, int32_t* __restrict__ pair_to_row,
                                    int32_t numel, int32_t num_experts) {
  int32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= numel) return;
  int32_t e = topk_ids[p];
  int32_t row = -1;
  if (e >= 0 && e < num_experts) {
    row = atomicAdd(&rank_ctr[e], 1);
    src_pair[row] = p;
  }
  pair_to_row[p] = row;
}

// Copy packed values and the four scale bytes for each 128-element chunk
// together. This avoids a separate, byte-wise scale transpose launch.
__global__ void GatherPackedFp4RowsKernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                         const uint32_t* __restrict__ src_sf, uint32_t* __restrict__ dst_sf,
                                         const int32_t* __restrict__ src_pair, const int32_t* __restrict__ total_m_ptr,
                                         int topk, int row_vecs, int src_stride, int dst_stride, int tail_rows) {
  const int row_limit = min(dst_stride, *total_m_ptr + tail_rows);
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < static_cast<int64_t>(row_limit) * row_vecs; v += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int row = v / row_vecs;
    int off = v % row_vecs;
    int pair = src_pair[row];
    int src_row = pair >= 0 ? pair / topk : 0;
    dst[v] = pair >= 0 ? src[static_cast<int64_t>(src_row) * row_vecs + off] : make_uint4(0, 0, 0, 0);
    if ((off & 3) == 0) {
      dst_sf[static_cast<int64_t>(off / 4) * dst_stride + row] =
          pair >= 0 ? src_sf[static_cast<int64_t>(off / 4) * src_stride + src_row] : 0x7f7f7f7fU;
    }
  }
}

// Sixteen independent 32-element MX groups per CTA. A half warp processes
// one group, instead of launching a CTA per group (or serially unrolling 32
// groups in a single warp). Both paths use the original E8M0 round-up recipe.
template <bool Silu, bool Gather = false, bool KMajor = false, bool Scatter = false>
__global__ void MoeFp4QuantKernel(const __nv_bfloat16* __restrict__ input, uint8_t* __restrict__ packed,
                                  uint8_t* __restrict__ scales, int width, int rows, float limit,
                                  const int32_t* valid_rows, const int32_t* src_pair, int topk = 1, int tail_rows = -1,
                                  int work_rows = 0) {
  int groups_per_row = width / 32;
  int active_rows = rows;
  if constexpr (Scatter)
    active_rows = min(work_rows, *valid_rows);
  else if (valid_rows && tail_rows >= 0)
    active_rows = min(rows, *valid_rows + tail_rows);
  // Bound CTA count and iterate over device-side active rows. Keep the
  // allocation's scale stride, including the final tile's zero/identity pad.
  for (int group = blockIdx.x * 16 + threadIdx.x / 16; group < active_rows * groups_per_row;
       group += gridDim.x * 16) {
    int row = group / groups_per_row;
    int g = group % groups_per_row;
    int lane = threadIdx.x & 15;
    bool valid = (!valid_rows || row < *valid_rows);
    if (valid && src_pair) valid = src_pair[row] >= 0;
    int source_row = row;
    if constexpr (Scatter) {
      source_row = src_pair[row];
      if (source_row < 0 || source_row >= rows) continue;
    }
    if constexpr (Gather) source_row = valid ? src_pair[row] / topk : 0;
    int64_t off = static_cast<int64_t>(source_row) * width * (Silu ? 2 : 1) + g * 32 + lane * 2;
    float x = 0.f, y = 0.f;
    if (valid) {
      __nv_bfloat162 values = *reinterpret_cast<const __nv_bfloat162*>(input + off);
      float2 v = __bfloat1622float2(values);
      x = v.x;
      y = v.y;
      if constexpr (Silu) {
        float2 up = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(input + off + width));
        if (limit > 0.f) {
          x = fminf(x, limit);
          y = fminf(y, limit);
          up.x = fminf(fmaxf(up.x, -limit), limit);
          up.y = fminf(fmaxf(up.y, -limit), limit);
        }
        x = (x / (1.f + __expf(-x))) * up.x;
        y = (y / (1.f + __expf(-y))) * up.y;
      }
    }
    float amax = fmaxf(fabsf(x), fabsf(y));
    unsigned mask = __activemask();
  #pragma unroll
    for (int d = 8; d > 0; d /= 2) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, d, 16));
    float scale = fmaxf(amax, 1e-30f) / 6.f;
    uint32_t bits = (__float_as_uint(scale) + 0x007fffffU) & 0x7f800000U;
    float inv_scale = 1.f / __uint_as_float(bits);
    uint16_t q;
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, %2, %1; cvt.u16.u8 %0, v; }"
                 : "=h"(q) : "f"(x * inv_scale), "f"(y * inv_scale));
  #else
    // This layer requires SM120 MXMMA; keep fatbin compilation for other SMs valid.
    q = 0;
  #endif
    int out_group = Scatter ? source_row * groups_per_row + g : group;
    packed[static_cast<int64_t>(out_group) * 16 + lane] = static_cast<uint8_t>(q);
    if (lane == 0) {
      int stride = (rows + 3) / 4 * 4;
      int output_row = Scatter ? source_row : row;
      int64_t sf_offset = KMajor ? static_cast<int64_t>(output_row) * groups_per_row + g
                                 : static_cast<int64_t>(g / 4) * stride * 4 + output_row * 4 + (g & 3);
      scales[sf_offset] = valid ? static_cast<uint8_t>(bits >> 23) : 127;
    }
  }
}

struct alignas(16) Bf16Vector { __nv_bfloat16 v[8]; };

// Read each selected expert row only once, accumulating in pair order in
// FP32. In particular there is no [tokens*topk, hidden] intermediate write.
template <bool Indexed = false>
__global__ void ContiguousMoeMulSumKernel(const Bf16Vector* __restrict__ input, const float* __restrict__ weights,
                                          const int32_t* __restrict__ pair_to_row, Bf16Vector* __restrict__ output,
                                          int topk, int row_vecs) {
  int token = blockIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= row_vecs) return;
  float acc[8] = {};
  for (int k = 0; k < topk; ++k) {
    int pair = token * topk + k;
    int row = Indexed ? (pair_to_row[pair] >= 0 ? pair : -1) : pair_to_row[pair];
    if (row < 0) continue;
    Bf16Vector v = input[static_cast<int64_t>(row) * row_vecs + col];
    float weight = weights[pair];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(__bfloat162float(v.v[i]), weight, acc[i]);
  }
  Bf16Vector result;
#pragma unroll
  for (int i = 0; i < 8; ++i) result.v[i] = __float2bfloat16_rn(acc[i]);
  output[static_cast<int64_t>(token) * row_vecs + col] = result;
}

}  // namespace

void InvokeHummingMoeFp4Quant(const __nv_bfloat16* input, void* packed, void* scales, int width, int rows,
                            bool silu, float swiglu_limit, const int32_t* valid_rows,
                            const int32_t* src_pair, cudaStream_t stream) {
  if (rows <= 0) return;
  if (width % 128 != 0) throw std::invalid_argument("MXFP4 width must be a multiple of 128");
  int blocks = std::min((rows * (width / 32) + 15) / 16, 2048);
  if (silu) {
    MoeFp4QuantKernel<true><<<blocks, 256, 0, stream>>>(input, static_cast<uint8_t*>(packed),
        static_cast<uint8_t*>(scales), width, rows, swiglu_limit, valid_rows, src_pair);
  } else {
    MoeFp4QuantKernel<false><<<blocks, 256, 0, stream>>>(input, static_cast<uint8_t*>(packed),
        static_cast<uint8_t*>(scales), width, rows, swiglu_limit, valid_rows, src_pair);
  }
}

void InvokeHummingMoeFp4QuantContiguous(const __nv_bfloat16* input, void* packed, void* scales,
                                       int width, int rows, bool silu, float limit,
                                       const int32_t* total_m, const int32_t* src_pair,
                                       int topk, int tail_rows, cudaStream_t stream) {
  if (rows <= 0) return;
  if (width % 128 || topk <= 0 || tail_rows < 0) throw std::invalid_argument("Invalid contiguous MXFP4 shape");
  int blocks = std::min((rows * (width / 32) + 15) / 16, 2048);
  if (silu) {
    MoeFp4QuantKernel<true><<<blocks, 256, 0, stream>>>(input, static_cast<uint8_t*>(packed),
        static_cast<uint8_t*>(scales), width, rows, limit, total_m, src_pair, 1, tail_rows);
  } else {
    MoeFp4QuantKernel<false, true><<<blocks, 256, 0, stream>>>(input, static_cast<uint8_t*>(packed),
        static_cast<uint8_t*>(scales), width, rows, 0.f, total_m, src_pair, topk, tail_rows);
  }
}

void InvokeHummingFp4MoeMulSum(const __nv_bfloat16* input, const float* weights,
                             const int32_t* pair_to_row, __nv_bfloat16* output,
                             int tokens, int topk, int hidden, cudaStream_t stream) {
  if (tokens <= 0) return;
  if (hidden % 8 != 0) throw std::invalid_argument("FP4 MoE reduction requires hidden size divisible by 8");
  dim3 grid((hidden / 8 + 127) / 128, tokens);
  ContiguousMoeMulSumKernel<false><<<grid, 128, 0, stream>>>(reinterpret_cast<const Bf16Vector*>(input), weights,
                                                             pair_to_row, reinterpret_cast<Bf16Vector*>(output), topk,
                                                             hidden / 8);
}

void InvokeHummingMoeFp4QuantKMajor(const __nv_bfloat16* input, void* packed, void* scales, int width, int rows,
                                    bool silu, float limit, const int32_t* topk_ids, cudaStream_t stream,
                                    int max_ctas) {
  if (rows <= 0) return;
  if (width % 128) throw std::invalid_argument("Invalid MXFP4 width");
  int blocks = std::min((rows * (width / 32) + 15) / 16, std::max(1, max_ctas));
  if (silu) {
    MoeFp4QuantKernel<true, false, true><<<blocks, 256, 0, stream>>>(
        input, static_cast<uint8_t*>(packed), static_cast<uint8_t*>(scales), width, rows, limit, nullptr, topk_ids);
  } else {
    MoeFp4QuantKernel<false, false, true><<<blocks, 256, 0, stream>>>(
        input, static_cast<uint8_t*>(packed), static_cast<uint8_t*>(scales), width, rows, 0.f, nullptr, nullptr);
  }
}

void InvokeHummingMoeFp4SiluQuantIndexed(const __nv_bfloat16* input, void* packed, void* scales, int width, int rows,
                                         float limit, const int32_t* sorted_ids, const int32_t* padded_rows,
                                         int sorted_capacity, cudaStream_t stream, int max_ctas) {
  if (rows <= 0) return;
  if (width % 128) throw std::invalid_argument("Invalid MXFP4 width");
  // The grid-stride loop still visits every padded entry. Bound the launch
  // by real pair rows rather than the worst-case expert padding allocation.
  int blocks = std::min((std::min(rows, sorted_capacity) * (width / 32) + 15) / 16, std::max(1, max_ctas));
  MoeFp4QuantKernel<true, false, true, true>
      <<<blocks, 256, 0, stream>>>(input, static_cast<uint8_t*>(packed), static_cast<uint8_t*>(scales), width, rows,
                                   limit, padded_rows, sorted_ids, 1, -1, sorted_capacity);
}

void InvokeHummingFp4IndexedMulSum(const __nv_bfloat16* input, const float* weights, const int32_t* topk_ids,
                                   __nv_bfloat16* output, int tokens, int topk, int hidden, cudaStream_t stream) {
  if (tokens <= 0) return;
  dim3 grid((hidden / 8 + 127) / 128, tokens);
  ContiguousMoeMulSumKernel<true><<<grid, 128, 0, stream>>>(reinterpret_cast<const Bf16Vector*>(input), weights,
                                                            topk_ids, reinterpret_cast<Bf16Vector*>(output), topk,
                                                            hidden / 8);
}

void InvokeHummingMoeCountScan(const int32_t* topk_ids, int32_t* expert_layout, int32_t* rank_ctr,
                               int numel, int experts, cudaStream_t stream) {
  dim3 block(1024);
  size_t smem = 2 * static_cast<size_t>(experts) * sizeof(int32_t);
  CountScanContiguousLayoutKernel<<<1, block, smem, stream>>>(topk_ids, expert_layout, rank_ctr, numel, experts,
                                                            nullptr, 0, 0);
}

void InvokeHummingMoeBuildLayout(const int32_t* topk_ids, int32_t* expert_layout, int32_t* rank_ctr,
                                int32_t* src_pair, int numel, int experts, int max_rows, int tail_rows,
                                cudaStream_t stream) {
  const int threads = numel <= 512 ? 512 : 1024;
  CountScanContiguousLayoutKernel<<<1, threads, 2 * experts * sizeof(int32_t), stream>>>(
      topk_ids, expert_layout, rank_ctr, numel, experts, src_pair, max_rows, tail_rows);
}

void InvokeHummingMoeAssignPairs(const int32_t* topk_ids, int32_t* rank_ctr, int32_t* src_pair,
                                 int32_t* pair_to_row, int numel, int experts, cudaStream_t stream) {
  constexpr int threads = 256;
  int blocks = (numel + threads - 1) / threads;
  AssignSrcPairKernel<<<blocks, threads, 0, stream>>>(topk_ids, rank_ctr, src_pair, pair_to_row, numel, experts);
}

void InvokeHummingMoeGatherFp4(const void* src, void* dst, const void* src_sf, void* dst_sf,
                               const int32_t* src_pair, const int32_t* total_m_ptr, int topk,
                               int width, int src_rows, int dst_rows, cudaStream_t stream) {
  InvokeHummingMoeGatherFp4Padded(src, dst, src_sf, dst_sf, src_pair, total_m_ptr, topk,
                                width, src_rows, dst_rows, 0, stream);
}

void InvokeHummingMoeGatherFp4Padded(const void* src, void* dst, const void* src_sf, void* dst_sf,
                                    const int32_t* src_pair, const int32_t* total_m_ptr, int topk,
                                    int width, int src_rows, int dst_rows, int tail_rows, cudaStream_t stream) {
  constexpr int threads = 256;
  const int row_vecs = width / 32;
  int blocks = std::min<int64_t>(2048, (static_cast<int64_t>(dst_rows) * row_vecs + threads - 1) / threads);
  GatherPackedFp4RowsKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint4*>(src), static_cast<uint4*>(dst),
      static_cast<const uint32_t*>(src_sf), static_cast<uint32_t*>(dst_sf),
      src_pair, total_m_ptr, topk, row_vecs, src_rows, dst_rows, tail_rows);
}

}  // namespace llm_kernels::nvidia::moe
