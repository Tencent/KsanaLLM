// Copyright 2026 Tencent Inc. All rights reserved.
#include "llm_sm120_dense_mla.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <algorithm>
#include <climits>
#include "csrc/utils/nvidia/assert.h"
#if defined(LLM_KERNELS_HAS_SM120A)
#  include "flashinfer/attention/sparse_mla_sm120/arch/mma_sm120.cuh"
#  include "flashinfer/attention/sparse_mla_sm120/common/d2_load_b.cuh"
#endif

namespace llm_kernels::nvidia {
namespace {
constexpr int kDim = 512;
constexpr int kTile = 32;
constexpr int kSplit = 64;
constexpr float kC = 256.f;
constexpr float kLog2E = 1.4426950408889634f;
size_t Align256(size_t n) { return (n + 255) & ~size_t(255); }

#if defined(LLM_KERNELS_HAS_SM120A)
struct DenseShared {
  alignas(16) uint8_t q[16][528];
  // Padding is shared-only; all persistent cache reads remain 512 bytes.
  alignas(16) uint8_t kv[32][528];
  alignas(16) uint8_t p[16][32];
  // Consecutive heads must address different banks during the common-max
  // producer scan. A 32-float row aliases every head to the same bank.
  float scores[16][33];
  float m[16], l[16], alpha[16];
  bool valid[32];
  const uint8_t* candidates[32];
};

// All public pointers/strides are at least word-aligned. Keep that ABI while
// vectorizing the usual 16-byte-aligned model/cache path, including shared
// stores. Unusual four-byte pool padding still uses safe word loads.
__device__ __forceinline__ uint4 Load16(const uint8_t* src) {
  if (reinterpret_cast<uintptr_t>(src) % 16 == 0) return *reinterpret_cast<const uint4*>(src);
  const auto* words = reinterpret_cast<const uint32_t*>(src);
  return make_uint4(words[0], words[1], words[2], words[3]);
}

__device__ __forceinline__ const uint8_t* Candidate(DenseMlaCache c, int token, int slot, int page_shift) {
  if (!c.data || slot < 0 || slot >= c.width) return nullptr;
  const int len = c.lengths ? max(0, min(c.width, c.lengths[token])) : c.width;
  if (slot >= len) return nullptr;
  const int index = c.indices[static_cast<size_t>(token) * c.width + slot];
  // Check the physical pool bound before constructing any address. -1 holes
  // and upper-bound poison are masked even inside an otherwise valid prefix.
  if (index < 0 || static_cast<int64_t>(index) >= static_cast<int64_t>(c.num_blocks) * c.page_size) return nullptr;
  const int block = page_shift >= 0 ? index >> page_shift : index / c.page_size;
  const int offset = page_shift >= 0 ? index & (c.page_size - 1) : index % c.page_size;
  return c.data + static_cast<size_t>(block) * c.block_stride + static_cast<size_t>(offset) * kDim;
}

__device__ __forceinline__ void CopyKv16(uint8_t* dst, const uint8_t* src) {
  if (src && reinterpret_cast<uintptr_t>(src) % 16 == 0) {
    const uint32_t shared_address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(shared_address), "l"(src) : "memory");
  } else {
    // Preserve the public four-byte alignment ABI and masked-load behavior.
    *reinterpret_cast<uint4*>(dst) = src ? Load16(src) : make_uint4(0, 0, 0, 0);
  }
}

template <int Heads>
__global__ void DenseAttention(DenseMlaQ q, DenseMlaCache primary, DenseMlaCache extra, int splits, int split_span,
                               float scale, const float* sink, __nv_bfloat16* partial, float* split_lse,
                               __nv_bfloat16* out, float* out_lse) {
  __shared__ DenseShared s;
  const int token = blockIdx.x, split = blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = lane >> 2, col = (lane & 3) * 4;
  const int primary_shift = primary.page_size > 0 && (primary.page_size & (primary.page_size - 1)) == 0
                                ? __ffs(primary.page_size) - 1
                                : -1;
  const int extra_shift = extra.page_size > 0 && (extra.page_size & (extra.page_size - 1)) == 0
                              ? __ffs(extra.page_size) - 1
                              : -1;
  for (int i = threadIdx.x; i < 16 * 32; i += 128) {
    const int h = i / 32, d = (i % 32) * 16;
    *reinterpret_cast<uint4*>(&s.q[h][d]) =
        h < Heads ? Load16(q.data + static_cast<size_t>(token) * q.token_stride + h * q.head_stride + d)
                  : make_uint4(0, 0, 0, 0);
  }
  if (threadIdx.x < 16) {
    s.m[threadIdx.x] = -CUDART_INF_F;
    s.l[threadIdx.x] = 0;
  }
  __syncthreads();
  // Each warp owns 16 n8 output tiles, covering all 512 output dimensions.
  float acc[16][4] = {};
  const int width = primary.width + extra.width;
  const int end = min(width, (split + 1) * split_span);
  for (int begin = split * split_span; begin < end; begin += kTile) {
    // Resolve the 32 indices once in a coalesced warp. Repeating the same
    // length/index/address dependency for every 16B chunk serialized the
    // global-to-shared copy, even with the entire working set in L2.
    if (threadIdx.x < kTile) {
      const int slot = begin + threadIdx.x;
      const uint8_t* src = slot < end
                               ? (slot < primary.width ? Candidate(primary, token, slot, primary_shift)
                                                       : Candidate(extra, token, slot - primary.width, extra_shift))
                               : nullptr;
      s.candidates[threadIdx.x] = src;
      s.valid[threadIdx.x] = src != nullptr;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * 32; i += 128) {
      const int entry = i / 32, d = (i % 32) * 16;
      const uint8_t* src = s.candidates[entry];
      CopyKv16(&s.kv[entry][d], src ? src + d : nullptr);
    }
    asm volatile("cp.async.commit_group;\n" : : : "memory");
    asm volatile("cp.async.wait_group 0;\n" : : : "memory");
    __syncthreads();
    float dot[4] = {};
    // Each warp owns 8 candidates; MMA has 16 physical head rows. All dot
    // products include the 64 RoPE dimensions as well as the 448 NoPE dims.
    for (int k = 0; k < 512; k += 32) {
      auto r = mma_fp8_m16n8k32(
          *reinterpret_cast<uint32_t*>(&s.q[row][k + col]), *reinterpret_cast<uint32_t*>(&s.q[row + 8][k + col]),
          *reinterpret_cast<uint32_t*>(&s.q[row][k + col + 16]),
          *reinterpret_cast<uint32_t*>(&s.q[row + 8][k + col + 16]),
          *reinterpret_cast<uint32_t*>(&s.kv[warp * 8 + row][k + col]),
          *reinterpret_cast<uint32_t*>(&s.kv[warp * 8 + row][k + col + 16]), dot[0], dot[1], dot[2], dot[3]);
      dot[0] = r.d0;
      dot[1] = r.d1;
      dot[2] = r.d2;
      dot[3] = r.d3;
    }
    for (int j = 0; j < 4; ++j) {
      const int h = row + (j / 2) * 8;
      const int n = warp * 8 + (lane & 3) * 2 + j % 2;
      const float qs = q.mode == DenseMlaQMode::kPerTokenHead && h < Heads
                           ? q.scales[static_cast<size_t>(token) * q.scale_token_stride + h * q.scale_head_stride]
                           : 1.f;
      s.scores[h][n] = h < Heads && s.valid[n] ? dot[j] * qs * scale : -CUDART_INF_F;
    }
    __syncthreads();
    // Eight cooperating lanes per head read all four QK warps' scores.
    // Reduce the common running max before forming any P; this is not a
    // QK-warp-local softmax. All 16 physical head rows participate safely.
    const int ph = threadIdx.x >> 3, quad = threadIdx.x & 7;
    float scores[4], weights[4];
    const float old_m = s.m[ph];
    float m = old_m;
#  pragma unroll
    for (int j = 0; j < 4; ++j) {
      scores[j] = s.scores[ph][quad * 4 + j];
      m = fmaxf(m, scores[j]);
    }
#  pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset, 8));
    const float alpha = isfinite(old_m) && isfinite(m) ? exp2f((old_m - m) * kLog2E) : 0.f;
    float sum = 0.f;
#  pragma unroll
    for (int j = 0; j < 4; ++j) {
      weights[j] = isfinite(m) ? exp2f((scores[j] - m) * kLog2E) : 0.f;
      sum += weights[j];
    }
#  pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, offset, 8);
    const uint32_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(kC * weights[0], kC * weights[1]), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(kC * weights[2], kC * weights[3]), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(&s.p[ph][quad * 4]) = lo | (hi << 16);
    // Shuffles synchronize register exchange, not shared-memory accesses.
    // Every lane must finish reading the old running max before its head's
    // leader overwrites it for the next tile.
    __syncwarp();
    if (quad == 0) {
      s.m[ph] = m;
      s.l[ph] = alpha * s.l[ph] + sum;
      s.alpha[ph] = alpha;
    }
    __syncthreads();
    const uint32_t a0 = *reinterpret_cast<uint32_t*>(&s.p[row][col]);
    const uint32_t a1 = *reinterpret_cast<uint32_t*>(&s.p[row + 8][col]);
    const uint32_t a2 = *reinterpret_cast<uint32_t*>(&s.p[row][col + 16]);
    const uint32_t a3 = *reinterpret_cast<uint32_t*>(&s.p[row + 8][col + 16]);
#  pragma unroll
    for (int t = 0; t < 16; ++t) {
      uint32_t b0, b1;
      d2_load_b_fp8<528>(b0, b1, &s.kv[0][0], 0, (warp * 16 + t) * 8, lane);
      auto r = mma_fp8_m16n8k32(a0, a1, a2, a3, b0, b1, acc[t][0] * s.alpha[row], acc[t][1] * s.alpha[row],
                                acc[t][2] * s.alpha[row + 8], acc[t][3] * s.alpha[row + 8]);
      acc[t][0] = r.d0;
      acc[t][1] = r.d1;
      acc[t][2] = r.d2;
      acc[t][3] = r.d3;
    }
    __syncthreads();  // every PV consumer finished before the next tile copy
  }
#  pragma unroll
  for (int t = 0; t < 16; ++t) {
#  pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int h = row + (j / 2) * 8;
      if (h >= Heads) continue;
      const int d = (warp * 16 + t) * 8 + (lane & 3) * 2 + j % 2;
      const float lse = s.l[h] > 0 ? s.m[h] * kLog2E + log2f(s.l[h]) : -CUDART_INF_F;
      float value = s.l[h] > 0 ? acc[t][j] / (kC * s.l[h]) : 0.f;
      if (splits == 1) {
        // Direct path adds the zero-value sink once, with stable logaddexp.
        const float sk = sink ? sink[h] * kLog2E : -CUDART_INF_F;
        const float m = fmaxf(lse, sk);
        const float total = isfinite(m) ? m + log2f(exp2f(lse - m) + exp2f(sk - m)) : m;
        value *= isfinite(total) ? exp2f(lse - total) : 0.f;
        out[(static_cast<size_t>(token) * Heads + h) * 512 + d] = __float2bfloat16(value);
        if (d == 0 && out_lse) out_lse[token * Heads + h] = total;
      } else {
        const size_t offset = (static_cast<size_t>(token) * splits + split) * Heads + h;
        partial[offset * 512 + d] = __float2bfloat16(value);
        if (d == 0) split_lse[offset] = lse;
      }
    }
  }
}

template <bool VectorOutputs>
__global__ void DenseMerge(const __nv_bfloat16* partial, const float* lse, int splits, int heads, const float* sink,
                           __nv_bfloat16* out, float* out_lse) {
  const int token = blockIdx.x, head = blockIdx.y;
  const size_t base = static_cast<size_t>(token) * splits * heads + head;
  float m = sink ? sink[head] * kLog2E : -CUDART_INF_F;
  for (int s = 0; s < splits; ++s) m = fmaxf(m, lse[base + s * heads]);
  float den = sink && isfinite(m) ? exp2f(sink[head] * kLog2E - m) : 0.f;
  for (int s = 0; s < splits; ++s) den += isfinite(m) ? exp2f(lse[base + s * heads] - m) : 0.f;
  if constexpr (VectorOutputs) {
    const int d = threadIdx.x * 4;
    float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < splits; ++s) {
      const float w = den > 0 ? exp2f(lse[base + s * heads] - m) / den : 0.f;
      const auto* source = reinterpret_cast<const __nv_bfloat162*>(partial + (base + s * heads) * 512 + d);
      const float2 lo = __bfloat1622float2(source[0]), hi = __bfloat1622float2(source[1]);
      val.x += w * lo.x;
      val.y += w * lo.y;
      val.z += w * hi.x;
      val.w += w * hi.y;
    }
    auto* destination = reinterpret_cast<__nv_bfloat162*>(out + (static_cast<size_t>(token) * heads + head) * 512 + d);
    destination[0] = __floats2bfloat162_rn(val.x, val.y);
    destination[1] = __floats2bfloat162_rn(val.z, val.w);
  } else {
    for (int d = threadIdx.x; d < 512; d += blockDim.x) {
      float val = 0;
      for (int s = 0; s < splits; ++s) {
        const float w = den > 0 ? exp2f(lse[base + s * heads] - m) / den : 0.f;
        val += w * __bfloat162float(partial[(base + s * heads) * 512 + d]);
      }
      out[(static_cast<size_t>(token) * heads + head) * 512 + d] = __float2bfloat16(val);
    }
  }
  if (threadIdx.x == 0 && out_lse) out_lse[token * heads + head] = den > 0 ? m + log2f(den) : -CUDART_INF_F;
}
#endif
}  // namespace

int Sm120DenseMlaSplitSpan(int tokens, int width) {
  // Keep the established small-query schedule; moderate batches need fewer
  // partials as their CTA count grows. Narrow and wide candidate rows have
  // different measured break-even points on both 8- and 16-head workloads.
  const int cutoff = width <= 256 ? 128 : 192;
  if (tokens > cutoff) return ((width + kTile - 1) / kTile) * kTile;
  if (tokens <= 64) return kSplit;
  if (width <= 256) return tokens <= 96 ? 64 : 128;
  return tokens <= 96 ? 128 : 256;
}
int Sm120DenseMlaNumSplits(int tokens, int width) {
  const int span = Sm120DenseMlaSplitSpan(tokens, width);
  return span > 0 && width > 0 ? 1 + (width - 1) / span : 1;
}
size_t Sm120DenseMlaWorkspaceBytes(int tokens, int heads, int width) {
  const int splits = Sm120DenseMlaNumSplits(tokens, width);
  if (splits == 1) return 0;
  const size_t elems = static_cast<size_t>(tokens) * heads * splits;
  return Align256(elems * sizeof(float)) + elems * 512 * sizeof(__nv_bfloat16);
}
size_t Sm120DenseMlaMaxWorkspaceBytes(int max_tokens, int heads, int width) {
  // Workspace is NOT monotone across span/cutoff transitions. Reserve each
  // segment's final query count, including partially filled last segments.
  size_t bytes = 0;
  for (int end : {64, 96, 128, 192})
    bytes = std::max(bytes, Sm120DenseMlaWorkspaceBytes(std::min(max_tokens, end), heads, width));
  return bytes;
}
bool IsSm120DenseMlaSupported() {
#if defined(LLM_KERNELS_HAS_SM120A)
  int device = 0, major = 0, minor = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
    return false;
  return major == 12 && minor == 0;
#else
  return false;
#endif
}

void InvokeSm120DenseMla(DenseMlaQ q, DenseMlaCache primary, DenseMlaCache extra, int tokens, int heads,
                         float attention_scale, const float* sink, void* workspace, size_t workspace_bytes,
                         void* output, float* output_lse_log2, cudaStream_t stream) {
  KLLM_KERNEL_CHECK_WITH_INFO(IsSm120DenseMlaSupported(), "dense512 MLA requires an SM120a build and device");
  KLLM_KERNEL_CHECK(tokens > 0 && (heads == 8 || heads == 16) && q.data && output);
  KLLM_KERNEL_CHECK(q.head_stride >= 512 && q.head_stride % 4 == 0 && q.token_stride >= heads * q.head_stride);
  KLLM_KERNEL_CHECK(reinterpret_cast<uintptr_t>(q.data) % 4 == 0 && q.token_stride % 4 == 0);
  KLLM_KERNEL_CHECK(q.mode == DenseMlaQMode::kScaleOne ||
                    (q.mode == DenseMlaQMode::kPerTokenHead && q.scales && q.scale_head_stride > 0 &&
                     q.scale_token_stride >= heads * q.scale_head_stride));
  for (const auto c : {primary, extra}) {
    KLLM_KERNEL_CHECK(c.width >= 0 && c.width <= INT_MAX - kSplit);
    if (c.width > 0) {
      KLLM_KERNEL_CHECK(c.data && c.indices && c.num_blocks > 0 && c.page_size > 0 &&
                        c.block_stride >= static_cast<size_t>(c.page_size) * 512 && c.block_stride % 4 == 0 &&
                        reinterpret_cast<uintptr_t>(c.data) % 4 == 0);
    }
  }
  KLLM_KERNEL_CHECK(primary.width <= INT_MAX - kSplit - extra.width);
  const int width = primary.width + extra.width;
  const int splits = Sm120DenseMlaNumSplits(tokens, width);
  const size_t bytes = Sm120DenseMlaWorkspaceBytes(tokens, heads, width);
  KLLM_KERNEL_CHECK(bytes <= workspace_bytes &&
                    (bytes == 0 || (workspace && reinterpret_cast<uintptr_t>(workspace) % 256 == 0)));
#if defined(LLM_KERNELS_HAS_SM120A)
  auto* lse = static_cast<float*>(workspace);
  auto* partial =
      bytes ? reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(workspace) +
                                               Align256(static_cast<size_t>(tokens) * heads * splits * sizeof(float)))
            : nullptr;
  const int span = Sm120DenseMlaSplitSpan(tokens, width);
  auto* out = static_cast<__nv_bfloat16*>(output);
  if (heads == 8)
    DenseAttention<8><<<dim3(tokens, splits), 128, 0, stream>>>(q, primary, extra, splits, span, attention_scale, sink,
                                                                partial, lse, out, output_lse_log2);
  else
    DenseAttention<16><<<dim3(tokens, splits), 128, 0, stream>>>(q, primary, extra, splits, span, attention_scale, sink,
                                                                 partial, lse, out, output_lse_log2);
  if (splits > 1) {
    // Pair stores require only four-byte output alignment. Keep the scalar
    // path for valid BF16 output views displaced by a single element.
    if (reinterpret_cast<uintptr_t>(output) % 4 == 0)
      DenseMerge<true><<<dim3(tokens, heads), 128, 0, stream>>>(
          partial, lse, splits, heads, sink, out, output_lse_log2);
    else
      DenseMerge<false><<<dim3(tokens, heads), 128, 0, stream>>>(partial, lse, splits, heads, sink, out, output_lse_log2);
  }
  KLLM_KERNEL_CHECK(cudaPeekAtLastError() == cudaSuccess);
#endif
}
}  // namespace llm_kernels::nvidia
