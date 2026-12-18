/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v41/c1.h"

#if defined(HAS_SM120) || defined(HAS_SM120A)
#  include "csrc/kernels/nvidia/others/flashinfer/main/v2/sparse_mla_sm120/dsv4_nvfp4_writer.cuh"
#endif
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/deepseek_v4/fp8_utils.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/type.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/utils.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/vec.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/warp.cuh"
#include "csrc/utils/nvidia/assert.h"
#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {

using namespace llm_kernels::utils;

/// \brief Need to improve register usage to reduce latency
#define C1_KERNEL __global__ __launch_bounds__(128, 4)

/// \brief Elements each lane owns (one warp covers the whole head; lane `l`
/// owns `[l * E, (l + 1) * E)`): 16 at head_dim 512, 4 at 128.
template <int64_t kHeadDim>
constexpr int kC1LaneElems = static_cast<int>(kHeadDim) / device::kWarpThreads;

// -----------------------------------------------------------------------------
// Device helpers
// -----------------------------------------------------------------------------

/// \brief In-place warp RMSNorm over the fp32 working set with the bf16
/// weight (the projection already rounded the input, so the statistic sees
/// the loaded values as they are).
template <int64_t kHeadDim>
SGL_DEVICE void c1_rmsnorm(float* data, const void* norm_weight_v, float eps) {
  using namespace device;

  constexpr int kLaneElems = kC1LaneElems<kHeadDim>;
  const int32_t lane = threadIdx.x % kWarpThreads;
  const auto* weight = static_cast<const __nv_bfloat16*>(norm_weight_v) + lane * kLaneElems;

  float local_sqrsum = 0.0f;
#pragma unroll
  for (int32_t e = 0; e < kLaneElems; ++e) {
    local_sqrsum += data[e] * data[e];
  }
  const float sqrsum = warp::reduce_sum(local_sqrsum);
  constexpr float kInvScale = 1.0f / static_cast<float>(kHeadDim);
  const float norm_factor = math::rsqrt(sqrsum * kInvScale + eps);
#pragma unroll
  for (int32_t e = 0; e < kLaneElems; ++e) {
    data[e] = data[e] * norm_factor * cast<float>(weight[e]);
  }
}

/// \brief RoPE tail: rotate the last 64 elements with the freqs of `pos`; the
/// rotated pairs round back to bf16 (reference rope_tail order).
template <int64_t kHeadDim>
SGL_DEVICE void c1_rope_tail(float* data, const void* freqs_cis_v, int32_t pos) {
  using namespace device;

  constexpr int64_t kRopeDim = 64;
  constexpr int kLaneElems = kC1LaneElems<kHeadDim>;
  constexpr int32_t kRopeLaneBase = static_cast<int32_t>(kHeadDim - kRopeDim) / kLaneElems;  // 28 @ 512, 16 @ 128
  static_assert(kHeadDim == kLaneElems * kWarpThreads, "One warp must cover the whole head");

  const int32_t lane = threadIdx.x % kWarpThreads;
  if (lane >= kRopeLaneBase) {
    const auto* freqs = static_cast<const __nv_bfloat16*>(freqs_cis_v) + static_cast<int64_t>(pos) * kRopeDim;
    const int32_t pair_base = (lane - kRopeLaneBase) * (kLaneElems / 2);
    const auto* f_cos = freqs + pair_base;
    const auto* f_sin = freqs + kRopeDim / 2 + pair_base;
#pragma unroll
    for (int32_t j = 0; j < kLaneElems / 2; ++j) {
      const float cos_j = cast<float>(f_cos[j]);
      const float sin_j = cast<float>(f_sin[j]);
      const float x_real = data[j * 2 + 0];
      const float x_imag = data[j * 2 + 1];
      const float re = __fsub_rn(__fmul_rn(x_real, cos_j), __fmul_rn(x_imag, sin_j));
      const float im = __fadd_rn(__fmul_rn(x_real, sin_j), __fmul_rn(x_imag, cos_j));
      data[j * 2 + 0] = cast<float>(cast<__nv_bfloat16>(re));
      data[j * 2 + 1] = cast<float>(cast<__nv_bfloat16>(im));
    }
  }
}

// -----------------------------------------------------------------------------
// Main-attention store kernel (head_dim 512)
// -----------------------------------------------------------------------------

struct Compress1Params {
  /** \brief Shape: `[num_tokens, head_dim]` bf16, the wkv projection output (kNorm) or the c2-published latent (!kNorm)
   */
  const void* __restrict__ kv_score_input;
  /** \brief Shape: `[num_tokens, head_dim]` bf16 pre-RoPE latent out (kNorm only, always published) */
  void* __restrict__ kv_compressed_output;
  /** \brief Shape: `[head_dim]` bf16 RMSNorm weight (kNorm only) */
  const void* __restrict__ norm_weight;
  /** \brief RMSNorm epsilon (kNorm only) */
  float eps;
  /** \brief Shape: `[num_tokens, ]` the token's own position */
  const int32_t* __restrict__ positions;
  /** \brief Shape: `[-1, 64]` bf16, split cos|sin */
  const void* __restrict__ freqs_cis;
  /** \brief Paged fp8_e4m3 cache base pointer */
  void* __restrict__ cache;
  /** \brief Shape: `[num_tokens, ]` compressed cache slot, < 0 = skip store */
  const int32_t* __restrict__ out_loc;
  /** \brief Bytes per cache page */
  int64_t page_stride;
  /** \brief log2(slots per cache page) */
  uint32_t page_bits;
  /** \brief Number of tokens */
  uint32_t num_tokens;
};

// One warp per token (same layout as c2.cu: the plain fp8 store needs no
// reduction beyond the RMSNorm statistic, which a warp holds without shared
// memory).
//
// kNorm = true is the C1 entry: RMSNorm over the bf16 wkv projection output,
// then the RoPE tail at the token's own position.
//
// kNorm = false is the C2 store tail: the input is the post-norm latent c2
// already published, so it only RoPE-rotates at pos - 1 (the pair's even
// position).
//
// kNorm always publishes the pre-RoPE latent to kv_compressed_output -- the
// indexer consumes it.
template <int64_t kHeadDim, bool kNorm, bool kPacked, bool kNvfp4 = false>
C1_KERNEL void flash_c1_main_store_kernel(const __grid_constant__ Compress1Params params) {
  using namespace device;

  constexpr int kLaneElems = kC1LaneElems<kHeadDim>;
  static_assert(kHeadDim == kLaneElems * kWarpThreads, "One warp must cover the whole head");

  const uint32_t global_tid = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpThreads;

  if (global_tid >= params.num_tokens) return;

  const int32_t pos = params.positions[global_tid];
  // Step metadata, safe before the PDL wait; < 0 marks a slot-less row.
  const int32_t out_loc = params.out_loc[global_tid];

  PDLWaitPrimary</*kUsePDL=*/true>();

  // The C2 tail (kNorm = false) has no latent to publish, so a slot-less
  // row has nothing to do; kNorm still publishes.
  if constexpr (!kNorm) {
    if (out_loc < 0) {
      PDLTriggerSecondary</*kUsePDL=*/true>();
      return;
    }
  }

  const int32_t lane = threadIdx.x % kWarpThreads;
  const auto* src =
      static_cast<const __nv_bfloat16*>(params.kv_score_input) + global_tid * kHeadDim + lane * kLaneElems;

  float data[kLaneElems];
#pragma unroll
  for (int32_t e = 0; e < kLaneElems; ++e) {
    data[e] = cast<float>(src[e]);
  }

  if constexpr (kNorm) {
    // Publish the pre-RoPE latent; the trigger then lets the store tail
    // overlap the successor's preamble.
    c1_rmsnorm<kHeadDim>(data, params.norm_weight, params.eps);
    auto* out = static_cast<__nv_bfloat16*>(params.kv_compressed_output) + global_tid * kHeadDim + lane * kLaneElems;
    using StorageOut = AlignedVector<__nv_bfloat16, 8>;
#pragma unroll
    for (int32_t i = 0; i < kLaneElems / 8; ++i) {
      StorageOut vec;
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        vec[j] = cast<__nv_bfloat16>(data[i * 8 + j]);
      }
      *reinterpret_cast<StorageOut*>(out + i * 8) = vec;
    }
    PDLTriggerSecondary</*kUsePDL=*/true>();
  }

  if (out_loc < 0) return;

  // The latent stands for the token itself (kNorm), or for the pos-1 pair (!kNorm).
  c1_rope_tail<kHeadDim>(data, params.freqs_cis, kNorm ? pos : pos - 1);

  const int32_t page = out_loc >> params.page_bits;
  const int32_t row_off = out_loc & ((1 << params.page_bits) - 1);
  auto* page_ptr = static_cast<uint8_t*>(params.cache) + static_cast<int64_t>(page) * params.page_stride;
#if defined(HAS_SM120) || defined(HAS_SM120A)
  if constexpr (kNvfp4) {
    auto* value_ptr = page_ptr + size_t(row_off) * Dsv4Nvfp4Layout::DATA_BYTES_PER_TOKEN;
    if (lane < 28) {
      // Quantize the BF16 latent that the C1 path publishes to the indexer.
      float values[16];
#pragma unroll
      for (int e = 0; e < 16; ++e) values[e] = cast<float>(cast<__nv_bfloat16>(data[e]));
      StoreDsv4Nvfp4Group(values, page_ptr, row_off, 1 << params.page_bits, lane);
    } else {
      auto* rope = reinterpret_cast<__nv_bfloat16*>(value_ptr + Dsv4Nvfp4Layout::PACKED_NOPE_BYTES) + (lane - 28) * 16;
#pragma unroll
      for (int e = 0; e < 16; ++e) rope[e] = cast<__nv_bfloat16>(data[e]);
      if (lane == 28) {
        auto* scales = page_ptr + size_t(Dsv4Nvfp4Layout::DATA_BYTES_PER_TOKEN << params.page_bits) +
                       size_t(row_off) * Dsv4Nvfp4Layout::SCALE_BYTES_PER_TOKEN;
        *reinterpret_cast<uint32_t*>(scales + 28) = 0;
      }
    }
  } else if constexpr (kPacked) {
    // Same per-64 UE8M0 quantization and page layout as V4's fused KV insert.
    constexpr int kNopeDim = 448;
    constexpr int kDataBytes = 576;
    constexpr uint32_t kNopeMask = 0x0FFFFFFFu;
    auto* value_ptr = page_ptr + static_cast<int64_t>(row_off) * kDataBytes;
    if (lane < 28) {
      float amax = 0.0f;
#pragma unroll
      for (int e = 0; e < kLaneElems; ++e) amax = fmaxf(amax, fabsf(data[e]));
      amax = fmaxf(amax, __shfl_xor_sync(kNopeMask, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(kNopeMask, amax, 2));
      const int scale = deepseek_v4::fp8::cast_to_ue8m0(fmaxf(1e-4f, amax) / math::FP8_E4M3_MAX);
      const float inv_scale = deepseek_v4::fp8::inv_scale_ue8m0(scale);
      uint8_t bytes[kLaneElems];
#pragma unroll
      for (int e = 0; e < kLaneElems; ++e) {
        bytes[e] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(data[e] * inv_scale, __NV_SATFINITE, __NV_E4M3));
      }
      *reinterpret_cast<uint4*>(value_ptr + lane * kLaneElems) = *reinterpret_cast<const uint4*>(bytes);
      auto* scales = page_ptr + (static_cast<int64_t>(kDataBytes) << params.page_bits) + row_off * 8;
      if (lane % 4 == 0) scales[lane / 4] = static_cast<uint8_t>(scale);
      if (lane == 0) scales[7] = 0;
    } else {
      auto* rope = reinterpret_cast<__nv_bfloat16*>(value_ptr + kNopeDim) + (lane - 28) * kLaneElems;
#pragma unroll
      for (int e = 0; e < kLaneElems; ++e) rope[e] = cast<__nv_bfloat16>(data[e]);
    }
  } else
#endif
  {
    uint8_t bytes[kLaneElems];
#pragma unroll
    for (int e = 0; e < kLaneElems; ++e) {
      bytes[e] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(data[e], __NV_SATFINITE, __NV_E4M3));
    }
    auto* value_ptr = page_ptr + static_cast<int64_t>(row_off) * kHeadDim;
    *reinterpret_cast<uint4*>(value_ptr + lane * kLaneElems) = *reinterpret_cast<const uint4*>(bytes);
  }

  // The cache row is the only output on the C2 tail.
  if constexpr (!kNorm) {
    PDLTriggerSecondary</*kUsePDL=*/true>();
  }
}

// -----------------------------------------------------------------------------
// Indexer store kernel (head_dim 128)
// -----------------------------------------------------------------------------

struct Compress1IndexerParams {
  /** \brief Shape: `[num_tokens, 128]` bf16, the wk projection output */
  const void* __restrict__ input;
  /** \brief Shape: `[128]` bf16 RMSNorm weight */
  const void* __restrict__ norm_weight;
  /** \brief RMSNorm epsilon */
  float eps;
  /** \brief Shape: `[num_tokens, ]` the compressed token's position */
  const int32_t* __restrict__ positions;
  /** \brief Shape: `[-1, 64]` bf16, split cos|sin */
  const void* __restrict__ freqs_cis;
  /** \brief Paged indexer cache base pointer */
  void* __restrict__ cache;
  /** \brief Shape: `[num_tokens, ]` indexer cache slot, < 0 = skip store */
  const int32_t* __restrict__ out_loc;
  /** \brief Bytes per cache page */
  int64_t page_stride;
  /** \brief log2(slots per cache page) */
  uint32_t page_bits;
  /** \brief Compression ratio (1 or 2); RoPE tail at positions[i] + 1 - compress_ratio */
  uint32_t compress_ratio;
  /** \brief Number of tokens */
  uint32_t num_tokens;
};

// One warp per token, RMSNorm + RoPE tail + fp8_e4m3 store into the indexer
// cache layout (fused_store_indexer_cache's): per page
// [value: 128B * page_size][scale: 4B * page_size], the whole 128-dim row as
// one abs-max fp8 group with a single fp32 scale. rows with out_loc < 0 exit
// early after the PDL wait.
template <int64_t kHeadDim>
C1_KERNEL void flash_c1_indexer_norm_rope_store_kernel(const __grid_constant__ Compress1IndexerParams params) {
  using namespace device;

  constexpr int kLaneElems = kC1LaneElems<kHeadDim>;  // 4
  static_assert(kHeadDim == 128, "the indexer store layout requires head_dim 128");
  static_assert(kHeadDim == kLaneElems * kWarpThreads, "One warp must cover the whole head");

  const uint32_t global_tid = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpThreads;

  if (global_tid >= params.num_tokens) return;

  const int32_t pos = params.positions[global_tid];
  const int32_t out_loc = params.out_loc[global_tid];

  PDLWaitPrimary</*kUsePDL=*/true>();

  if (out_loc < 0) {
    PDLTriggerSecondary</*kUsePDL=*/true>();
    return;
  }

  const int32_t lane = threadIdx.x % kWarpThreads;
  const auto* src = static_cast<const __nv_bfloat16*>(params.input) + global_tid * kHeadDim + lane * kLaneElems;

  float data[kLaneElems];
#pragma unroll
  for (int32_t e = 0; e < kLaneElems; ++e) {
    data[e] = cast<float>(src[e]);
  }
  c1_rmsnorm<kHeadDim>(data, params.norm_weight, params.eps);
  // The stored row stands for the [pos + 1 - ratio, pos] group: the token
  // itself at ratio 1, the pair's even base at ratio 2.
  c1_rope_tail<kHeadDim>(data, params.freqs_cis, pos + 1 - static_cast<int32_t>(params.compress_ratio));

  // One abs-max group over the whole row: scale = max(1e-4, abs_max) / fp8 max.
  float local_max = 0.0f;
#pragma unroll
  for (int32_t e = 0; e < kLaneElems; ++e) {
    local_max = fmaxf(local_max, fabsf(data[e]));
  }
  const float scale = fmaxf(1e-4f, warp::reduce_max(local_max)) / math::FP8_E4M3_MAX;
  const float inv_scale = 1.0f / scale;

  uint8_t bytes[kLaneElems];
#pragma unroll
  for (int32_t e = 0; e < kLaneElems; ++e) {
    bytes[e] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(data[e] * inv_scale, __NV_SATFINITE, __NV_E4M3));
  }
  const int32_t page = out_loc >> params.page_bits;
  const int32_t row_off = out_loc & ((1 << params.page_bits) - 1);
  auto* page_ptr = static_cast<uint8_t*>(params.cache) + static_cast<int64_t>(page) * params.page_stride;
  *reinterpret_cast<uint32_t*>(page_ptr + row_off * kHeadDim + lane * 4) = *reinterpret_cast<const uint32_t*>(bytes);
  if (lane == 0) {
    *reinterpret_cast<float*>(page_ptr + (kHeadDim << params.page_bits) + static_cast<int64_t>(row_off) * 4) = scale;
  }

  PDLTriggerSecondary</*kUsePDL=*/true>();
}

// -----------------------------------------------------------------------------
// Host launchers
// -----------------------------------------------------------------------------

namespace {

constexpr uint32_t kBlockSize = 128;
constexpr uint32_t kWarpsPerBlock = kBlockSize / device::kWarpThreads;  // 4

inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

}  // namespace

// norm_weight selects the path: non-null norms the input (kNorm), null takes
// the c2-published latent as is. kv_compressed_output (kNorm only) always
// publishes the pre-RoPE latent; ignored on the kNorm = false tail.
template <bool kPacked, bool kNvfp4 = false>
void launch_c1_norm_rope_store(const void* kv_score_input, void* kv_compressed_output, const void* norm_weight,
                              float eps, const int32_t* positions, const void* freqs_cis, void* cache,
                              const int32_t* out_loc, int64_t page_stride, uint32_t page_bits, uint32_t num_tokens,
                              cudaStream_t stream) {
  constexpr int64_t kHeadDim = 512;
  const Compress1Params params{
      kv_score_input, kv_compressed_output, norm_weight, eps,       positions, freqs_cis, cache,
      out_loc,        page_stride,          page_bits,   num_tokens};

  const uint32_t num_blocks = div_ceil(num_tokens, kWarpsPerBlock);
  if (num_blocks == 0) return;

  if (norm_weight != nullptr) {
    constexpr auto kernel = flash_c1_main_store_kernel<kHeadDim, /*kNorm=*/true, kPacked, kNvfp4>;
    LAUNCH_KERNEL_WITH_PDL(kernel, num_blocks, kBlockSize, 0, stream, params);
  } else {
    constexpr auto kernel = flash_c1_main_store_kernel<kHeadDim, /*kNorm=*/false, kPacked, kNvfp4>;
    LAUNCH_KERNEL_WITH_PDL(kernel, num_blocks, kBlockSize, 0, stream, params);
  }
}

void flash_c1_norm_rope_store(const void* kv_score_input, void* kv_compressed_output, const void* norm_weight,
                              float eps, const int32_t* positions, const void* freqs_cis, void* cache,
                              const int32_t* out_loc, int64_t page_stride, uint32_t page_bits, uint32_t num_tokens,
                              cudaStream_t stream, llm_kernels::utils::KVCacheType cache_type) {
#if defined(HAS_SM120) || defined(HAS_SM120A)
  if (cache_type == llm_kernels::utils::KVCacheType::kNvfp4DsMla) {
    launch_c1_norm_rope_store<false, true>(kv_score_input, kv_compressed_output, norm_weight, eps, positions,
                                         freqs_cis, cache, out_loc, page_stride, page_bits, num_tokens, stream);
  } else if (cache_type == llm_kernels::utils::KVCacheType::kFp8DsMla) {
    launch_c1_norm_rope_store<true>(kv_score_input, kv_compressed_output, norm_weight, eps, positions, freqs_cis,
                                    cache, out_loc, page_stride, page_bits, num_tokens, stream);
  } else
#endif
  {
    KLLM_KERNEL_CHECK(cache_type == llm_kernels::utils::KVCacheType::kFp8E4M3);
    launch_c1_norm_rope_store<false>(kv_score_input, kv_compressed_output, norm_weight, eps, positions, freqs_cis,
                                     cache, out_loc, page_stride, page_bits, num_tokens, stream);
  }
}

void flash_c1_indexer_norm_rope_store(const void* kv_score_input, const void* norm_weight, float eps,
                                      const int32_t* positions, const void* freqs_cis, void* cache,
                                      const int32_t* out_loc, int64_t page_stride, uint32_t page_bits,
                                      uint32_t compress_ratio, uint32_t num_tokens, cudaStream_t stream) {
  constexpr int64_t kHeadDim = 128;
  const Compress1IndexerParams params{kv_score_input, norm_weight, eps,       positions,      freqs_cis, cache,
                                      out_loc,        page_stride, page_bits, compress_ratio, num_tokens};

  const uint32_t num_blocks = div_ceil(num_tokens, kWarpsPerBlock);
  if (num_blocks == 0) return;

  constexpr auto kernel = flash_c1_indexer_norm_rope_store_kernel<kHeadDim>;
  LAUNCH_KERNEL_WITH_PDL(kernel, num_blocks, kBlockSize, 0, stream, params);
}

}  // namespace nvidia
}  // namespace llm_kernels
