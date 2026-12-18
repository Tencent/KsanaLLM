/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 *
#if (defined(HAS_SM120) || defined(HAS_SM120A))
 * Repack FP4 weights to the humming kernel memory layout (WGMMA on sm90 /
 * MMA on sm120+). Instantiates weight_repack_nk from humming/kernel/process.cuh.
#else
 * Repack FP4 weights to WGMMA memory layout for humming kernels.
 * Instantiates weight_repack_nk from humming/kernel/process.cuh.
#endif
 *
 * Template parameters for W4A16 path:
 *   kNumBitsB=4, kNumBitsA=16, kPackedInput=1,
 *   kShouldPreprocessForINT2FP=0, kShouldPreprocessWithZP=0,
#if (defined(HAS_SM120) || defined(HAS_SM120A))
 *   kShouldTransposeMiniBlock=(use_wgmma ? 1 : 0), kGroupSizeZP=0
#else
 *   kShouldTransposeMiniBlock=1, kGroupSizeZP=0
#endif
 *
 * Template parameters for W4A8 path:
 *   kNumBitsB=4, kNumBitsA=8, kPackedInput=1,
 *   kShouldPreprocessForINT2FP=0, kShouldPreprocessWithZP=0,
 *   kShouldTransposeMiniBlock=0, kGroupSizeZP=0
 *
#if (defined(HAS_SM120) || defined(HAS_SM120A))
 * Template parameters for W4A4 (MXMMA) path:
 *   kNumBitsB=4, kNumBitsA=4, kPackedInput=1,
 *   kShouldPreprocessForINT2FP=0 (e2m1 weight is a float type),
 *   kShouldPreprocessWithZP=0, kShouldTransposeMiniBlock=0 (MMA, and
 *   no fused-e8m0), kGroupSizeZP=0, interleave_mode=3.
 *
 * NOTE: kShouldTransposeMiniBlock follows the humming reference
 *   should_transpose_mini_block = use_wgmma && !use_fused_e8m0_scale.
 * For W4A16 (no fused E8M0 scale) it is architecture-dependent: WGMMA (sm90)
 * needs the mini-block transpose (=1), the MMA path (sm120+) does not (=0).
 * For W4A8 with fused E8M0 scale the layouts coincide, so the transpose is
 * always disabled (=0) on both architectures.
 * For W4A4 the MMA path (MXMMA) never transposes (=0); interleave_mode=3
 * (interleaved index for both low bits and sign bit — humming transform.py
 * uses 3 unless fused-e8m0-scale + fp8 activation). pack_size_k becomes
 * 256/4 = 64: output is [E, K/64, N*8] uint32.
#else
 * NOTE: kShouldTransposeMiniBlock differs between W4A16 (=1) and W4A8 (=0).
 * Matches humming reference: should_transpose_mini_block = use_wgmma && !use_fused_e8m0_scale.
 * For W4A8 with fused E8M0 scale, the mini-block transpose must be disabled.
#endif
 */

#include <cassert>
#include <humming/kernel/process.cuh>

#include "csrc/kernels/nvidia/others/humming/launcher/kernel_meta.h"
#include "csrc/utils/nvidia/assert.h"
#include "humming_preprocess.h"

namespace llm_kernels {
namespace nvidia {
namespace humming {
#if (defined(HAS_SM120) || defined(HAS_SM120A))

int GetHummingTargetSmVersion() {
  int device = 0, major = 0, minor = 0;
  KLLM_KERNEL_CHECK(cudaGetDevice(&device) == cudaSuccess);
  KLLM_KERNEL_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess);
  KLLM_KERNEL_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess);
  return major * 10 + minor;
}
#endif

void repack_weight_wgmma(cudaStream_t stream, const void* input, void* output, int64_t num_experts, int64_t size_n,
                         int64_t size_k, ComputeDtype compute_dtype) {
  // Input: [E, N, K*4/32] uint32 (FP4 packed, kPackedInput=1)
  //   gmem_stride (uint32 columns) = CEIL_DIV(size_k * 4, 32) = size_k / 8
  // Grid: each block processes a 64-row tile in N dimension
  //   gridDimX = ceil(size_n / 64)
  //   gridDimY = ceil(gmem_stride / smem_stride)
  //     where smem_stride = 64 * kNumBitsInputB / 32 = 64 * 4 / 32 = 8
  //   gridDimZ = num_experts

  // For packed FP4: kNumBitsInputB = 4, smem_stride = 64*4/32 = 8
  int64_t gmem_stride = (size_k * 4 + 31) / 32;  // K/8 for FP4 packed
  constexpr int64_t smem_stride = 8;             // 64 * 4 / 32

  dim3 grid(static_cast<unsigned>((size_n + 63) / 64),
            static_cast<unsigned>((gmem_stride + smem_stride - 1) / smem_stride), static_cast<unsigned>(num_experts));
  dim3 block(32);

  // interleave_mode matches humming layer.py:
  //   W4A16 (BF16): 3 -> interleaved index for both low bits and sign bit
  //   W4A8 (FP8 fused E8M0): 2 -> sequential index for low bits, interleaved for sign bit
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // kShouldTransposeMiniBlock (6th template param) matches humming reference:
  //   should_transpose_mini_block = use_wgmma && !use_fused_e8m0_scale
  //   -> W4A16: sm90 (WGMMA) = 1, sm120+ (MMA) = 0; W4A8: always 0.
  const bool use_wgmma = (GetHummingTargetSmVersion() == 90);
#endif
  if (compute_dtype == ComputeDtype::BF16) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    if (use_wgmma) {
      weight_repack_nk<4, 16, 1, 0, 0, 1, 0>
          <<<grid, block, 0, stream>>>(reinterpret_cast<const uint32_t*>(input), reinterpret_cast<uint32_t*>(output),
                                       nullptr, static_cast<uint32_t>(size_n), static_cast<uint32_t>(size_k),
                                       static_cast<uint32_t>(size_n), static_cast<uint32_t>(size_k),
                                       /*interleave_mode=*/3u);
    } else {
      // MMA path (sm120+): no mini-block transpose
      weight_repack_nk<4, 16, 1, 0, 0, 0, 0>
          <<<grid, block, 0, stream>>>(reinterpret_cast<const uint32_t*>(input), reinterpret_cast<uint32_t*>(output),
                                       nullptr, static_cast<uint32_t>(size_n), static_cast<uint32_t>(size_k),
                                       static_cast<uint32_t>(size_n), static_cast<uint32_t>(size_k),
                                       /*interleave_mode=*/3u);
    }
  } else if (compute_dtype == ComputeDtype::FP4) {
    // W4A4 (MXMMA) path: kNumBitsA=4, no mini-block transpose (MMA path,
    // no fused-e8m0). Matches humming transform.py repack_weight call for
    // a_dtype=float4e2m1: interleave_mode=3, use_packed_k_layout=False
    // (its static_assert(kNumBitsA == 8) forbids 4-bit A), so the regular
    // packed-K output path applies with pack_size_k = 256/4 = 64:
    // output [E, K/64, N*8] uint32 (same total bytes as the packed input).
    weight_repack_nk<4, 4, 1, 0, 0, 0, 0>
#else
    weight_repack_nk<4, 16, 1, 0, 0, 1, 0>
#endif
        <<<grid, block, 0, stream>>>(reinterpret_cast<const uint32_t*>(input), reinterpret_cast<uint32_t*>(output),
                                     nullptr, static_cast<uint32_t>(size_n), static_cast<uint32_t>(size_k),
                                     static_cast<uint32_t>(size_n), static_cast<uint32_t>(size_k),
                                     /*interleave_mode=*/3u);
  } else {
    // W4A8 path: kNumBitsA=8, kShouldTransposeMiniBlock=0
    // (use_fused_e8m0_scale disables the mini-block transpose; matches humming reference)
    weight_repack_nk<4, 8, 1, 0, 0, 0, 0>
        <<<grid, block, 0, stream>>>(reinterpret_cast<const uint32_t*>(input), reinterpret_cast<uint32_t*>(output),
                                     nullptr, static_cast<uint32_t>(size_n), static_cast<uint32_t>(size_k),
                                     static_cast<uint32_t>(size_n), static_cast<uint32_t>(size_k),
                                     /*interleave_mode=*/2u);
  }
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  KLLM_KERNEL_CHECK(cudaGetLastError() == cudaSuccess);
#endif
}

}  // namespace humming
}  // namespace nvidia
}  // namespace llm_kernels
