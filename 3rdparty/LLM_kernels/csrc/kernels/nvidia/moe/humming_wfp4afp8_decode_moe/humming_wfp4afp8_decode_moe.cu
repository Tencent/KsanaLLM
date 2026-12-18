/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "humming_wfp4afp8_decode_moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>

#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels::nvidia::moe {
namespace {

__device__ __forceinline__ float ToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float ToFloat(__half v) { return __half2float(v); }
__device__ __forceinline__ float ToFloat(float v) { return v; }

template <int kMod>
__device__ __forceinline__ int FastMod(int x) {
  if constexpr ((kMod & (kMod - 1)) == 0) {
    return x & (kMod - 1);
  } else {
    return x % kMod;
  }
}

template <typename T>
[[maybe_unused]] __device__ __forceinline__ void AtomicAdd2(T* dst, float v0, float v1);

template <>
[[maybe_unused]] __device__ __forceinline__ void AtomicAdd2<__nv_bfloat16>(__nv_bfloat16* dst, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __nv_bfloat162 val = __floats2bfloat162_rn(v0, v1);
  uint32_t raw;
  memcpy(&raw, &val, sizeof(raw));
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" : : "l"(dst), "r"(raw) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst), __floats2bfloat162_rn(v0, v1));
#endif
}

template <>
[[maybe_unused]] __device__ __forceinline__ void AtomicAdd2<__half>(__half* dst, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __half2 val = __floats2half2_rn(v0, v1);
  uint32_t raw;
  memcpy(&raw, &val, sizeof(raw));
  asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" : : "l"(dst), "r"(raw) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  atomicAdd(reinterpret_cast<__half2*>(dst), __floats2half2_rn(v0, v1));
#endif
}

template <>
__device__ __forceinline__ void AtomicAdd2<float>(float* dst, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("red.global.add.f32 [%0], %1;\n" : : "l"(dst), "f"(v0) : "memory");
  asm volatile("red.global.add.f32 [%0], %1;\n" : : "l"(dst + 1), "f"(v1) : "memory");
#else
  atomicAdd(dst, v0);
  atomicAdd(dst + 1, v1);
#endif
}

__device__ __forceinline__ uint32_t PackPairToU32(__nv_bfloat16*, float v0, float v1) {
  __nv_bfloat162 val = __floats2bfloat162_rn(v0, v1);
  uint32_t raw;
  memcpy(&raw, &val, sizeof(raw));
  return raw;
}

__device__ __forceinline__ uint32_t PackPairToU32(__half*, float v0, float v1) {
  __half2 val = __floats2half2_rn(v0, v1);
  uint32_t raw;
  memcpy(&raw, &val, sizeof(raw));
  return raw;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t PackPairToU32(float*, float, float) { return 0u; }

[[maybe_unused]] __device__ __forceinline__ void RedGlobalAddU32(__nv_bfloat16* dst, uint32_t raw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" : : "l"(dst), "r"(raw) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __nv_bfloat162 val;
  memcpy(&val, &raw, sizeof(raw));
  atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst), val);
#endif
}

__device__ __forceinline__ void RedGlobalAddU32(__half* dst, uint32_t raw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" : : "l"(dst), "r"(raw) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  __half2 val;
  memcpy(&val, &raw, sizeof(raw));
  atomicAdd(reinterpret_cast<__half2*>(dst), val);
#endif
}

[[maybe_unused]] __device__ __forceinline__ void RedGlobalAddU32(float*, uint32_t) {}

__device__ __forceinline__ uint16_t Float2ToFp8x2(float a, float b) {
  float2 f2;
  f2.x = a;
  f2.y = b;
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t Float4ToFp8x4(float a, float b, float c, float d) {
  uint16_t lo = Float2ToFp8x2(a, b);
  uint16_t hi = Float2ToFp8x2(c, d);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void CpAsyncCg16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
#endif
}

#if !defined(__CUDA_ARCH__) || !(__CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL))
__device__ __forceinline__ void CpAsyncCg16Zfill(void* smem_ptr, const void* gmem_ptr, bool guard) {
#  if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = guard ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
               : "memory");
#  endif
}
#endif

__device__ __forceinline__ void CpAsyncCa16Pred(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "  setp.ne.u32 p, %2, 0;\n"
      "  @p cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n"
      "}\n"
      :
      : "r"(smem_addr), "l"(gmem_ptr), "r"(static_cast<uint32_t>(pred))
      : "memory");
#endif
}

__device__ __forceinline__ void CpAsyncCommitGroup() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" : : : "memory");
#endif
}

template <int kGroup>
__device__ __forceinline__ void CpAsyncWaitGroup() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kGroup) : "memory");
#endif
}

template <int kStages>
__device__ __forceinline__ void CpAsyncWaitUpTo(int n) {
  if constexpr (kStages <= 2) {
    CpAsyncWaitGroup<0>();
  } else if constexpr (kStages == 3) {
    if (n >= 1) {
      CpAsyncWaitGroup<1>();
    } else {
      CpAsyncWaitGroup<0>();
    }
  } else {
    if (n >= 2) {
      CpAsyncWaitGroup<2>();
    } else if (n == 1) {
      CpAsyncWaitGroup<1>();
    } else {
      CpAsyncWaitGroup<0>();
    }
  }
}

template <int kMaxPending>
__device__ __forceinline__ void CpAsyncWaitMaxPending(int pending) {
  if constexpr (kMaxPending <= 0) {
    CpAsyncWaitGroup<0>();
  } else if constexpr (kMaxPending == 1) {
    if (pending >= 1) {
      CpAsyncWaitGroup<1>();
    } else {
      CpAsyncWaitGroup<0>();
    }
  } else if constexpr (kMaxPending == 2) {
    if (pending >= 2) {
      CpAsyncWaitGroup<2>();
    } else if (pending == 1) {
      CpAsyncWaitGroup<1>();
    } else {
      CpAsyncWaitGroup<0>();
    }
  } else {
    if (pending >= 3) {
      CpAsyncWaitGroup<3>();
    } else if (pending == 2) {
      CpAsyncWaitGroup<2>();
    } else if (pending == 1) {
      CpAsyncWaitGroup<1>();
    } else {
      CpAsyncWaitGroup<0>();
    }
  }
}

__device__ __forceinline__ uint32_t PrmtB32(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__)
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
#else
  return __byte_perm(a, b, sel);
#endif
}

__device__ __forceinline__ uint2 FusedDequantFp8Mxfp4(uint32_t qb, uint32_t exp_offset) {
  uint32_t exp_offset_buffer1 = (exp_offset * 0x08080800u) + ((0x03020100u << 2) - 0x00000400u);
  uint32_t exp_offset_buffer2 = (exp_offset * 0x08080808u) + (0x07060504u << 2);

  // Humming W4A8 normalized E8M0 exp_offset <= 12, so max LUT byte is 12*8+28 = 124 < 128 (MSB=0).
  // Masking qb once with 0x77777777u lets raw prmt.b32 avoid per-call 0x7777 LOP3s.
  uint32_t q7 = qb & 0x77777777u;
  uint32_t exp_offsets0 = PrmtB32(exp_offset_buffer1, exp_offset_buffer2, q7);
  uint32_t exp_offsets1 = PrmtB32(exp_offset_buffer1, exp_offset_buffer2, q7 >> 16);

  uint32_t r0 = ((qb << 4) & 0x80808080u) | exp_offsets0;
  uint32_t r1 = (qb & 0x80808080u) | exp_offsets1;
  return make_uint2(r0, r1);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)

template <uint32_t kSwizzleBytes>
__device__ __forceinline__ uint64_t MakeWgmmaSmemDesc(uint32_t smem_addr) {
  static_assert(kSwizzleBytes == 64 || kSwizzleBytes == 128);
  constexpr uint64_t kSwizzleType = (kSwizzleBytes == 128) ? 1ULL : 2ULL;
  constexpr uint64_t kStride = (kSwizzleBytes * 8ULL) >> 4;
  return (kSwizzleType << 62) | (kStride << 32) | static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu);
}

template <uint32_t kSwizzleBytes>
__device__ __forceinline__ uint64_t MakeWgmmaSmemDescDiv16(uint32_t smem_addr_div16) {
  static_assert(kSwizzleBytes == 64 || kSwizzleBytes == 128);
  constexpr uint64_t kSwizzleType = (kSwizzleBytes == 128) ? 1ULL : 2ULL;
  constexpr uint64_t kStride = (kSwizzleBytes * 8ULL) >> 4;
  constexpr uint64_t kDescHi = (kSwizzleType << 62) | (kStride << 32);
  uint64_t desc = kDescHi;
  reinterpret_cast<uint32_t*>(&desc)[0] = smem_addr_div16 & 0x3FFFu;
  return desc;
}

template <int kWait>
__device__ __forceinline__ void WgmmaWait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" : : "n"(kWait) : "memory");
}

template <int kTileM>
__device__ __forceinline__ void WgmmaM64K32Fp8x2(float* acc0, float* acc1, uint32_t b00, uint32_t b01, uint32_t b02,
                                                 uint32_t b03, uint32_t b10, uint32_t b11, uint32_t b12, uint32_t b13,
                                                 uint64_t desc) {
  if constexpr (kTileM == 8) {
    asm volatile(
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3}, {%8, %9, %10, %11}, %16, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
        "{%4, %5, %6, %7}, {%12, %13, %14, %15}, %16, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3]), "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]),
          "+f"(acc1[3])
        : "r"(b00), "r"(b01), "r"(b02), "r"(b03), "r"(b10), "r"(b11), "r"(b12), "r"(b13), "l"(desc)
        : "memory");
  } else if constexpr (kTileM == 16) {
    asm volatile(
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%16, %17, %18, %19}, %24, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
        "{%8, %9, %10, %11, %12, %13, %14, %15}, {%20, %21, %22, %23}, %24, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3]), "+f"(acc0[4]), "+f"(acc0[5]), "+f"(acc0[6]),
          "+f"(acc0[7]), "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3]), "+f"(acc1[4]), "+f"(acc1[5]),
          "+f"(acc1[6]), "+f"(acc1[7])
        : "r"(b00), "r"(b01), "r"(b02), "r"(b03), "r"(b10), "r"(b11), "r"(b12), "r"(b13), "l"(desc)
        : "memory");
  } else {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
        "{%16, %17, %18, %19}, %20, 1, 1, 1;\n"
        : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3]), "+f"(acc0[4]), "+f"(acc0[5]), "+f"(acc0[6]),
          "+f"(acc0[7]), "+f"(acc0[8]), "+f"(acc0[9]), "+f"(acc0[10]), "+f"(acc0[11]), "+f"(acc0[12]), "+f"(acc0[13]),
          "+f"(acc0[14]), "+f"(acc0[15])
        : "r"(b00), "r"(b01), "r"(b02), "r"(b03), "l"(desc));
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
        "{%16, %17, %18, %19}, %20, 1, 1, 1;\n"
        : "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3]), "+f"(acc1[4]), "+f"(acc1[5]), "+f"(acc1[6]),
          "+f"(acc1[7]), "+f"(acc1[8]), "+f"(acc1[9]), "+f"(acc1[10]), "+f"(acc1[11]), "+f"(acc1[12]), "+f"(acc1[13]),
          "+f"(acc1[14]), "+f"(acc1[15])
        : "r"(b10), "r"(b11), "r"(b12), "r"(b13), "l"(desc));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  }
}

__device__ __forceinline__ void DequantB128ForWgmma(const uint4& qb, uint32_t bs32, uint32_t* out0, uint32_t* out1) {
  const uint32_t s0 = bs32 & 0xFFu;
  const uint32_t s1 = PrmtB32(bs32, 0u, 0x4441u);
  const uint32_t s2 = PrmtB32(bs32, 0u, 0x4442u);
  const uint32_t s3 = bs32 >> 24;
  const uint2 d0 = FusedDequantFp8Mxfp4(qb.x, s0);
  const uint2 d1 = FusedDequantFp8Mxfp4(qb.y, s1);
  const uint2 d2 = FusedDequantFp8Mxfp4(qb.z, s2);
  const uint2 d3 = FusedDequantFp8Mxfp4(qb.w, s3);
  out0[0] = d0.x;
  out0[1] = d1.x;
  out0[2] = d0.y;
  out0[3] = d1.y;
  out1[0] = d2.x;
  out1[1] = d3.x;
  out1[2] = d2.y;
  out1[3] = d3.y;
}

#else

__device__ __forceinline__ void MmaM16N8K32Fp8(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                               uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                               float c2, float c3) {
#  if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#  endif
}

#endif

__device__ __forceinline__ float WarpReduceMax(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
  }
  return val;
}

__device__ __forceinline__ int32_t WarpScanInclusiveSum(int32_t val, int lane) {
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    int32_t n = __shfl_up_sync(0xffffffff, val, offset);
    if (lane >= offset) val += n;
  }
  return val;
}

__device__ __forceinline__ float2 Unpack2ToFloat(__half*, uint32_t w) {
  __half2 h2;
  memcpy(&h2, &w, sizeof(w));
  return __half22float2(h2);
}

__device__ __forceinline__ float2 Unpack2ToFloat(__nv_bfloat16*, uint32_t w) {
  __nv_bfloat162 b2;
  memcpy(&b2, &w, sizeof(w));
  return __bfloat1622float2(b2);
}

template <typename T>
__device__ __forceinline__ float LocalMaxU4(uint4 v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b0, b1, b2, b3;
    memcpy(&b0, &v.x, sizeof(b0));
    memcpy(&b1, &v.y, sizeof(b1));
    memcpy(&b2, &v.z, sizeof(b2));
    memcpy(&b3, &v.w, sizeof(b3));
    __nv_bfloat162 m01 = __hmax2(__habs2(b0), __habs2(b1));
    __nv_bfloat162 m23 = __hmax2(__habs2(b2), __habs2(b3));
    __nv_bfloat162 m03 = __hmax2(m01, m23);
    float2 f = __bfloat1622float2(m03);
    return fmaxf(f.x, f.y);
#endif
  } else if constexpr (std::is_same_v<T, __half>) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &v.x, sizeof(h0));
    memcpy(&h1, &v.y, sizeof(h1));
    memcpy(&h2, &v.z, sizeof(h2));
    memcpy(&h3, &v.w, sizeof(h3));
    __half2 m01 = __hmax2(__habs2(h0), __habs2(h1));
    __half2 m23 = __hmax2(__habs2(h2), __habs2(h3));
    __half2 m03 = __hmax2(m01, m23);
    float2 f = __half22float2(m03);
    return fmaxf(f.x, f.y);
#endif
  }
  float mx = 0.0f;
  if constexpr (sizeof(T) == 2) {
    float2 f0 = Unpack2ToFloat(static_cast<T*>(nullptr), v.x);
    float2 f1 = Unpack2ToFloat(static_cast<T*>(nullptr), v.y);
    float2 f2 = Unpack2ToFloat(static_cast<T*>(nullptr), v.z);
    float2 f3 = Unpack2ToFloat(static_cast<T*>(nullptr), v.w);
    mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  }
  return mx;
}

template <typename T>
__device__ __forceinline__ uint2 QuantizeU4ToFp8x8(uint4 v, float inv_scale) {
  if constexpr (sizeof(T) == 2) {
    float2 f0 = Unpack2ToFloat(static_cast<T*>(nullptr), v.x);
    float2 f1 = Unpack2ToFloat(static_cast<T*>(nullptr), v.y);
    float2 f2 = Unpack2ToFloat(static_cast<T*>(nullptr), v.z);
    float2 f3 = Unpack2ToFloat(static_cast<T*>(nullptr), v.w);
    uint16_t h0 = Float2ToFp8x2(f0.x * inv_scale, f0.y * inv_scale);
    uint16_t h1 = Float2ToFp8x2(f1.x * inv_scale, f1.y * inv_scale);
    uint16_t h2 = Float2ToFp8x2(f2.x * inv_scale, f2.y * inv_scale);
    uint16_t h3 = Float2ToFp8x2(f3.x * inv_scale, f3.y * inv_scale);
    return make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                      static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
  }
  return make_uint2(0u, 0u);
}

template <int kVal>
struct CtInt {
  static constexpr int value = kVal;
};

template <int kCount, int kIdx = 0, typename Fn>
__device__ __forceinline__ void UnrollStages(Fn&& fn) {
  if constexpr (kIdx < kCount) {
    fn(CtInt<kIdx>{});
    if constexpr (kIdx + 1 < kCount) {
      UnrollStages<kCount, kIdx + 1>(fn);
    }
  }
}

__device__ __forceinline__ void ComputeDecodeStreamKSchedule(int32_t mn_blocks, int32_t k_chunks, int32_t p_blocks,
                                                             int32_t& out_dp_mn, int32_t& out_sk_mn,
                                                             int32_t& out_sk_iters, int32_t& out_split_k,
                                                             int32_t sk_mode = 0) {
  out_dp_mn = 0;
  out_sk_mn = 0;
  out_sk_iters = 0;
  out_split_k = 0;
  if (mn_blocks <= 0 || k_chunks <= 0 || p_blocks <= 0) {
    return;
  }
  if (sk_mode == 3 || (sk_mode == 2 && mn_blocks > p_blocks)) {
    out_dp_mn = mn_blocks;
    return;
  }
  // sk_mode == 4: GEMM2 Stream-K-or-DP mode (all outputs already use BF16 AtomicAdd2,
  // so split_k==1 gives zero reduction savings when it underutilizes SMs).
  // sk_mode == 5: Stream-K for pair_out STG.128 mode (eliminates wave tails with uncontended SK pair_out REDG).
  if (mn_blocks <= p_blocks) {
    const int32_t split_k = min(k_chunks, p_blocks / mn_blocks);
    const int32_t static_work = (k_chunks + split_k - 1) / split_k;
    const int32_t streamk_work = (mn_blocks * k_chunks + p_blocks - 1) / p_blocks;
    const bool allow_split1 = (sk_mode == 4) ? (mn_blocks * 100 >= p_blocks * 88) : true;
    const bool high_util =
        (sk_mode == 0) || ((split_k == 1) ? allow_split1 : (mn_blocks * split_k * 100 >= p_blocks * 88));
    if (split_k >= 1 && static_work <= streamk_work + 1 && high_util) {
      out_split_k = split_k;
      return;
    }
  }
  if (sk_mode == 5) {
    const int32_t rem = mn_blocks % p_blocks;
    if (mn_blocks >= p_blocks * 16 || (mn_blocks > p_blocks && (rem == 0 || rem * 100 >= p_blocks * 88))) {
      out_dp_mn = mn_blocks;
      return;
    }
  } else {
    // When plenty of full MN waves exist (or short-K last wave already fills >=78% of SMs),
    // pure DP avoids splitting short K reductions across extra partial epilogues.
    if (mn_blocks >= p_blocks * 4 || (k_chunks <= 6 && mn_blocks >= p_blocks * 2) ||
        (k_chunks <= 12 && mn_blocks > p_blocks && (mn_blocks % p_blocks) * 100 >= p_blocks * 78)) {
      out_dp_mn = mn_blocks;
      return;
    }
  }
  int32_t sk_mn = mn_blocks;
  if (mn_blocks > p_blocks) {
    sk_mn = mn_blocks % p_blocks;
    if (sk_mn > 0 && (sk_mn * k_chunks < p_blocks || sk_mn * 10 <= p_blocks)) {
      sk_mn += p_blocks;
    }
  }
  out_dp_mn = mn_blocks - sk_mn;
  out_sk_mn = sk_mn;
  const int32_t sk_mnk = sk_mn * k_chunks;
  out_sk_iters = (sk_mn > 0) ? ((sk_mnk + p_blocks - 1) / p_blocks) : 0;
}

template <typename T>
__device__ __forceinline__ void FusedGateWarp384Vec(const void* __restrict__ gating_output,
                                                    const float* __restrict__ e_score_bias, bool renormalize,
                                                    float routed_scaling_factor, int32_t m, int32_t topk,
                                                    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
                                                    int lane) {
  const T* row = reinterpret_cast<const T*>(gating_output) + static_cast<size_t>(m) * 384;
  float reg_s[12];
  auto eval_softplus_sqrt = [](float val) -> float {
    float v = (val > 20.0f) ? val : __logf(1.0f + __expf(val));
    return sqrtf(v);
  };
  if constexpr (sizeof(T) == 2) {
    const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(row) + lane);
    const uint2 u2 = __ldg(reinterpret_cast<const uint2*>(row + 256) + lane);
    const float2 f0 = Unpack2ToFloat(static_cast<T*>(nullptr), u4.x);
    const float2 f1 = Unpack2ToFloat(static_cast<T*>(nullptr), u4.y);
    const float2 f2 = Unpack2ToFloat(static_cast<T*>(nullptr), u4.z);
    const float2 f3 = Unpack2ToFloat(static_cast<T*>(nullptr), u4.w);
    const float2 f4 = Unpack2ToFloat(static_cast<T*>(nullptr), u2.x);
    const float2 f5 = Unpack2ToFloat(static_cast<T*>(nullptr), u2.y);
    reg_s[0] = eval_softplus_sqrt(f0.x);
    reg_s[1] = eval_softplus_sqrt(f0.y);
    reg_s[2] = eval_softplus_sqrt(f1.x);
    reg_s[3] = eval_softplus_sqrt(f1.y);
    reg_s[4] = eval_softplus_sqrt(f2.x);
    reg_s[5] = eval_softplus_sqrt(f2.y);
    reg_s[6] = eval_softplus_sqrt(f3.x);
    reg_s[7] = eval_softplus_sqrt(f3.y);
    reg_s[8] = eval_softplus_sqrt(f4.x);
    reg_s[9] = eval_softplus_sqrt(f4.y);
    reg_s[10] = eval_softplus_sqrt(f5.x);
    reg_s[11] = eval_softplus_sqrt(f5.y);
  } else {
#pragma unroll
    for (int r = 0; r < 12; ++r) reg_s[r] = 0.0f;
  }
  if (e_score_bias != nullptr) {
    if ((reinterpret_cast<uintptr_t>(e_score_bias) & 15u) == 0) {
      const float4* bias_f4 = reinterpret_cast<const float4*>(e_score_bias);
      const float4 b0 = __ldg(&bias_f4[lane * 2]);
      const float4 b1 = __ldg(&bias_f4[lane * 2 + 1]);
      const float4 b2 = __ldg(&bias_f4[64 + lane]);
      reg_s[0] += b0.x;
      reg_s[1] += b0.y;
      reg_s[2] += b0.z;
      reg_s[3] += b0.w;
      reg_s[4] += b1.x;
      reg_s[5] += b1.y;
      reg_s[6] += b1.z;
      reg_s[7] += b1.w;
      reg_s[8] += b2.x;
      reg_s[9] += b2.y;
      reg_s[10] += b2.z;
      reg_s[11] += b2.w;
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) reg_s[r] += __ldg(&e_score_bias[lane * 8 + r]);
#pragma unroll
      for (int r = 0; r < 4; ++r) reg_s[8 + r] += __ldg(&e_score_bias[256 + lane * 4 + r]);
    }
  }

  int32_t my_e = 0;
  float my_w = 0.0f;
  for (int k_idx = 0; k_idx < topk; ++k_idx) {
    float max_val = reg_s[0];
    int best_e = lane * 8;
#pragma unroll
    for (int r = 1; r < 8; ++r) {
      if (reg_s[r] > max_val) {
        max_val = reg_s[r];
        best_e = lane * 8 + r;
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (reg_s[8 + r] > max_val) {
        max_val = reg_s[8 + r];
        best_e = 256 + lane * 4 + r;
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float other_max = __shfl_xor_sync(0xffffffff, max_val, mask);
      const int other_e = __shfl_xor_sync(0xffffffff, best_e, mask);
      if (other_max > max_val || (other_max == max_val && other_e < best_e)) {
        max_val = other_max;
        best_e = other_e;
      }
    }
    if (lane == k_idx) {
      float raw_w = max_val;
      if (e_score_bias != nullptr) raw_w -= __ldg(&e_score_bias[best_e]);
      my_e = best_e;
      my_w = raw_w;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (lane * 8 + r == best_e) reg_s[r] = -3.4e38f;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (256 + lane * 4 + r == best_e) reg_s[8 + r] = -3.4e38f;
    }
  }

  float scale = routed_scaling_factor;
  if (renormalize) {
    float sum = (lane < topk) ? my_w : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sum += __shfl_xor_sync(0xffffffff, sum, mask);
    }
    const float denom = (sum > 0.0f) ? sum : 1.0f;
    scale /= denom;
  }
  if (lane < topk) {
    const int32_t idx = m * topk + lane;
    out_ids[idx] = my_e;
    out_weights[idx] = my_w * scale;
  }
}

template <typename T, int kExpertGroups = 16>
__device__ __forceinline__ void FusedGateWarp(const void* __restrict__ gating_output, bool gating_is_fp32,
                                              const float* __restrict__ e_score_bias, bool renormalize,
                                              float routed_scaling_factor, int32_t m, int32_t num_global_experts,
                                              int32_t topk, int32_t* __restrict__ out_ids,
                                              float* __restrict__ out_weights, int lane) {
  float reg_s[kExpertGroups];
  if (gating_is_fp32) {
    const float* row = reinterpret_cast<const float*>(gating_output) + static_cast<size_t>(m) * num_global_experts;
#pragma unroll
    for (int r = 0; r < kExpertGroups; ++r) {
      const int e = r * 32 + lane;
      if (e < num_global_experts) {
        float val = __ldg(&row[e]);
        val = (val > 20.0f) ? val : __logf(1.0f + __expf(val));
        float raw = sqrtf(val);
        if (e_score_bias != nullptr) raw += __ldg(&e_score_bias[e]);
        reg_s[r] = raw;
      } else {
        reg_s[r] = -3.4e38f;
      }
    }
  } else {
    const T* row = reinterpret_cast<const T*>(gating_output) + static_cast<size_t>(m) * num_global_experts;
#pragma unroll
    for (int r = 0; r < kExpertGroups; ++r) {
      const int e = r * 32 + lane;
      if (e < num_global_experts) {
        float val = ToFloat(__ldg(&row[e]));
        val = (val > 20.0f) ? val : __logf(1.0f + __expf(val));
        float raw = sqrtf(val);
        if (e_score_bias != nullptr) raw += __ldg(&e_score_bias[e]);
        reg_s[r] = raw;
      } else {
        reg_s[r] = -3.4e38f;
      }
    }
  }

  int32_t my_e = 0;
  float my_w = 0.0f;
  for (int k_idx = 0; k_idx < topk; ++k_idx) {
    float max_val = reg_s[0];
    int best_e = lane;
#pragma unroll
    for (int r = 1; r < kExpertGroups; ++r) {
      if (reg_s[r] > max_val) {
        max_val = reg_s[r];
        best_e = r * 32 + lane;
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float other_max = __shfl_xor_sync(0xffffffff, max_val, mask);
      const int other_e = __shfl_xor_sync(0xffffffff, best_e, mask);
      if (other_max > max_val || (other_max == max_val && other_e < best_e)) {
        max_val = other_max;
        best_e = other_e;
      }
    }
    if (lane == k_idx) {
      float raw_w = max_val;
      if (e_score_bias != nullptr) {
        raw_w -= __ldg(&e_score_bias[best_e]);
      }
      my_e = best_e;
      my_w = raw_w;
    }
#pragma unroll
    for (int r = 0; r < kExpertGroups; ++r) {
      if (r * 32 + lane == best_e) reg_s[r] = -3.4e38f;
    }
  }

  float scale = routed_scaling_factor;
  if (renormalize) {
    float sum = (lane < topk) ? my_w : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sum += __shfl_xor_sync(0xffffffff, sum, mask);
    }
    const float denom = (sum > 0.0f) ? sum : 1.0f;
    scale /= denom;
  }
  if (lane < topk) {
    const int32_t idx = m * topk + lane;
    out_ids[idx] = my_e;
    out_weights[idx] = my_w * scale;
  }
}

struct GateCtaSmem {
  float wmax[2][8];
  int32_t widx[2][8];
  float topw[32];
};

template <typename T>
__device__ __forceinline__ void FusedGateCta256(const void* __restrict__ gating_output, bool gating_is_fp32,
                                                const float* __restrict__ e_score_bias, bool renormalize,
                                                float routed_scaling_factor, int32_t m, int32_t num_global_experts,
                                                int32_t topk, int32_t* __restrict__ out_ids,
                                                float* __restrict__ out_weights, GateCtaSmem& smem, int tid,
                                                int warp_id, int lane) {
  const int e0 = tid;
  const int e1 = tid + 256;
  float s0 = -3.4e38f;
  float s1 = -3.4e38f;

  auto eval_raw = [&](int e, float val) -> float {
    float v = (val > 20.0f) ? val : __logf(1.0f + __expf(val));
    float raw = sqrtf(v);
    if (e_score_bias != nullptr) raw += __ldg(&e_score_bias[e]);
    return raw;
  };
  if (gating_is_fp32) {
    const float* row = reinterpret_cast<const float*>(gating_output) + static_cast<size_t>(m) * num_global_experts;
    if (e0 < num_global_experts) s0 = eval_raw(e0, __ldg(&row[e0]));
    if (e1 < num_global_experts) s1 = eval_raw(e1, __ldg(&row[e1]));
  } else {
    const T* row = reinterpret_cast<const T*>(gating_output) + static_cast<size_t>(m) * num_global_experts;
    if (e0 < num_global_experts) s0 = eval_raw(e0, ToFloat(__ldg(&row[e0])));
    if (e1 < num_global_experts) s1 = eval_raw(e1, ToFloat(__ldg(&row[e1])));
  }

  for (int k_idx = 0; k_idx < topk; ++k_idx) {
    float lmax = s0;
    int lidx = e0;
    if (s1 > lmax) {
      lmax = s1;
      lidx = e1;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float omax = __shfl_xor_sync(0xffffffff, lmax, mask);
      const int oidx = __shfl_xor_sync(0xffffffff, lidx, mask);
      if (omax > lmax || (omax == lmax && oidx < lidx)) {
        lmax = omax;
        lidx = oidx;
      }
    }
    const int buf = k_idx & 1;
    if (lane == 0) {
      smem.wmax[buf][warp_id] = lmax;
      smem.widx[buf][warp_id] = lidx;
    }
    __syncthreads();

    float gmax = (lane < 8) ? smem.wmax[buf][lane] : -3.4e38f;
    int gidx = (lane < 8) ? smem.widx[buf][lane] : 0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float omax = __shfl_xor_sync(0xffffffff, gmax, mask);
      const int oidx = __shfl_xor_sync(0xffffffff, gidx, mask);
      if (omax > gmax || (omax == gmax && oidx < gidx)) {
        gmax = omax;
        gidx = oidx;
      }
    }
    const float best_v = __shfl_sync(0xffffffff, gmax, 0);
    const int best_e = __shfl_sync(0xffffffff, gidx, 0);
    if (tid == 0) {
      float raw_w = best_v;
      if (e_score_bias != nullptr) raw_w -= __ldg(&e_score_bias[best_e]);
      out_ids[m * topk + k_idx] = best_e;
      smem.topw[k_idx] = raw_w;
    }
    if (e0 == best_e) s0 = -3.4e38f;
    if (e1 == best_e) s1 = -3.4e38f;
  }

  __syncthreads();
  if (warp_id == 0) {
    const float my_w = (lane < topk) ? smem.topw[lane] : 0.0f;
    float scale = routed_scaling_factor;
    if (renormalize) {
      float sum = my_w;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, mask);
      }
      scale /= (sum > 0.0f) ? sum : 1.0f;
    }
    if (lane < topk) {
      out_weights[m * topk + lane] = my_w * scale;
    }
  }
}

template <typename T>
__device__ __forceinline__ void QuantizeTokenRow256(const T* __restrict__ src_row, T* __restrict__ out_row,
                                                    uint8_t* __restrict__ dst_row, float* __restrict__ act1_scale_m,
                                                    int32_t hidden_size, float* __restrict__ s_warp_max, int tid,
                                                    int warp_id, int lane, bool skip_output_init, const T* shared_row) {
  const int32_t vec_elems = hidden_size / 8;
  uint4 c0 = make_uint4(0, 0, 0, 0);
  uint4 c1 = make_uint4(0, 0, 0, 0);
  uint4 c2 = make_uint4(0, 0, 0, 0);
  uint4 c3 = make_uint4(0, 0, 0, 0);
  float local_max = 0.0f;

  if constexpr (sizeof(T) == 2) {
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_row);
    const uint4* shared_u4 = reinterpret_cast<const uint4*>(shared_row);
    const uint4 z = make_uint4(0, 0, 0, 0);
    if (tid < vec_elems) {
      c0 = __ldg(&src_u4[tid]);
      if (!skip_output_init) out_u4[tid] = shared_u4 != nullptr ? __ldg(&shared_u4[tid]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c0));
    }
    if (tid + 256 < vec_elems) {
      c1 = __ldg(&src_u4[tid + 256]);
      if (!skip_output_init) out_u4[tid + 256] = shared_u4 != nullptr ? __ldg(&shared_u4[tid + 256]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c1));
    }
    if (tid + 512 < vec_elems) {
      c2 = __ldg(&src_u4[tid + 512]);
      if (!skip_output_init) out_u4[tid + 512] = shared_u4 != nullptr ? __ldg(&shared_u4[tid + 512]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c2));
    }
    if (tid + 768 < vec_elems) {
      c3 = __ldg(&src_u4[tid + 768]);
      if (!skip_output_init) out_u4[tid + 768] = shared_u4 != nullptr ? __ldg(&shared_u4[tid + 768]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c3));
    }
    for (int vi = tid + 1024; vi < vec_elems; vi += 256) {
      uint4 v = __ldg(&src_u4[vi]);
      if (!skip_output_init) out_u4[vi] = shared_u4 != nullptr ? __ldg(&shared_u4[vi]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(v));
    }
  } else {
    for (int32_t col = tid * 8; col < hidden_size; col += 256 * 8) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float fv = ToFloat(src_row[col + k]);
        if (!skip_output_init) out_row[col + k] = shared_row != nullptr ? shared_row[col + k] : T(0);
        local_max = fmaxf(local_max, fabsf(fv));
      }
    }
  }

  local_max = WarpReduceMax(local_max);
  if (lane == 0) s_warp_max[warp_id] = local_max;
  __syncthreads();

  if (warp_id == 0) {
    float w = (lane < 8) ? s_warp_max[lane] : 0.0f;
    w = WarpReduceMax(w);
    if (lane == 0) s_warp_max[0] = w;
  }
  __syncthreads();
  const float block_max = fmaxf(s_warp_max[0], 1e-30f);

  const float scale = block_max / 448.0f;
  const float inv_scale = 1.0f / scale;
  if (tid == 0) {
    *act1_scale_m = scale;
  }

  if constexpr (sizeof(T) == 2) {
    uint2* dst_u2 = reinterpret_cast<uint2*>(dst_row);
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    if (tid < vec_elems) dst_u2[tid] = QuantizeU4ToFp8x8<T>(c0, inv_scale);
    if (tid + 256 < vec_elems) dst_u2[tid + 256] = QuantizeU4ToFp8x8<T>(c1, inv_scale);
    if (tid + 512 < vec_elems) dst_u2[tid + 512] = QuantizeU4ToFp8x8<T>(c2, inv_scale);
    if (tid + 768 < vec_elems) dst_u2[tid + 768] = QuantizeU4ToFp8x8<T>(c3, inv_scale);
    for (int vi = tid + 1024; vi < vec_elems; vi += 256) {
      dst_u2[vi] = QuantizeU4ToFp8x8<T>(__ldg(&src_u4[vi]), inv_scale);
    }
  } else {
    for (int32_t col = tid * 4; col < hidden_size; col += 256 * 4) {
      uint16_t h0 = Float2ToFp8x2(ToFloat(src_row[col + 0]) * inv_scale, ToFloat(src_row[col + 1]) * inv_scale);
      uint16_t h1 = Float2ToFp8x2(ToFloat(src_row[col + 2]) * inv_scale, ToFloat(src_row[col + 3]) * inv_scale);
      *reinterpret_cast<uint32_t*>(dst_row + col) = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }
  }
}

template <typename T>
__device__ __forceinline__ void QuantizeTokenRow224(const T* __restrict__ src_row, T* __restrict__ out_row,
                                                    uint8_t* __restrict__ dst_row, float* __restrict__ act1_scale_m,
                                                    int32_t hidden_size, float* __restrict__ s_warp_max, int qtid,
                                                    int qw, int lane, bool skip_output_init, const T* shared_row) {
  const int32_t vec_elems = hidden_size / 8;
  uint4 c0 = make_uint4(0, 0, 0, 0);
  uint4 c1 = make_uint4(0, 0, 0, 0);
  uint4 c2 = make_uint4(0, 0, 0, 0);
  uint4 c3 = make_uint4(0, 0, 0, 0);
  float local_max = 0.0f;

  if constexpr (sizeof(T) == 2) {
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_row);
    const uint4* shared_u4 = reinterpret_cast<const uint4*>(shared_row);
    const uint4 z = make_uint4(0, 0, 0, 0);
    if (qtid < vec_elems) {
      c0 = __ldg(&src_u4[qtid]);
      if (!skip_output_init) out_u4[qtid] = shared_u4 != nullptr ? __ldg(&shared_u4[qtid]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c0));
    }
    if (qtid + 224 < vec_elems) {
      c1 = __ldg(&src_u4[qtid + 224]);
      if (!skip_output_init) out_u4[qtid + 224] = shared_u4 != nullptr ? __ldg(&shared_u4[qtid + 224]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c1));
    }
    if (qtid + 448 < vec_elems) {
      c2 = __ldg(&src_u4[qtid + 448]);
      if (!skip_output_init) out_u4[qtid + 448] = shared_u4 != nullptr ? __ldg(&shared_u4[qtid + 448]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c2));
    }
    if (qtid + 672 < vec_elems) {
      c3 = __ldg(&src_u4[qtid + 672]);
      if (!skip_output_init) out_u4[qtid + 672] = shared_u4 != nullptr ? __ldg(&shared_u4[qtid + 672]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c3));
    }
    for (int vi = qtid + 896; vi < vec_elems; vi += 224) {
      uint4 v = __ldg(&src_u4[vi]);
      if (!skip_output_init) out_u4[vi] = shared_u4 != nullptr ? __ldg(&shared_u4[vi]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(v));
    }
  } else {
    for (int32_t col = qtid * 8; col < hidden_size; col += 224 * 8) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float fv = ToFloat(src_row[col + k]);
        if (!skip_output_init) out_row[col + k] = shared_row != nullptr ? shared_row[col + k] : T(0);
        local_max = fmaxf(local_max, fabsf(fv));
      }
    }
  }

  local_max = WarpReduceMax(local_max);
  if (lane == 0) s_warp_max[qw] = local_max;
  asm volatile("bar.sync 1, 224;\n" ::: "memory");

  if (qw == 0) {
    float w = (lane < 7) ? s_warp_max[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      w = fmaxf(w, __shfl_xor_sync(0xffffffff, w, mask));
    }
    if (lane == 0) s_warp_max[0] = w;
  }
  asm volatile("bar.sync 1, 224;\n" ::: "memory");
  const float block_max = fmaxf(s_warp_max[0], 1e-30f);

  const float scale = block_max / 448.0f;
  const float inv_scale = 1.0f / scale;
  if (qtid == 0) {
    *act1_scale_m = scale;
  }

  if constexpr (sizeof(T) == 2) {
    uint2* dst_u2 = reinterpret_cast<uint2*>(dst_row);
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    if (qtid < vec_elems) dst_u2[qtid] = QuantizeU4ToFp8x8<T>(c0, inv_scale);
    if (qtid + 224 < vec_elems) dst_u2[qtid + 224] = QuantizeU4ToFp8x8<T>(c1, inv_scale);
    if (qtid + 448 < vec_elems) dst_u2[qtid + 448] = QuantizeU4ToFp8x8<T>(c2, inv_scale);
    if (qtid + 672 < vec_elems) dst_u2[qtid + 672] = QuantizeU4ToFp8x8<T>(c3, inv_scale);
    for (int vi = qtid + 896; vi < vec_elems; vi += 224) {
      dst_u2[vi] = QuantizeU4ToFp8x8<T>(__ldg(&src_u4[vi]), inv_scale);
    }
  } else {
    for (int32_t col = qtid * 4; col < hidden_size; col += 224 * 4) {
      uint16_t h0 = Float2ToFp8x2(ToFloat(src_row[col + 0]) * inv_scale, ToFloat(src_row[col + 1]) * inv_scale);
      uint16_t h1 = Float2ToFp8x2(ToFloat(src_row[col + 2]) * inv_scale, ToFloat(src_row[col + 3]) * inv_scale);
      *reinterpret_cast<uint32_t*>(dst_row + col) = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }
  }
}

template <bool kCompact512, bool kWaitForDependencies>
__device__ __forceinline__ void BuildDecodePlan256(
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights, bool use_gate_smem,
    const int32_t* __restrict__ gate_e, const float* __restrict__ gate_w, DecodeMoePlan* __restrict__ plan,
    int32_t* __restrict__ active_pair_tok_id, int32_t* __restrict__ active_pair_expert_id,
    float* __restrict__ active_pair_weight, int32_t* __restrict__ tile_expert, int32_t* __restrict__ tile_pair_start,
    int32_t* __restrict__ tile_pair_len, int32_t* __restrict__ tile_expert2, int32_t* __restrict__ tile_pair_start2,
    int32_t* __restrict__ tile_pair_len2, int32_t* __restrict__ tok_pair_idx, int32_t total_tokens, int32_t hidden_size,
    int32_t inter_size, int32_t num_experts, int32_t topk, bool absorb_shared, int32_t local_expert_start,
    int32_t tile_m, int32_t tile_m2, int32_t bn1, int32_t bk1, int32_t pblocks1, int32_t bn2, int32_t bk2,
    int32_t pblocks2, int32_t sk_mode1, int32_t sk_mode2, int tid, int warp_id, int lane) {
  constexpr int kSmemExperts = kCompact512 ? 512 : kDecodeMoeMaxExperts;
  __shared__ int32_t s_counts[kSmemExperts];
  __shared__ int32_t s_offsets[kSmemExperts];
  __shared__ int32_t s_tile_offsets[kSmemExperts];
  __shared__ int32_t s_warp_p[8];
  __shared__ int32_t s_warp_t[8];
  __shared__ int32_t s_warp_p2[8];
  __shared__ int32_t s_warp_t2[8];
  __shared__ int32_t s_chunk_p;
  __shared__ int32_t s_chunk_t;

  for (int e = tid; e < num_experts; e += 256) {
    s_counts[e] = 0;
  }
  __syncthreads();

  const int32_t eff_topk = absorb_shared ? (topk + 1) : topk;
  const int32_t numel = total_tokens * eff_topk;
  // Initialize CTA-local state before waiting for externally produced routing.
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if constexpr (kWaitForDependencies) cudaGridDependencySynchronize();
#endif
  if constexpr (!kCompact512) {
    __shared__ int16_t s_pos[kDecodeMoeMaxPairs];
    for (int32_t i = tid; i < numel; i += 256) {
      const int32_t tok = i / eff_topk;
      const int32_t slot = i - tok * eff_topk;
      const bool is_shared = absorb_shared && (slot == topk);
      const int32_t routed_idx = tok * topk + slot;
      const int32_t raw_e =
          is_shared ? (num_experts - 1) : (use_gate_smem ? gate_e[routed_idx] : __ldg(&topk_ids[routed_idx]));
      const int32_t e = raw_e - local_expert_start;
      if (e >= 0 && e < num_experts) {
        s_pos[i] = static_cast<int16_t>(atomicAdd(&s_counts[e], 1));
      } else {
        s_pos[i] = -1;
      }
    }
    __syncthreads();

    int32_t carry_p = 0;
    int32_t carry_t = 0;
    const int num_chunks = (num_experts + 255) >> 8;
    for (int ch = 0; ch < num_chunks; ++ch) {
      int e = (ch << 8) + tid;
      int32_t val_p = (e < num_experts) ? s_counts[e] : 0;
      int32_t val_t = (val_p > 0) ? ((val_p + tile_m - 1) / tile_m) : 0;

      int32_t inc_p = WarpScanInclusiveSum(val_p, lane);
      int32_t inc_t = WarpScanInclusiveSum(val_t, lane);
      if (lane == 31) {
        s_warp_p[warp_id] = inc_p;
        s_warp_t[warp_id] = inc_t;
      }
      __syncthreads();

      if (warp_id == 0) {
        int32_t wp = (lane < 8) ? s_warp_p[lane] : 0;
        int32_t wt = (lane < 8) ? s_warp_t[lane] : 0;
        int32_t w_inc_p = WarpScanInclusiveSum(wp, lane);
        int32_t w_inc_t = WarpScanInclusiveSum(wt, lane);
        if (lane < 8) {
          s_warp_p[lane] = w_inc_p - wp;
          s_warp_t[lane] = w_inc_t - wt;
        }
        if (lane == 7) {
          s_chunk_p = w_inc_p;
          s_chunk_t = w_inc_t;
        }
      }
      __syncthreads();

      if (e < num_experts) {
        s_offsets[e] = carry_p + s_warp_p[warp_id] + (inc_p - val_p);
        s_tile_offsets[e] = carry_t + s_warp_t[warp_id] + (inc_t - val_t);
      }
      carry_p += s_chunk_p;
      carry_t += s_chunk_t;
      __syncthreads();
    }

    const int32_t total_active = carry_p;
    const int32_t total_tiles = carry_t;
    if (tid == 0) {
      plan->num_active_pairs = total_active;
      plan->num_tiles = total_tiles;
      plan->tile_m = tile_m;
      if (total_active <= 0 || total_tiles <= 0) {
        plan->dp_mn1 = 0;
        plan->sk_mn_blocks1 = 0;
        plan->sk_iters_per_cta1 = 0;
        plan->split_k1 = 0;
      } else {
        ComputeDecodeStreamKSchedule(total_tiles * ((inter_size * 2) / bn1), hidden_size / bk1, pblocks1, plan->dp_mn1,
                                     plan->sk_mn_blocks1, plan->sk_iters_per_cta1, plan->split_k1, sk_mode1);
      }
    }

    for (int e = tid; e < num_experts; e += 256) {
      int32_t c = s_counts[e];
      if (c > 0) {
        int32_t n_tiles = (c + tile_m - 1) / tile_m;
        int32_t p_base = s_offsets[e];
        int32_t t_base = s_tile_offsets[e];
        for (int32_t lt = 0; lt < n_tiles; ++lt) {
          int32_t t = t_base + lt;
          int32_t off = lt * tile_m;
          int32_t rem = c - off;
          tile_expert[t] = e;
          tile_pair_start[t] = p_base + off;
          tile_pair_len[t] = (rem < tile_m) ? rem : tile_m;
        }
      }
    }

    if (tile_m2 == tile_m) {
      if (tid == 32) {
        plan->num_tiles2 = total_tiles;
        plan->tile_m2 = tile_m;
        if (total_active <= 0 || total_tiles <= 0) {
          plan->dp_mn2 = 0;
          plan->sk_mn_blocks2 = 0;
          plan->sk_iters_per_cta2 = 0;
          plan->split_k2 = 0;
        } else {
          ComputeDecodeStreamKSchedule(total_tiles * (hidden_size / bn2), inter_size / bk2, pblocks2, plan->dp_mn2,
                                       plan->sk_mn_blocks2, plan->sk_iters_per_cta2, plan->split_k2, sk_mode2);
        }
      }
    } else {
      __syncthreads();
      int32_t carry_t2 = 0;
      for (int ch = 0; ch < num_chunks; ++ch) {
        int e = (ch << 8) + tid;
        int32_t val_p = (e < num_experts) ? s_counts[e] : 0;
        int32_t val_t2 = (val_p > 0) ? ((val_p + tile_m2 - 1) / tile_m2) : 0;
        int32_t inc_t2 = WarpScanInclusiveSum(val_t2, lane);
        if (lane == 31) s_warp_t[warp_id] = inc_t2;
        __syncthreads();
        if (warp_id == 0) {
          int32_t wt = (lane < 8) ? s_warp_t[lane] : 0;
          int32_t w_inc_t = WarpScanInclusiveSum(wt, lane);
          if (lane < 8) s_warp_t[lane] = w_inc_t - wt;
          if (lane == 7) s_chunk_t = w_inc_t;
        }
        __syncthreads();
        if (e < num_experts) {
          s_tile_offsets[e] = carry_t2 + s_warp_t[warp_id] + (inc_t2 - val_t2);
        }
        carry_t2 += s_chunk_t;
        __syncthreads();
      }
      if (tid == 32) {
        plan->num_tiles2 = carry_t2;
        plan->tile_m2 = tile_m2;
        if (total_active <= 0 || carry_t2 <= 0) {
          plan->dp_mn2 = 0;
          plan->sk_mn_blocks2 = 0;
          plan->sk_iters_per_cta2 = 0;
          plan->split_k2 = 0;
        } else {
          ComputeDecodeStreamKSchedule(carry_t2 * (hidden_size / bn2), inter_size / bk2, pblocks2, plan->dp_mn2,
                                       plan->sk_mn_blocks2, plan->sk_iters_per_cta2, plan->split_k2, sk_mode2);
        }
      }
      for (int e = tid; e < num_experts; e += 256) {
        int32_t c = s_counts[e];
        if (c > 0) {
          int32_t n_tiles = (c + tile_m2 - 1) / tile_m2;
          int32_t p_base = s_offsets[e];
          int32_t t_base = s_tile_offsets[e];
          for (int32_t lt = 0; lt < n_tiles; ++lt) {
            int32_t t = t_base + lt;
            int32_t off = lt * tile_m2;
            int32_t rem = c - off;
            tile_expert2[t] = e;
            tile_pair_start2[t] = p_base + off;
            tile_pair_len2[t] = (rem < tile_m2) ? rem : tile_m2;
          }
        }
      }
    }

    for (int32_t i = tid; i < numel; i += 256) {
      int16_t pos = s_pos[i];
      if (pos >= 0) {
        const int32_t tok = i / eff_topk;
        const int32_t slot = i - tok * eff_topk;
        const bool is_shared = absorb_shared && (slot == topk);
        const int32_t routed_idx = tok * topk + slot;
        const int32_t raw_e =
            is_shared ? (num_experts - 1) : (use_gate_smem ? gate_e[routed_idx] : __ldg(&topk_ids[routed_idx]));
        int32_t e = raw_e - local_expert_start;
        int32_t p = s_offsets[e] + static_cast<int32_t>(pos);
        active_pair_tok_id[p] = tok;
        active_pair_expert_id[p] = e;
        active_pair_weight[p] =
            is_shared ? 1.0f : (use_gate_smem ? gate_w[routed_idx] : __ldg(&topk_weights[routed_idx]));
        if (tok_pair_idx != nullptr) tok_pair_idx[i] = p;
      } else {
        if (tok_pair_idx != nullptr) tok_pair_idx[i] = -1;
      }
    }
    return;
  }

  if constexpr (kCompact512) {
    int32_t my_e[4];
    int16_t my_pos[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int32_t i = tid + k * 256;
      if (i < numel) {
        const int32_t tok = i / eff_topk;
        const int32_t slot = i - tok * eff_topk;
        const bool is_shared = absorb_shared && (slot == topk);
        const int32_t routed_idx = tok * topk + slot;
        const int32_t raw_e =
            is_shared ? (num_experts - 1) : (use_gate_smem ? gate_e[routed_idx] : __ldg(&topk_ids[routed_idx]));
        const int32_t e = raw_e - local_expert_start;
        if (e >= 0 && e < num_experts) {
          my_e[k] = e;
          my_pos[k] = static_cast<int16_t>(atomicAdd(&s_counts[e], 1));
        } else {
          my_e[k] = -1;
          my_pos[k] = -1;
        }
      } else {
        my_e[k] = -1;
        my_pos[k] = -1;
      }
    }
    __syncthreads();
    int32_t total_active = 0;
    int32_t total_tiles = 0;
    if (num_experts <= 256) {
      const int32_t val_p = (tid < num_experts) ? s_counts[tid] : 0;
      const int32_t val_t = (val_p > 0) ? ((val_p + tile_m - 1) / tile_m) : 0;
      const int32_t inc_p = WarpScanInclusiveSum(val_p, lane);
      const int32_t inc_t = WarpScanInclusiveSum(val_t, lane);
      if (lane == 31) {
        s_warp_p[warp_id] = inc_p;
        s_warp_t[warp_id] = inc_t;
      }
      __syncthreads();
      if (warp_id == 0) {
        int32_t wp = (lane < 8) ? s_warp_p[lane] : 0;
        int32_t wt = (lane < 8) ? s_warp_t[lane] : 0;
        int32_t w_inc_p = WarpScanInclusiveSum(wp, lane);
        int32_t w_inc_t = WarpScanInclusiveSum(wt, lane);
        if (lane < 8) {
          s_warp_p[lane] = w_inc_p - wp;
          s_warp_t[lane] = w_inc_t - wt;
        }
        if (lane == 7) {
          s_chunk_p = w_inc_p;
          s_chunk_t = w_inc_t;
        }
      }
      __syncthreads();
      if (tid < num_experts) {
        s_offsets[tid] = s_warp_p[warp_id] + (inc_p - val_p);
        s_tile_offsets[tid] = s_warp_t[warp_id] + (inc_t - val_t);
      }
      total_active = s_chunk_p;
      total_tiles = s_chunk_t;
    } else {
      const int e0 = tid;
      const int e1 = tid + 256;
      const int32_t vp0 = s_counts[e0];
      const int32_t vt0 = (vp0 > 0) ? ((vp0 + tile_m - 1) / tile_m) : 0;
      const int32_t vp1 = (e1 < num_experts) ? s_counts[e1] : 0;
      const int32_t vt1 = (vp1 > 0) ? ((vp1 + tile_m - 1) / tile_m) : 0;

      const int32_t inc_p0 = WarpScanInclusiveSum(vp0, lane);
      const int32_t inc_t0 = WarpScanInclusiveSum(vt0, lane);
      const int32_t inc_p1 = WarpScanInclusiveSum(vp1, lane);
      const int32_t inc_t1 = WarpScanInclusiveSum(vt1, lane);
      if (lane == 31) {
        s_warp_p[warp_id] = inc_p0;
        s_warp_t[warp_id] = inc_t0;
        s_warp_p2[warp_id] = inc_p1;
        s_warp_t2[warp_id] = inc_t1;
      }
      __syncthreads();

      if (warp_id == 0) {
        const int32_t wp0 = (lane < 8) ? s_warp_p[lane] : 0;
        const int32_t wt0 = (lane < 8) ? s_warp_t[lane] : 0;
        const int32_t wp1 = (lane < 8) ? s_warp_p2[lane] : 0;
        const int32_t wt1 = (lane < 8) ? s_warp_t2[lane] : 0;
        const int32_t w_inc_p0 = WarpScanInclusiveSum(wp0, lane);
        const int32_t w_inc_t0 = WarpScanInclusiveSum(wt0, lane);
        const int32_t w_inc_p1 = WarpScanInclusiveSum(wp1, lane);
        const int32_t w_inc_t1 = WarpScanInclusiveSum(wt1, lane);
        const int32_t c0_tot_p = __shfl_sync(0xffffffff, w_inc_p0, 7);
        const int32_t c0_tot_t = __shfl_sync(0xffffffff, w_inc_t0, 7);
        if (lane < 8) {
          s_warp_p[lane] = w_inc_p0 - wp0;
          s_warp_t[lane] = w_inc_t0 - wt0;
          s_warp_p2[lane] = c0_tot_p + (w_inc_p1 - wp1);
          s_warp_t2[lane] = c0_tot_t + (w_inc_t1 - wt1);
        }
        if (lane == 7) {
          s_chunk_p = c0_tot_p + w_inc_p1;
          s_chunk_t = c0_tot_t + w_inc_t1;
        }
      }
      __syncthreads();

      s_offsets[e0] = s_warp_p[warp_id] + (inc_p0 - vp0);
      s_tile_offsets[e0] = s_warp_t[warp_id] + (inc_t0 - vt0);
      if (e1 < num_experts) {
        s_offsets[e1] = s_warp_p2[warp_id] + (inc_p1 - vp1);
        s_tile_offsets[e1] = s_warp_t2[warp_id] + (inc_t1 - vt1);
      }
      total_active = s_chunk_p;
      total_tiles = s_chunk_t;
    }

    if (tid == 0) {
      plan->num_active_pairs = total_active;
      plan->num_tiles = total_tiles;
      plan->tile_m = tile_m;
      if (total_active <= 0 || total_tiles <= 0) {
        plan->dp_mn1 = 0;
        plan->sk_mn_blocks1 = 0;
        plan->sk_iters_per_cta1 = 0;
        plan->split_k1 = 0;
      } else {
        ComputeDecodeStreamKSchedule(total_tiles * ((inter_size * 2) / bn1), hidden_size / bk1, pblocks1, plan->dp_mn1,
                                     plan->sk_mn_blocks1, plan->sk_iters_per_cta1, plan->split_k1, sk_mode1);
      }
    }

    for (int e = tid; e < num_experts; e += 256) {
      int32_t c = s_counts[e];
      if (c > 0) {
        int32_t n_tiles = (c + tile_m - 1) / tile_m;
        int32_t p_base = s_offsets[e];
        int32_t t_base = s_tile_offsets[e];
        for (int32_t lt = 0; lt < n_tiles; ++lt) {
          int32_t t = t_base + lt;
          int32_t off = lt * tile_m;
          int32_t rem = c - off;
          tile_expert[t] = e;
          tile_pair_start[t] = p_base + off;
          tile_pair_len[t] = (rem < tile_m) ? rem : tile_m;
        }
      }
    }

    if (tile_m2 == tile_m) {
      if (tid == 32) {
        plan->num_tiles2 = total_tiles;
        plan->tile_m2 = tile_m;
        if (total_active <= 0 || total_tiles <= 0) {
          plan->dp_mn2 = 0;
          plan->sk_mn_blocks2 = 0;
          plan->sk_iters_per_cta2 = 0;
          plan->split_k2 = 0;
        } else {
          ComputeDecodeStreamKSchedule(total_tiles * (hidden_size / bn2), inter_size / bk2, pblocks2, plan->dp_mn2,
                                       plan->sk_mn_blocks2, plan->sk_iters_per_cta2, plan->split_k2, sk_mode2);
        }
      }
    } else {
      __syncthreads();
      int32_t total_tiles2 = 0;
      if (num_experts <= 256) {
        const int32_t vp = (tid < num_experts) ? s_counts[tid] : 0;
        const int32_t vt2 = (vp > 0) ? ((vp + tile_m2 - 1) / tile_m2) : 0;
        const int32_t inc_t2 = WarpScanInclusiveSum(vt2, lane);
        if (lane == 31) s_warp_t[warp_id] = inc_t2;
        __syncthreads();
        if (warp_id == 0) {
          int32_t wt = (lane < 8) ? s_warp_t[lane] : 0;
          int32_t w_inc = WarpScanInclusiveSum(wt, lane);
          if (lane < 8) s_warp_t[lane] = w_inc - wt;
          if (lane == 7) s_chunk_t = w_inc;
        }
        __syncthreads();
        if (tid < num_experts) s_tile_offsets[tid] = s_warp_t[warp_id] + (inc_t2 - vt2);
        total_tiles2 = s_chunk_t;
      } else {
        const int e0 = tid;
        const int e1 = tid + 256;
        const int32_t vp0 = s_counts[e0];
        const int32_t vt0 = (vp0 > 0) ? ((vp0 + tile_m2 - 1) / tile_m2) : 0;
        const int32_t vp1 = (e1 < num_experts) ? s_counts[e1] : 0;
        const int32_t vt1 = (vp1 > 0) ? ((vp1 + tile_m2 - 1) / tile_m2) : 0;
        const int32_t inc_t0 = WarpScanInclusiveSum(vt0, lane);
        const int32_t inc_t1 = WarpScanInclusiveSum(vt1, lane);
        if (lane == 31) {
          s_warp_t[warp_id] = inc_t0;
          s_warp_t2[warp_id] = inc_t1;
        }
        __syncthreads();
        if (warp_id == 0) {
          const int32_t wt0 = (lane < 8) ? s_warp_t[lane] : 0;
          const int32_t wt1 = (lane < 8) ? s_warp_t2[lane] : 0;
          const int32_t w_inc0 = WarpScanInclusiveSum(wt0, lane);
          const int32_t w_inc1 = WarpScanInclusiveSum(wt1, lane);
          const int32_t c0_tot = __shfl_sync(0xffffffff, w_inc0, 7);
          if (lane < 8) {
            s_warp_t[lane] = w_inc0 - wt0;
            s_warp_t2[lane] = c0_tot + (w_inc1 - wt1);
          }
          if (lane == 7) s_chunk_t = c0_tot + w_inc1;
        }
        __syncthreads();
        s_tile_offsets[e0] = s_warp_t[warp_id] + (inc_t0 - vt0);
        if (e1 < num_experts) s_tile_offsets[e1] = s_warp_t2[warp_id] + (inc_t1 - vt1);
        total_tiles2 = s_chunk_t;
      }
      if (tid == 32) {
        plan->num_tiles2 = total_tiles2;
        plan->tile_m2 = tile_m2;
        if (total_active <= 0 || total_tiles2 <= 0) {
          plan->dp_mn2 = 0;
          plan->sk_mn_blocks2 = 0;
          plan->sk_iters_per_cta2 = 0;
          plan->split_k2 = 0;
        } else {
          ComputeDecodeStreamKSchedule(total_tiles2 * (hidden_size / bn2), inter_size / bk2, pblocks2, plan->dp_mn2,
                                       plan->sk_mn_blocks2, plan->sk_iters_per_cta2, plan->split_k2, sk_mode2);
        }
      }
      for (int e = tid; e < num_experts; e += 256) {
        int32_t c = s_counts[e];
        if (c > 0) {
          int32_t n_tiles = (c + tile_m2 - 1) / tile_m2;
          int32_t p_base = s_offsets[e];
          int32_t t_base = s_tile_offsets[e];
          for (int32_t lt = 0; lt < n_tiles; ++lt) {
            int32_t t = t_base + lt;
            int32_t off = lt * tile_m2;
            int32_t rem = c - off;
            tile_expert2[t] = e;
            tile_pair_start2[t] = p_base + off;
            tile_pair_len2[t] = (rem < tile_m2) ? rem : tile_m2;
          }
        }
      }
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int32_t i = tid + k * 256;
      if (my_pos[k] >= 0) {
        const int32_t e = my_e[k];
        const int32_t p = s_offsets[e] + static_cast<int32_t>(my_pos[k]);
        const int32_t tok = i / eff_topk;
        const int32_t slot = i - tok * eff_topk;
        const bool is_shared = absorb_shared && (slot == topk);
        const int32_t routed_idx = tok * topk + slot;
        active_pair_tok_id[p] = tok;
        active_pair_expert_id[p] = e;
        active_pair_weight[p] =
            is_shared ? 1.0f : (use_gate_smem ? gate_w[routed_idx] : __ldg(&topk_weights[routed_idx]));
        if (tok_pair_idx != nullptr) tok_pair_idx[i] = p;
      } else if (i < numel) {
        if (tok_pair_idx != nullptr) tok_pair_idx[i] = -1;
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void QuantizeTokenRow512(const T* __restrict__ src_row, T* __restrict__ out_row,
                                                    uint8_t* __restrict__ dst_row, float* __restrict__ act1_scale_m,
                                                    int32_t hidden_size, float* __restrict__ s_warp_max, int tid,
                                                    int warp_id, int lane, bool skip_output_init, const T* shared_row) {
  const int32_t vec_elems = hidden_size / 8;
  uint4 c0 = make_uint4(0, 0, 0, 0);
  uint4 c1 = make_uint4(0, 0, 0, 0);
  float local_max = 0.0f;

  if constexpr (sizeof(T) == 2) {
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_row);
    const uint4* shared_u4 = reinterpret_cast<const uint4*>(shared_row);
    const uint4 z = make_uint4(0, 0, 0, 0);
    if (tid < vec_elems) {
      c0 = __ldg(&src_u4[tid]);
      if (!skip_output_init) out_u4[tid] = shared_u4 != nullptr ? __ldg(&shared_u4[tid]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c0));
    }
    if (tid + 512 < vec_elems) {
      c1 = __ldg(&src_u4[tid + 512]);
      if (!skip_output_init) out_u4[tid + 512] = shared_u4 != nullptr ? __ldg(&shared_u4[tid + 512]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(c1));
    }
    for (int vi = tid + 1024; vi < vec_elems; vi += 512) {
      uint4 v = __ldg(&src_u4[vi]);
      if (!skip_output_init) out_u4[vi] = shared_u4 != nullptr ? __ldg(&shared_u4[vi]) : z;
      local_max = fmaxf(local_max, LocalMaxU4<T>(v));
    }
  } else {
    for (int32_t col = tid * 8; col < hidden_size; col += 512 * 8) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float fv = ToFloat(src_row[col + k]);
        if (!skip_output_init) out_row[col + k] = shared_row != nullptr ? shared_row[col + k] : T(0);
        local_max = fmaxf(local_max, fabsf(fv));
      }
    }
  }

  local_max = WarpReduceMax(local_max);
  if (lane == 0) s_warp_max[warp_id] = local_max;
  __syncthreads();

  float block_max = 1e-30f;
#pragma unroll
  for (int w = 0; w < 16; ++w) {
    block_max = fmaxf(block_max, s_warp_max[w]);
  }
  const float scale = block_max / 448.0f;
  const float inv_scale = 1.0f / scale;
  if (tid == 0) {
    *act1_scale_m = scale;
  }

  if constexpr (sizeof(T) == 2) {
    uint2* dst_u2 = reinterpret_cast<uint2*>(dst_row);
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    if (tid < vec_elems) dst_u2[tid] = QuantizeU4ToFp8x8<T>(c0, inv_scale);
    if (tid + 512 < vec_elems) dst_u2[tid + 512] = QuantizeU4ToFp8x8<T>(c1, inv_scale);
    for (int vi = tid + 1024; vi < vec_elems; vi += 512) {
      dst_u2[vi] = QuantizeU4ToFp8x8<T>(__ldg(&src_u4[vi]), inv_scale);
    }
  } else {
    for (int32_t col = tid * 4; col < hidden_size; col += 512 * 4) {
      uint16_t h0 = Float2ToFp8x2(ToFloat(src_row[col + 0]) * inv_scale, ToFloat(src_row[col + 1]) * inv_scale);
      uint16_t h1 = Float2ToFp8x2(ToFloat(src_row[col + 2]) * inv_scale, ToFloat(src_row[col + 3]) * inv_scale);
      *reinterpret_cast<uint32_t*>(dst_row + col) = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }
  }
}

// ===========================================================================
// Kernel 1a: Concurrent Warp-0 Vectorized Gate + Warps-1..7 Quant1 (+ extra CTAs zero workspace).
// ===========================================================================
template <typename T, bool kSkipOutputInit>
__global__ void __launch_bounds__(256)
    DecodeFastGateQuantZeroKernel(const T* __restrict__ hidden_states, T* __restrict__ output, const T* shared_output,
                                  const void* __restrict__ gating_output, bool gating_is_fp32,
                                  const float* __restrict__ e_score_bias, bool renormalize, float routed_scaling_factor,
                                  uint8_t* __restrict__ act1_fp8, float* __restrict__ act1_scale,
                                  void* __restrict__ partials_base, int32_t* __restrict__ scratch_topk_ids,
                                  float* __restrict__ scratch_topk_weights, int32_t total_tokens, int32_t hidden_size,
                                  int32_t num_global_experts, int32_t topk, size_t zero_vec4) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  __shared__ float s_warp_max[7];

  if (static_cast<int32_t>(blockIdx.x) < total_tokens) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    if (warp_id == 0) {
      if (num_global_experts == 384 && !gating_is_fp32 && sizeof(T) == 2 &&
          ((reinterpret_cast<uintptr_t>(gating_output) & 15u) == 0)) {
        FusedGateWarp384Vec<T>(gating_output, e_score_bias, renormalize, routed_scaling_factor, m, topk,
                               scratch_topk_ids, scratch_topk_weights, lane);
      } else if (num_global_experts <= 384) {
        FusedGateWarp<T, 12>(gating_output, gating_is_fp32, e_score_bias, renormalize, routed_scaling_factor, m,
                             num_global_experts, topk, scratch_topk_ids, scratch_topk_weights, lane);
      } else {
        FusedGateWarp<T, 16>(gating_output, gating_is_fp32, e_score_bias, renormalize, routed_scaling_factor, m,
                             num_global_experts, topk, scratch_topk_ids, scratch_topk_weights, lane);
      }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
      // PDL only permits the next grid to start independent work. Its dependency
      // wait still blocks until this entire grid completes, including the stores
      // by quantization warps 1..7 below; the trigger is not a memory publication.
      cudaTriggerProgrammaticLaunchCompletion();
#endif
      return;
    }
    QuantizeTokenRow224<T>(hidden_states + static_cast<size_t>(m) * hidden_size,
                           output + static_cast<size_t>(m) * hidden_size,
                           act1_fp8 + static_cast<size_t>(m) * hidden_size, &act1_scale[m], hidden_size, s_warp_max,
                           tid - 32, warp_id - 1, lane, kSkipOutputInit,
                           shared_output != nullptr ? shared_output + static_cast<size_t>(m) * hidden_size : nullptr);
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const int32_t worker_idx = static_cast<int32_t>(blockIdx.x) - total_tokens;
  const int32_t num_workers = static_cast<int32_t>(gridDim.x) - total_tokens;
  float4* partials_v4 = reinterpret_cast<float4*>(partials_base);
  const float4 fzero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const size_t stride = static_cast<size_t>(num_workers) * 256;
  // Workspace may still be in use by the preceding grid.
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  for (size_t idx = static_cast<size_t>(worker_idx) * 256 + tid; idx < zero_vec4; idx += stride) {
    partials_v4[idx] = fzero4;
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ===========================================================================
// Kernel 1b (single-launch 512T: CTA 0 runs optional FusedGate into SMEM + BuildPlan512;
//            CTAs 1..grid-1 concurrently run Quantize512 + workspace zeroing)
// ===========================================================================
template <typename T, bool kHasGate, bool kSkipOutputInit>
__global__ void __launch_bounds__(512)
    DecodeSinglePrep512Kernel(const T* __restrict__ hidden_states, T* __restrict__ output, const T* shared_output,
                              const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
                              const void* __restrict__ gating_output, bool gating_is_fp32,
                              const float* __restrict__ e_score_bias, bool renormalize, float routed_scaling_factor,
                              uint8_t* __restrict__ act1_fp8, float* __restrict__ act1_scale,
                              void* __restrict__ partials_base, DecodeMoePlan* __restrict__ plan,
                              int32_t* __restrict__ active_pair_tok_id, int32_t* __restrict__ active_pair_expert_id,
                              float* __restrict__ active_pair_weight, int32_t* __restrict__ tile_expert,
                              int32_t* __restrict__ tile_pair_start, int32_t* __restrict__ tile_pair_len,
                              int32_t* __restrict__ tile_expert2, int32_t* __restrict__ tile_pair_start2,
                              int32_t* __restrict__ tile_pair_len2, int32_t* __restrict__ tok_pair_idx,
                              int32_t total_tokens, int32_t hidden_size, int32_t inter_size, int32_t num_experts,
                              int32_t topk, bool absorb_shared, int32_t ep_size, int32_t local_expert_start,
                              int32_t tile_m, int32_t tile_m2, int32_t bn1, int32_t bk1, int32_t pblocks1, int32_t bn2,
                              int32_t bk2, int32_t pblocks2, int32_t sk_mode1, int32_t sk_mode2, size_t zero_vec4) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (blockIdx.x == 0) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_offsets[512];
    __shared__ int32_t s_tile_offsets[512];
    __shared__ int32_t s_warp_p[16];
    __shared__ int32_t s_warp_t[16];
    __shared__ int32_t s_tot_p;
    __shared__ int32_t s_tot_t;
    s_counts[tid] = 0;

    const int32_t routed_experts = absorb_shared ? (num_experts - 1) : num_experts;
    int32_t* gate_e_ptr = nullptr;
    float* gate_w_ptr = nullptr;
    if constexpr (kHasGate) {
      __shared__ int32_t s_gate_e[1024];
      __shared__ float s_gate_w[1024];
      const int32_t num_global_experts = routed_experts * max(1, ep_size);
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
      cudaGridDependencySynchronize();
#endif
      if (num_global_experts == 384 && !gating_is_fp32 && sizeof(T) == 2 &&
          ((reinterpret_cast<uintptr_t>(gating_output) & 15u) == 0)) {
        for (int32_t m = warp_id; m < total_tokens; m += 16) {
          FusedGateWarp384Vec<T>(gating_output, e_score_bias, renormalize, routed_scaling_factor, m, topk, s_gate_e,
                                 s_gate_w, lane);
        }
      } else if (num_global_experts <= 384) {
        for (int32_t m = warp_id; m < total_tokens; m += 16) {
          FusedGateWarp<T, 12>(gating_output, gating_is_fp32, e_score_bias, renormalize, routed_scaling_factor, m,
                               num_global_experts, topk, s_gate_e, s_gate_w, lane);
        }
      } else {
        for (int32_t m = warp_id; m < total_tokens; m += 16) {
          FusedGateWarp<T, 16>(gating_output, gating_is_fp32, e_score_bias, renormalize, routed_scaling_factor, m,
                               num_global_experts, topk, s_gate_e, s_gate_w, lane);
        }
      }
      gate_e_ptr = s_gate_e;
      gate_w_ptr = s_gate_w;
    }
    __syncthreads();

    const int32_t eff_topk = absorb_shared ? (topk + 1) : topk;
    const int32_t numel = total_tokens * eff_topk;
    int32_t my_e[2];
    int16_t my_pos[2];
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    if constexpr (!kHasGate) cudaGridDependencySynchronize();
#endif
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int32_t i = tid + k * 512;
      if (i < numel) {
        const int32_t tok = i / eff_topk;
        const int32_t slot = i - tok * eff_topk;
        const bool is_shared = absorb_shared && (slot == topk);
        const int32_t routed_idx = tok * topk + slot;
        const int32_t e =
            is_shared ? routed_experts
                      : ((kHasGate ? gate_e_ptr[routed_idx] : __ldg(&topk_ids[routed_idx])) - local_expert_start);
        if (e >= 0 && e < num_experts) {
          my_e[k] = e;
          my_pos[k] = static_cast<int16_t>(atomicAdd(&s_counts[e], 1));
        } else {
          my_e[k] = -1;
          my_pos[k] = -1;
        }
      } else {
        my_e[k] = -1;
        my_pos[k] = -1;
      }
    }
    __syncthreads();

    const int32_t val_p = (tid < num_experts) ? s_counts[tid] : 0;
    const int32_t val_t = (val_p > 0) ? ((val_p + tile_m - 1) / tile_m) : 0;
    const int32_t inc_p = WarpScanInclusiveSum(val_p, lane);
    const int32_t inc_t = WarpScanInclusiveSum(val_t, lane);
    if (lane == 31) {
      s_warp_p[warp_id] = inc_p;
      s_warp_t[warp_id] = inc_t;
    }
    __syncthreads();

    if (warp_id == 0) {
      const int32_t wp = (lane < 16) ? s_warp_p[lane] : 0;
      const int32_t wt = (lane < 16) ? s_warp_t[lane] : 0;
      const int32_t w_inc_p = WarpScanInclusiveSum(wp, lane);
      const int32_t w_inc_t = WarpScanInclusiveSum(wt, lane);
      if (lane < 16) {
        s_warp_p[lane] = w_inc_p - wp;
        s_warp_t[lane] = w_inc_t - wt;
      }
      if (lane == 15) {
        s_tot_p = w_inc_p;
        s_tot_t = w_inc_t;
      }
    }
    __syncthreads();

    if (tid < num_experts) {
      s_offsets[tid] = s_warp_p[warp_id] + (inc_p - val_p);
      s_tile_offsets[tid] = s_warp_t[warp_id] + (inc_t - val_t);
    }
    const int32_t total_active = s_tot_p;
    const int32_t total_tiles = s_tot_t;

    if (tid == 0) {
      plan->num_active_pairs = total_active;
      plan->num_tiles = total_tiles;
      plan->tile_m = tile_m;
      if (total_active <= 0 || total_tiles <= 0) {
        plan->dp_mn1 = 0;
        plan->sk_mn_blocks1 = 0;
        plan->sk_iters_per_cta1 = 0;
        plan->split_k1 = 0;
      } else {
        ComputeDecodeStreamKSchedule(total_tiles * ((inter_size * 2) / bn1), hidden_size / bk1, pblocks1, plan->dp_mn1,
                                     plan->sk_mn_blocks1, plan->sk_iters_per_cta1, plan->split_k1, sk_mode1);
      }
    }

    if (tid < num_experts) {
      const int32_t c = s_counts[tid];
      if (c > 0) {
        const int32_t n_tiles = (c + tile_m - 1) / tile_m;
        const int32_t p_base = s_offsets[tid];
        const int32_t t_base = s_tile_offsets[tid];
        for (int32_t lt = 0; lt < n_tiles; ++lt) {
          const int32_t t = t_base + lt;
          const int32_t off = lt * tile_m;
          const int32_t rem = c - off;
          tile_expert[t] = tid;
          tile_pair_start[t] = p_base + off;
          tile_pair_len[t] = (rem < tile_m) ? rem : tile_m;
        }
      }
    }

    if (tile_m2 == tile_m) {
      if (tid == 32) {
        plan->num_tiles2 = total_tiles;
        plan->tile_m2 = tile_m;
        if (total_active <= 0 || total_tiles <= 0) {
          plan->dp_mn2 = 0;
          plan->sk_mn_blocks2 = 0;
          plan->sk_iters_per_cta2 = 0;
          plan->split_k2 = 0;
        } else {
          ComputeDecodeStreamKSchedule(total_tiles * (hidden_size / bn2), inter_size / bk2, pblocks2, plan->dp_mn2,
                                       plan->sk_mn_blocks2, plan->sk_iters_per_cta2, plan->split_k2, sk_mode2);
        }
      }
    } else {
      __syncthreads();
      const int32_t val_t2 = (val_p > 0) ? ((val_p + tile_m2 - 1) / tile_m2) : 0;
      const int32_t inc_t2 = WarpScanInclusiveSum(val_t2, lane);
      if (lane == 31) s_warp_t[warp_id] = inc_t2;
      __syncthreads();
      if (warp_id == 0) {
        const int32_t wt = (lane < 16) ? s_warp_t[lane] : 0;
        const int32_t w_inc = WarpScanInclusiveSum(wt, lane);
        if (lane < 16) s_warp_t[lane] = w_inc - wt;
        if (lane == 15) s_tot_t = w_inc;
      }
      __syncthreads();
      if (tid < num_experts) s_tile_offsets[tid] = s_warp_t[warp_id] + (inc_t2 - val_t2);
      const int32_t total_tiles2 = s_tot_t;
      if (tid == 32) {
        plan->num_tiles2 = total_tiles2;
        plan->tile_m2 = tile_m2;
        if (total_active <= 0 || total_tiles2 <= 0) {
          plan->dp_mn2 = 0;
          plan->sk_mn_blocks2 = 0;
          plan->sk_iters_per_cta2 = 0;
          plan->split_k2 = 0;
        } else {
          ComputeDecodeStreamKSchedule(total_tiles2 * (hidden_size / bn2), inter_size / bk2, pblocks2, plan->dp_mn2,
                                       plan->sk_mn_blocks2, plan->sk_iters_per_cta2, plan->split_k2, sk_mode2);
        }
      }
      if (tid < num_experts) {
        const int32_t c = s_counts[tid];
        if (c > 0) {
          const int32_t n_tiles = (c + tile_m2 - 1) / tile_m2;
          const int32_t p_base = s_offsets[tid];
          const int32_t t_base = s_tile_offsets[tid];
          for (int32_t lt = 0; lt < n_tiles; ++lt) {
            const int32_t t = t_base + lt;
            const int32_t off = lt * tile_m2;
            const int32_t rem = c - off;
            tile_expert2[t] = tid;
            tile_pair_start2[t] = p_base + off;
            tile_pair_len2[t] = (rem < tile_m2) ? rem : tile_m2;
          }
        }
      }
    }

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int32_t i = tid + k * 512;
      if (my_pos[k] >= 0) {
        const int32_t e = my_e[k];
        const int32_t p = s_offsets[e] + static_cast<int32_t>(my_pos[k]);
        const int32_t tok = i / eff_topk;
        const int32_t slot = i - tok * eff_topk;
        const bool is_shared = absorb_shared && (slot == topk);
        const int32_t routed_idx = tok * topk + slot;
        active_pair_tok_id[p] = tok;
        active_pair_expert_id[p] = e;
        active_pair_weight[p] =
            is_shared ? 1.0f : (kHasGate ? gate_w_ptr[routed_idx] : __ldg(&topk_weights[routed_idx]));
        if (tok_pair_idx != nullptr) tok_pair_idx[i] = p;
      } else if (i < numel) {
        if (tok_pair_idx != nullptr) tok_pair_idx[i] = -1;
      }
    }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    // The next kernel's dependency wait covers the whole prep grid, including
    // other threads' metadata stores and the other CTAs' quantization/zeroing.
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  __shared__ float s_warp_max[16];
  const int32_t worker_idx = static_cast<int32_t>(blockIdx.x) - 1;
  const int32_t num_workers = static_cast<int32_t>(gridDim.x) - 1;
  float4* partials_v4 = reinterpret_cast<float4*>(partials_base);
  const float4 fzero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const size_t stride = static_cast<size_t>(num_workers) * 512;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  for (int32_t m = worker_idx; m < total_tokens; m += num_workers) {
    QuantizeTokenRow512<T>(
        hidden_states + static_cast<size_t>(m) * hidden_size, output + static_cast<size_t>(m) * hidden_size,
        act1_fp8 + static_cast<size_t>(m) * hidden_size, &act1_scale[m], hidden_size, s_warp_max, tid, warp_id, lane,
        kSkipOutputInit, shared_output != nullptr ? shared_output + static_cast<size_t>(m) * hidden_size : nullptr);
  }

  for (size_t idx = static_cast<size_t>(worker_idx) * 512 + tid; idx < zero_vec4; idx += stride) {
    partials_v4[idx] = fzero4;
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <bool kCompact512>
__global__ void __launch_bounds__(256)
    DecodeFastPrepKernel(const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
                         DecodeMoePlan* __restrict__ plan, int32_t* __restrict__ active_pair_tok_id,
                         int32_t* __restrict__ active_pair_expert_id, float* __restrict__ active_pair_weight,
                         int32_t* __restrict__ tile_expert, int32_t* __restrict__ tile_pair_start,
                         int32_t* __restrict__ tile_pair_len, int32_t* __restrict__ tile_expert2,
                         int32_t* __restrict__ tile_pair_start2, int32_t* __restrict__ tile_pair_len2,
                         int32_t* __restrict__ tok_pair_idx, int32_t total_tokens, int32_t hidden_size,
                         int32_t inter_size, int32_t num_experts, int32_t topk, bool absorb_shared,
                         int32_t local_expert_start, int32_t tile_m, int32_t tile_m2, int32_t bn1, int32_t bk1,
                         int32_t pblocks1, int32_t bn2, int32_t bk2, int32_t pblocks2, int32_t sk_mode1,
                         int32_t sk_mode2) {
  const int tid = threadIdx.x;
  BuildDecodePlan256<kCompact512, true>(
      topk_ids, topk_weights, false, nullptr, nullptr, plan, active_pair_tok_id, active_pair_expert_id,
      active_pair_weight, tile_expert, tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2,
      tok_pair_idx, total_tokens, hidden_size, inter_size, num_experts, topk, absorb_shared, local_expert_start, tile_m,
      tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2, sk_mode1, sk_mode2, tid, tid >> 5, tid & 31);
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int kChunks>
__global__ void __launch_bounds__(512)
    DecodeFastPrep512Kernel(const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
                            DecodeMoePlan* __restrict__ plan, int32_t* __restrict__ active_pair_tok_id,
                            int32_t* __restrict__ active_pair_expert_id, float* __restrict__ active_pair_weight,
                            int32_t* __restrict__ tile_expert, int32_t* __restrict__ tile_pair_start,
                            int32_t* __restrict__ tile_pair_len, int32_t* __restrict__ tile_expert2,
                            int32_t* __restrict__ tile_pair_start2, int32_t* __restrict__ tile_pair_len2,
                            int32_t* __restrict__ tok_pair_idx, int32_t total_tokens, int32_t hidden_size,
                            int32_t inter_size, int32_t num_experts, int32_t topk, bool absorb_shared,
                            int32_t local_expert_start, int32_t tile_m, int32_t tile_m2, int32_t bn1, int32_t bk1,
                            int32_t pblocks1, int32_t bn2, int32_t bk2, int32_t pblocks2, int32_t sk_mode1,
                            int32_t sk_mode2) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  __shared__ int32_t s_counts[512];
  __shared__ int32_t s_offsets[512];
  __shared__ int32_t s_tile_offsets[512];
  __shared__ int32_t s_warp_p[16];
  __shared__ int32_t s_warp_t[16];
  __shared__ int32_t s_tot_p;
  __shared__ int32_t s_tot_t;
  s_counts[tid] = 0;
  __syncthreads();

  const int32_t routed_experts = absorb_shared ? (num_experts - 1) : num_experts;
  const int32_t eff_topk = absorb_shared ? (topk + 1) : topk;
  const int32_t numel = total_tokens * eff_topk;
  int32_t my_e[kChunks];
  int16_t my_pos[kChunks];
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
#pragma unroll
  for (int k = 0; k < kChunks; ++k) {
    const int32_t i = tid + k * 512;
    if (i < numel) {
      const int32_t tok = i / eff_topk;
      const int32_t slot = i - tok * eff_topk;
      const bool is_shared = absorb_shared && (slot == topk);
      const int32_t e = is_shared ? routed_experts : (__ldg(&topk_ids[tok * topk + slot]) - local_expert_start);
      if (e >= 0 && e < num_experts) {
        my_e[k] = e;
        my_pos[k] = static_cast<int16_t>(atomicAdd(&s_counts[e], 1));
      } else {
        my_e[k] = -1;
        my_pos[k] = -1;
      }
    } else {
      my_e[k] = -1;
      my_pos[k] = -1;
    }
  }
  __syncthreads();

  const int32_t val_p = (tid < num_experts) ? s_counts[tid] : 0;
  const int32_t val_t = (val_p > 0) ? ((val_p + tile_m - 1) / tile_m) : 0;
  const int32_t inc_p = WarpScanInclusiveSum(val_p, lane);
  const int32_t inc_t = WarpScanInclusiveSum(val_t, lane);
  if (lane == 31) {
    s_warp_p[warp_id] = inc_p;
    s_warp_t[warp_id] = inc_t;
  }
  __syncthreads();

  if (warp_id == 0) {
    const int32_t wp = (lane < 16) ? s_warp_p[lane] : 0;
    const int32_t wt = (lane < 16) ? s_warp_t[lane] : 0;
    const int32_t w_inc_p = WarpScanInclusiveSum(wp, lane);
    const int32_t w_inc_t = WarpScanInclusiveSum(wt, lane);
    if (lane < 16) {
      s_warp_p[lane] = w_inc_p - wp;
      s_warp_t[lane] = w_inc_t - wt;
    }
    if (lane == 15) {
      s_tot_p = w_inc_p;
      s_tot_t = w_inc_t;
    }
  }
  __syncthreads();

  if (tid < num_experts) {
    s_offsets[tid] = s_warp_p[warp_id] + (inc_p - val_p);
    s_tile_offsets[tid] = s_warp_t[warp_id] + (inc_t - val_t);
  }
  const int32_t total_active = s_tot_p;
  const int32_t total_tiles = s_tot_t;

  if (tid == 0) {
    plan->num_active_pairs = total_active;
    plan->num_tiles = total_tiles;
    plan->tile_m = tile_m;
    if (total_active <= 0 || total_tiles <= 0) {
      plan->dp_mn1 = 0;
      plan->sk_mn_blocks1 = 0;
      plan->sk_iters_per_cta1 = 0;
      plan->split_k1 = 0;
    } else {
      ComputeDecodeStreamKSchedule(total_tiles * ((inter_size * 2) / bn1), hidden_size / bk1, pblocks1, plan->dp_mn1,
                                   plan->sk_mn_blocks1, plan->sk_iters_per_cta1, plan->split_k1, sk_mode1);
    }
  }

  if (tid < num_experts) {
    const int32_t c = s_counts[tid];
    if (c > 0) {
      const int32_t n_tiles = (c + tile_m - 1) / tile_m;
      const int32_t p_base = s_offsets[tid];
      const int32_t t_base = s_tile_offsets[tid];
      for (int32_t lt = 0; lt < n_tiles; ++lt) {
        const int32_t t = t_base + lt;
        const int32_t off = lt * tile_m;
        const int32_t rem = c - off;
        tile_expert[t] = tid;
        tile_pair_start[t] = p_base + off;
        tile_pair_len[t] = (rem < tile_m) ? rem : tile_m;
      }
    }
  }

  if (tile_m2 == tile_m) {
    if (tid == 32) {
      plan->num_tiles2 = total_tiles;
      plan->tile_m2 = tile_m;
      if (total_active <= 0 || total_tiles <= 0) {
        plan->dp_mn2 = 0;
        plan->sk_mn_blocks2 = 0;
        plan->sk_iters_per_cta2 = 0;
        plan->split_k2 = 0;
      } else {
        ComputeDecodeStreamKSchedule(total_tiles * (hidden_size / bn2), inter_size / bk2, pblocks2, plan->dp_mn2,
                                     plan->sk_mn_blocks2, plan->sk_iters_per_cta2, plan->split_k2, sk_mode2);
      }
    }
  } else {
    __syncthreads();
    const int32_t val_t2 = (val_p > 0) ? ((val_p + tile_m2 - 1) / tile_m2) : 0;
    const int32_t inc_t2 = WarpScanInclusiveSum(val_t2, lane);
    if (lane == 31) s_warp_t[warp_id] = inc_t2;
    __syncthreads();
    if (warp_id == 0) {
      const int32_t wt = (lane < 16) ? s_warp_t[lane] : 0;
      const int32_t w_inc = WarpScanInclusiveSum(wt, lane);
      if (lane < 16) s_warp_t[lane] = w_inc - wt;
      if (lane == 15) s_tot_t = w_inc;
    }
    __syncthreads();
    if (tid < num_experts) s_tile_offsets[tid] = s_warp_t[warp_id] + (inc_t2 - val_t2);
    const int32_t total_tiles2 = s_tot_t;
    if (tid == 32) {
      plan->num_tiles2 = total_tiles2;
      plan->tile_m2 = tile_m2;
      if (total_active <= 0 || total_tiles2 <= 0) {
        plan->dp_mn2 = 0;
        plan->sk_mn_blocks2 = 0;
        plan->sk_iters_per_cta2 = 0;
        plan->split_k2 = 0;
      } else {
        ComputeDecodeStreamKSchedule(total_tiles2 * (hidden_size / bn2), inter_size / bk2, pblocks2, plan->dp_mn2,
                                     plan->sk_mn_blocks2, plan->sk_iters_per_cta2, plan->split_k2, sk_mode2);
      }
    }
    if (tid < num_experts) {
      const int32_t c = s_counts[tid];
      if (c > 0) {
        const int32_t n_tiles = (c + tile_m2 - 1) / tile_m2;
        const int32_t p_base = s_offsets[tid];
        const int32_t t_base = s_tile_offsets[tid];
        for (int32_t lt = 0; lt < n_tiles; ++lt) {
          const int32_t t = t_base + lt;
          const int32_t off = lt * tile_m2;
          const int32_t rem = c - off;
          tile_expert2[t] = tid;
          tile_pair_start2[t] = p_base + off;
          tile_pair_len2[t] = (rem < tile_m2) ? rem : tile_m2;
        }
      }
    }
  }

#pragma unroll
  for (int k = 0; k < kChunks; ++k) {
    const int32_t i = tid + k * 512;
    if (my_pos[k] >= 0) {
      const int32_t e = my_e[k];
      const int32_t p = s_offsets[e] + static_cast<int32_t>(my_pos[k]);
      const int32_t tok = i / eff_topk;
      const int32_t slot = i - tok * eff_topk;
      const bool is_shared = absorb_shared && (slot == topk);
      active_pair_tok_id[p] = tok;
      active_pair_expert_id[p] = e;
      active_pair_weight[p] = is_shared ? 1.0f : __ldg(&topk_weights[tok * topk + slot]);
      if (tok_pair_idx != nullptr) tok_pair_idx[i] = p;
    } else if (i < numel) {
      if (tok_pair_idx != nullptr) tok_pair_idx[i] = -1;
    }
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ===========================================================================
// Kernel 1: DecodePrepQuant1Kernel (256T fallback for large batches / E>512)
// ===========================================================================
template <typename T, bool kHasGate, bool kCompact512>
__global__ void __launch_bounds__(256) DecodePrepQuant1Kernel(
    const T* __restrict__ hidden_states, T* __restrict__ output, const T* shared_output,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    const void* __restrict__ gating_output, bool gating_is_fp32, const float* __restrict__ e_score_bias,
    bool renormalize, float routed_scaling_factor, uint8_t* __restrict__ act1_fp8, float* __restrict__ act1_scale,
    void* __restrict__ partials_base, DecodeMoePlan* __restrict__ plan, int32_t* __restrict__ active_pair_tok_id,
    int32_t* __restrict__ active_pair_expert_id, float* __restrict__ active_pair_weight,
    int32_t* __restrict__ tile_expert, int32_t* __restrict__ tile_pair_start, int32_t* __restrict__ tile_pair_len,
    int32_t* __restrict__ tile_expert2, int32_t* __restrict__ tile_pair_start2, int32_t* __restrict__ tile_pair_len2,
    int32_t* __restrict__ tok_pair_idx, int32_t total_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t num_experts, int32_t topk, bool absorb_shared, int32_t ep_size, int32_t local_expert_start, int32_t tile_m,
    int32_t tile_m2, int32_t bn1, int32_t bk1, int32_t pblocks1, int32_t bn2, int32_t bk2, int32_t pblocks2,
    int32_t sk_mode1, int32_t sk_mode2, size_t zero_vec4, bool skip_output_init) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;

  if (blockIdx.x == 0) {
    int32_t* gate_e_ptr = nullptr;
    float* gate_w_ptr = nullptr;
    if constexpr (kHasGate) {
      __shared__ int32_t s_gate_e[512];
      __shared__ float s_gate_w[512];
      __shared__ GateCtaSmem s_gate_cta;
      const int32_t routed_experts = absorb_shared ? (num_experts - 1) : num_experts;
      const int32_t num_global_experts = routed_experts * max(1, ep_size);
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
      cudaGridDependencySynchronize();
#endif
      if (total_tokens == 1) {
        FusedGateCta256<T>(gating_output, gating_is_fp32, e_score_bias, renormalize, routed_scaling_factor, 0,
                           num_global_experts, topk, s_gate_e, s_gate_w, s_gate_cta, tid, warp_id, lane);
      } else if (num_global_experts == 384 && !gating_is_fp32 && sizeof(T) == 2 &&
                 ((reinterpret_cast<uintptr_t>(gating_output) & 15u) == 0)) {
        for (int32_t m = warp_id; m < total_tokens; m += 8) {
          FusedGateWarp384Vec<T>(gating_output, e_score_bias, renormalize, routed_scaling_factor, m, topk, s_gate_e,
                                 s_gate_w, lane);
        }
      } else {
        if (num_global_experts <= 384) {
          for (int32_t m = warp_id; m < total_tokens; m += 8) {
            FusedGateWarp<T, 12>(gating_output, gating_is_fp32, e_score_bias, renormalize, routed_scaling_factor, m,
                                 num_global_experts, topk, s_gate_e, s_gate_w, lane);
          }
        } else {
          for (int32_t m = warp_id; m < total_tokens; m += 8) {
            FusedGateWarp<T, 16>(gating_output, gating_is_fp32, e_score_bias, renormalize, routed_scaling_factor, m,
                                 num_global_experts, topk, s_gate_e, s_gate_w, lane);
          }
        }
      }
      __syncthreads();
      gate_e_ptr = s_gate_e;
      gate_w_ptr = s_gate_w;
    }

    BuildDecodePlan256<kCompact512, !kHasGate>(
        topk_ids, topk_weights, kHasGate, gate_e_ptr, gate_w_ptr, plan, active_pair_tok_id, active_pair_expert_id,
        active_pair_weight, tile_expert, tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2,
        tok_pair_idx, total_tokens, hidden_size, inter_size, num_experts, topk, absorb_shared, local_expert_start,
        tile_m, tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2, sk_mode1, sk_mode2, tid, warp_id, lane);
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  __shared__ float s_warp_max[8];
  const int32_t worker_idx = blockIdx.x - 1;
  const int32_t num_workers = gridDim.x - 1;
  float4* partials_v4 = reinterpret_cast<float4*>(partials_base);
  const float4 fzero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const size_t stride = static_cast<size_t>(num_workers) * 256;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  for (int32_t m = worker_idx; m < total_tokens; m += num_workers) {
    QuantizeTokenRow256<T>(
        hidden_states + static_cast<size_t>(m) * hidden_size, output + static_cast<size_t>(m) * hidden_size,
        act1_fp8 + static_cast<size_t>(m) * hidden_size, &act1_scale[m], hidden_size, s_warp_max, tid, warp_id, lane,
        skip_output_init, shared_output != nullptr ? shared_output + static_cast<size_t>(m) * hidden_size : nullptr);
  }

  for (size_t idx = static_cast<size_t>(worker_idx) * 256 + tid; idx < zero_vec4; idx += stride) {
    partials_v4[idx] = fzero4;
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int kTileM, int kBlockN, int kBlockK>
struct DecodeSmemStage {
  static constexpr size_t kAlignA = (kBlockK == 64) ? 512 : 1024;
  alignas(kAlignA) int4 a[kTileM * (kBlockK / 16)];
  alignas(128) uint4 b[(kBlockK / 32) * kBlockN];
  alignas(128) uint8_t bs[(kBlockK / 32) * kBlockN];
};

// ===========================================================================
// Kernel 2/4: DecodeWfp4Afp8GemmKernel (Hopper SM90a WGMMA + Split-K / Stream-K)
//   Supports:
//     - (kBlockN=128, kBlockK=128): kTileM in {8, 16, 32}, 1 WG (128T), 128B swizzle, C3/C4
//     - (kBlockN=256, kBlockK=64) : kTileM in {8, 16}, 2 WGs (256T), 64B swizzle, S3, C3/C2
//     - (kBlockN=256, kBlockK=128): kTileM in {8, 16}, 2 WGs (256T), 128B swizzle, S3, C3/C2
//     - (kBlockN=512, kBlockK=64) : kTileM in {8, 16}, 2 WGs (256T), 64B swizzle, S3, C3/C2
//   Uses unrolled kStages steady-state async WGMMA pipeline + incremental GMEM pointers
//   + compile-time stage SMEM descriptors + branchless bank-free epilogue.
// ===========================================================================
template <int kTileM, int kBlockN, int kBlockK, int kStages, int kMinBlocksPerSm, int kNumWarpgroups, bool kIsGemm1,
          bool kWritePairOut, typename OutT>
__global__ void __launch_bounds__(128 * kNumWarpgroups, kMinBlocksPerSm)
    DecodeWfp4Afp8GemmKernel(const uint8_t* __restrict__ A_fp8, const float* __restrict__ A_scale,
                             const uint4* __restrict__ W_u4, const uint8_t* __restrict__ W_scale,
                             const float* __restrict__ global_scale, const DecodeMoePlan* __restrict__ plan,
                             const int32_t* __restrict__ active_pair_tok_id,
                             const float* __restrict__ active_pair_weight, const int32_t* __restrict__ tile_expert,
                             const int32_t* __restrict__ tile_pair_start, const int32_t* __restrict__ tile_pair_len,
                             OutT* __restrict__ out_ptr, int32_t N, int32_t K) {
  static_assert(kTileM == 8 || kTileM == 16 || kTileM == 32);
  static_assert(kBlockN == 128 || kBlockN == 256 || kBlockN == 384 || kBlockN == 512);
  static_assert(kBlockK == 64 || kBlockK == 128);
  static_assert(kStages == 3 || kStages == 4 || kStages == 5);
  static_assert(kNumWarpgroups >= 1 && kNumWarpgroups <= 3);
  constexpr int kThreads = 128 * kNumWarpgroups;
  constexpr int kWarpN = kBlockN / kNumWarpgroups;
  static_assert(kWarpN % 128 == 0);
  static_assert(kBlockN % kThreads == 0);

  const int32_t n_blocks = N / kBlockN;
  const int32_t k_slabs32 = K >> 5;
  [[maybe_unused]] constexpr int kKSubs = kBlockK / 32;  // 2 or 4
  constexpr int kWgNPairs = kWarpN / 128;                // 1 or 2
  const int32_t k_chunks = K / kBlockK;
  const int tid = threadIdx.x;
  const int wg = (kNumWarpgroups == 1) ? 0 : (tid >> 7);
  const int wg_tid = tid & 127;
  const int nw = wg_tid >> 5;  // 0..3 within warpgroup
  const int lane = tid & 31;
  const int mma_group = lane >> 2;  // 0..7
  const int wg_col_off = wg * kWarpN;

  const int b_smem_col = wg_col_off + nw * 32 + lane;
  const int bs_smem_byte_off = wg_col_off + ((nw >> 1) << 6) + (mma_group << 3) + ((nw & 1) << 2);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int kSmemAInt4s = kTileM * (kBlockK / 16);
  using StageStorage = DecodeSmemStage<kTileM, kBlockN, kBlockK>;
  static_assert(sizeof(StageStorage) % StageStorage::kAlignA == 0);
  extern __shared__ __align__(1024) uint8_t dyn_smem[];
  StageStorage* stages = reinterpret_cast<StageStorage*>(dyn_smem);
  const uint32_t desc_a_lo0 = static_cast<uint32_t>(__cvta_generic_to_shared(stages[0].a)) >> 4;
  constexpr int kEpiStride = kBlockN + 4;

  // Stage-invariant A SMEM swizzle index & B_scale thread mapping (computed once per CTA).
  uint32_t a_swiz_idx0 = 0;
  uint32_t a_swiz_idx1 = 0;
  if constexpr (kBlockK == 128) {
    const int a_load_row = tid >> 3;
    const int a_load_col16 = tid & 7;
    const uint32_t smem_a_base = (static_cast<uint32_t>(__cvta_generic_to_shared(stages[0].a)) >> 7) & 7u;
    a_swiz_idx0 = static_cast<uint32_t>(a_load_row * 8) +
                  (static_cast<uint32_t>(a_load_col16) ^ ((a_load_row + smem_a_base) & 7u));
    if constexpr (kTileM == 32 && kThreads == 128) {
      a_swiz_idx1 = static_cast<uint32_t>((a_load_row + 16) * 8) +
                    (static_cast<uint32_t>(a_load_col16) ^ ((a_load_row + 16 + smem_a_base) & 7u));
    }
  } else {
    const uint32_t smem_row = static_cast<uint32_t>(tid >> 3);
    const uint32_t smem_col = static_cast<uint32_t>(tid & 7);
    const uint32_t smem_a_base = (static_cast<uint32_t>(__cvta_generic_to_shared(stages[0].a)) >> 7) & 3u;
    a_swiz_idx0 = smem_row * 8u + (smem_col ^ ((smem_row + smem_a_base) & 3u));
  }
  constexpr int kBsChunksPerSl = kBlockN / 16;
  constexpr int kTotalBsChunks = kKSubs * kBsChunksPerSl;  // 16..96 (<= kThreads)
  const bool bs_valid = (tid < kTotalBsChunks);
  const int bs_sl = tid / kBsChunksPerSl;
  const int bs_boff = FastMod<kBsChunksPerSl>(tid) << 4;
  const int bs_smem_off = bs_sl * kBlockN + bs_boff;
#endif

  // Thread mappings and SMEM descriptors do not depend on the preceding grid.
  // Wait before reading the plan or any activation/workspace data. This waits
  // for full prerequisite-grid completion and visibility of all its stores,
  // including stores performed after cudaTriggerProgrammaticLaunchCompletion.
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  const int32_t num_tiles = kIsGemm1 ? plan->num_tiles : plan->num_tiles2;
  if (num_tiles <= 0) {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const int32_t mn_blocks = num_tiles * n_blocks;
  if (mn_blocks <= 0 || k_chunks <= 0) {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const int32_t dp_mn = kIsGemm1 ? plan->dp_mn1 : plan->dp_mn2;
  const int32_t sk_iters_per_cta = kIsGemm1 ? plan->sk_iters_per_cta1 : plan->sk_iters_per_cta2;
  const int32_t split_k = kIsGemm1 ? plan->split_k1 : plan->split_k2;
  const bool kPureDp = (!kIsGemm1 && kWritePairOut && sk_iters_per_cta == 0 && split_k == 0);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  int32_t dp_idx = blockIdx.x;
  const int32_t sk_total_mnk = kPureDp ? 0 : (mn_blocks * k_chunks);
  int32_t sk_cur = kPureDp ? 0 : (dp_mn * k_chunks + blockIdx.x * sk_iters_per_cta);
  int32_t sk_rem =
      (!kPureDp && split_k == 0 && sk_cur < sk_total_mnk) ? min(sk_iters_per_cta, sk_total_mnk - sk_cur) : 0;
  bool split_k_pending = (!kPureDp && split_k > 0);

  bool first_iter = true;
  while (true) {
    int32_t mn = 0;
    int32_t k_chunk_start = 0;
    int32_t k_chunk_count = 0;
    bool is_dp = false;
    if (kPureDp) {
      if (dp_idx >= mn_blocks) break;
      mn = dp_idx;
      dp_idx += gridDim.x;
      k_chunk_start = 0;
      k_chunk_count = k_chunks;
      is_dp = true;
    } else if (split_k > 0) {
      if (!split_k_pending) break;
      split_k_pending = false;
      if (static_cast<int32_t>(blockIdx.x) >= mn_blocks * split_k) break;
      mn = static_cast<int32_t>(blockIdx.x) % mn_blocks;
      const int32_t sk_id = static_cast<int32_t>(blockIdx.x) / mn_blocks;
      const int32_t k_base = k_chunks / split_k;
      const int32_t k_rem = k_chunks % split_k;
      if (sk_id < k_rem) {
        k_chunk_count = k_base + 1;
        k_chunk_start = sk_id * (k_base + 1);
      } else {
        k_chunk_count = k_base;
        k_chunk_start = k_rem * (k_base + 1) + (sk_id - k_rem) * k_base;
      }
      if (k_chunk_count <= 0) break;
      is_dp = (split_k == 1);
    } else if (dp_idx < dp_mn) {
      mn = dp_idx;
      dp_idx += gridDim.x;
      k_chunk_start = 0;
      k_chunk_count = k_chunks;
      is_dp = true;
    } else if (sk_rem > 0) {
      mn = sk_cur / k_chunks;
      k_chunk_start = sk_cur % k_chunks;
      k_chunk_count = min(sk_rem, k_chunks - k_chunk_start);
      sk_cur += k_chunk_count;
      sk_rem -= k_chunk_count;
      is_dp = false;
    } else {
      break;
    }

    if (!first_iter) {
      __syncthreads();
    }
    first_iter = false;

    const int32_t tile_idx = mn / n_blocks;
    const int32_t nb = mn % n_blocks;

    const int32_t e = tile_expert[tile_idx];
    const int32_t pair_start = tile_pair_start[tile_idx];
    const int32_t tile_len = tile_pair_len[tile_idx];

    const uint8_t* a_cur0 = A_fp8;
    const uint8_t* a_cur1 = A_fp8;
    bool a_valid0 = false;
    bool a_valid1 = false;

    if constexpr (kBlockK == 128) {
      const int a_load_row = tid >> 3;
      const int a_load_col16 = tid & 7;
      const int64_t a_k_byte_base = static_cast<int64_t>(k_chunk_start) * 128 + a_load_col16 * 16;
      constexpr int kTidLim = (kTileM == 32 && kThreads == 128) ? 128 : kSmemAInt4s;
      if (tid < kTidLim && a_load_row < tile_len) {
        int32_t p0 = pair_start + a_load_row;
        int32_t row0 = kIsGemm1 ? active_pair_tok_id[p0] : p0;
        a_valid0 = (row0 >= 0);
        if (a_valid0) a_cur0 = A_fp8 + static_cast<int64_t>(row0) * K + a_k_byte_base;
      }
      if constexpr (kTileM == 32 && kThreads == 128) {
        if (a_load_row + 16 < tile_len) {
          int32_t p1 = pair_start + a_load_row + 16;
          int32_t row1 = kIsGemm1 ? active_pair_tok_id[p1] : p1;
          a_valid1 = (row1 >= 0);
          if (a_valid1) a_cur1 = A_fp8 + static_cast<int64_t>(row1) * K + a_k_byte_base;
        }
      }
    } else {
      const int a_load_row = tid >> 2;
      const int a_load_col = tid & 3;
      const int64_t a_k_byte_base = static_cast<int64_t>(k_chunk_start) * 64 + a_load_col * 16;
      if (tid < kSmemAInt4s && a_load_row < tile_len) {
        int32_t p0 = pair_start + a_load_row;
        int32_t row0 = kIsGemm1 ? active_pair_tok_id[p0] : p0;
        a_valid0 = (row0 >= 0);
        if (a_valid0) a_cur0 = A_fp8 + static_cast<int64_t>(row0) * K + a_k_byte_base;
      }
    }

    const int64_t w_chunk_base = static_cast<int64_t>(e) * k_slabs32 * N + static_cast<int64_t>(nb) * kBlockN +
                                 static_cast<int64_t>(k_chunk_start) * kKSubs * N;
    const uint4* w_cur = W_u4 + w_chunk_base + tid;
    const uint8_t* bs_cur = bs_valid ? (W_scale + w_chunk_base + static_cast<int64_t>(bs_sl) * N + bs_boff) : W_scale;
    constexpr int kBNChunks = kBlockN / kThreads;
    const int64_t w_step_u4 = static_cast<int64_t>(kKSubs) * N;

    constexpr int kATidLim = (kTileM == 32 && kThreads == 128) ? 128 : kSmemAInt4s;
    auto emit_stage = [&](auto st_c) {
      constexpr int kSt = decltype(st_c)::value;
      StageStorage& stg = stages[kSt];
      if (tid < kATidLim) {
        CpAsyncCa16Pred(&stg.a[a_swiz_idx0], a_cur0, a_valid0);
        a_cur0 += kBlockK;
      }
      if constexpr (kTileM == 32 && kThreads == 128) {
        CpAsyncCa16Pred(&stg.a[a_swiz_idx1], a_cur1, a_valid1);
        a_cur1 += kBlockK;
      }
#  pragma unroll
      for (int sl = 0; sl < kKSubs; ++sl) {
#  pragma unroll
        for (int c = 0; c < kBNChunks; ++c) {
          CpAsyncCg16(&stg.b[sl * kBlockN + c * kThreads + tid], w_cur + static_cast<int64_t>(sl) * N + c * kThreads);
        }
      }
      w_cur += w_step_u4;
      if (bs_valid) {
        CpAsyncCg16(&stg.bs[bs_smem_off], bs_cur);
        bs_cur += w_step_u4;
      }
    };

    constexpr int kNm = kTileM / 8;
    constexpr int kAccRegs = kNm * 4;
    float acc[kWgNPairs * 2][kAccRegs];
#  pragma unroll
    for (int g = 0; g < kWgNPairs * 2; ++g) {
#  pragma unroll
      for (int r = 0; r < kAccRegs; ++r) {
        acc[g][r] = 0.0f;
      }
    }

    constexpr bool kTwoBehindEmit = (kNumWarpgroups >= 2 && kStages >= 4);
    constexpr int kPrefillStages = kTwoBehindEmit ? (kStages - 2) : (kStages - 1);
    emit_stage(CtInt<0>{});
    CpAsyncCommitGroup();
    UnrollStages<kPrefillStages - 1>([&](auto ps_c) {
      constexpr int ps = decltype(ps_c)::value + 1;
      if (ps < k_chunk_count) {
        emit_stage(CtInt<ps>{});
        CpAsyncCommitGroup();
      }
    });
    const int32_t n_pre = (k_chunk_count < kPrefillStages) ? k_chunk_count : kPrefillStages;
    CpAsyncWaitMaxPending<kPrefillStages - 1>(n_pre - 1);
    __syncthreads();

    constexpr int kSteps = kKSubs * kWgNPairs;
    constexpr uint32_t kSwizBytes = (kBlockK == 64) ? 64u : 128u;
    static_assert((kSteps & 1) == 0 && kSteps >= 2);

    uint32_t b_buf[2][2][4];
    auto preload_b0 = [&](auto st_c) {
      constexpr int kSt = decltype(st_c)::value;
      const StageStorage& stg = stages[kSt];
      const uint4 qb = stg.b[b_smem_col];
      const uint32_t bs = *reinterpret_cast<const uint32_t*>(&stg.bs[bs_smem_byte_off]);
      DequantB128ForWgmma(qb, bs, b_buf[0][0], b_buf[0][1]);
    };
    preload_b0(CtInt<0>{});

    auto exec_wgmma_steps = [&](auto st_c, auto emit_c, bool do_emit) {
      constexpr int kSt = decltype(st_c)::value;
      constexpr int kEmitSt = decltype(emit_c)::value;
      const StageStorage& stg = stages[kSt];
      constexpr uint32_t kStageADiv16 = static_cast<uint32_t>((kSt * sizeof(StageStorage)) >> 4);
      UnrollStages<kSteps>([&](auto step_c) {
        constexpr int step = decltype(step_c)::value;
        constexpr int k_sub = step / kWgNPairs;
        constexpr int jp = step % kWgNPairs;
        constexpr int cur_b = step & 1;
        constexpr int nxt_b = cur_b ^ 1;
        constexpr uint32_t kSubDiv16 = static_cast<uint32_t>(k_sub * 2u);
        const uint64_t desc = MakeWgmmaSmemDescDiv16<kSwizBytes>(desc_a_lo0 + (kStageADiv16 + kSubDiv16));
        WgmmaM64K32Fp8x2<kTileM>(acc[jp * 2 + 0], acc[jp * 2 + 1], b_buf[cur_b][0][0], b_buf[cur_b][0][1],
                                 b_buf[cur_b][0][2], b_buf[cur_b][0][3], b_buf[cur_b][1][0], b_buf[cur_b][1][1],
                                 b_buf[cur_b][1][2], b_buf[cur_b][1][3], desc);
        if constexpr (step + 1 < kSteps) {
          constexpr int nxt_k_sub = (step + 1) / kWgNPairs;
          constexpr int nxt_jp = (step + 1) % kWgNPairs;
          const uint4 qb_nxt = stg.b[nxt_k_sub * kBlockN + b_smem_col + nxt_jp * 128];
          const uint32_t bs_nxt =
              *reinterpret_cast<const uint32_t*>(&stg.bs[nxt_k_sub * kBlockN + bs_smem_byte_off + nxt_jp * 128]);
          WgmmaWait<1>();
          if constexpr (step == 0) {
            if (do_emit) {
              emit_stage(CtInt<kEmitSt>{});
              CpAsyncCommitGroup();
            }
          }
          DequantB128ForWgmma(qb_nxt, bs_nxt, b_buf[nxt_b][0], b_buf[nxt_b][1]);
        }
      });
    };

    // Single compile-time-constant stage-unrolled K loop (1x code vs 3x steady/tail/drain).
    for (int32_t k_base = 0; k_base < k_chunk_count; k_base += kStages) {
      UnrollStages<kStages>([&](auto s_c) {
        constexpr int kStage = decltype(s_c)::value;
        constexpr int kNextStage = (kStage + 1 == kStages) ? 0 : (kStage + 1);
        constexpr int kEmitStage =
            kTwoBehindEmit ? ((kStage + kStages - 2) % kStages) : ((kStage == 0) ? (kStages - 1) : (kStage - 1));
        const int32_t k_idx = k_base + kStage;
        if (k_idx < k_chunk_count) {
          const int32_t prefetch_k = k_idx + kPrefillStages;
          const bool do_emit = (prefetch_k < k_chunk_count);
          exec_wgmma_steps(CtInt<kStage>{}, CtInt<kEmitStage>{}, do_emit);
          if (k_idx + 1 < k_chunk_count) {
            CpAsyncWaitMaxPending<kPrefillStages - 1>(do_emit ? (kPrefillStages - 1) : (k_chunk_count - k_idx - 2));
            if constexpr (kNumWarpgroups == 1 || kTwoBehindEmit) {
              WgmmaWait<1>();
            } else {
              WgmmaWait<0>();
            }
            __syncthreads();
            preload_b0(CtInt<kNextStage>{});
          }
        }
      });
    }

    // Overlap scale/token metadata fetches with the tail WGMMA drain.
    const int idx = (lane >> 2) & 1;
    const float gs = 64.0f * __ldg(&global_scale[e]);
    float row_scales[kNm];
#  pragma unroll
    for (int n_m = 0; n_m < kNm; ++n_m) {
      const int row = n_m * 8 + (lane & 3) * 2 + idx;
      if (row < tile_len) {
        const int32_t p_row = pair_start + row;
        if constexpr (kIsGemm1) {
          const int32_t tok = __ldg(&active_pair_tok_id[p_row]);
          row_scales[n_m] = gs * __ldg(&A_scale[tok]);
        } else {
          row_scales[n_m] = gs * __ldg(&A_scale[p_row]) * __ldg(&active_pair_weight[p_row]);
        }
      } else {
        row_scales[n_m] = 0.0f;
      }
    }
    WgmmaWait<0>();
    __syncthreads();

    // ---- Branchless Bank-Free SMEM-Staged Coalesced GMEM Epilogue ----
    const int epi_col_base = wg_col_off + nw * 32 + (lane >> 3) * 2;
    if constexpr (sizeof(OutT) == 2) {
      constexpr int kU32PerRow = kBlockN >> 1;
      constexpr int kEpiU32Stride = kU32PerRow + 4;
      uint32_t* s_out_u32 = reinterpret_cast<uint32_t*>(dyn_smem);
      int32_t* s_tok =
          (!kIsGemm1 && !kWritePairOut) ? reinterpret_cast<int32_t*>(s_out_u32 + kTileM * kEpiU32Stride) : nullptr;
      if constexpr (!kIsGemm1 && !kWritePairOut) {
        if (tid < tile_len) {
          s_tok[tid] = __ldg(&active_pair_tok_id[pair_start + tid]);
        }
      }
      const int epi_u32_base = epi_col_base >> 1;
#  pragma unroll
      for (int n_m = 0; n_m < kNm; ++n_m) {
        const int row = n_m * 8 + (lane & 3) * 2 + idx;
        const bool valid = (row < tile_len);
        const float row_scale = row_scales[n_m];
        uint32_t* s_row = valid ? (s_out_u32 + row * kEpiU32Stride + epi_u32_base) : nullptr;
#  pragma unroll
        for (int jp = 0; jp < kWgNPairs; ++jp) {
#  pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float* src_acc = acc[jp * 2 + j];
#  pragma unroll
            for (int m = 0; m < 2; ++m) {
              float v0 = src_acc[n_m * 4 + m * 2 + 0];
              float v1 = src_acc[n_m * 4 + m * 2 + 1];
              const float send = (idx == 0) ? v1 : v0;
              const float recv = __shfl_xor_sync(0xffffffff, send, 4);
              if (idx == 0) {
                v1 = recv;
              } else {
                v0 = recv;
              }
              if (valid) {
                s_row[jp * 64 + j * 8 + m * 4] =
                    PackPairToU32(static_cast<OutT*>(nullptr), v0 * row_scale, v1 * row_scale);
              }
            }
          }
        }
      }
      __syncthreads();

      if constexpr (kIsGemm1 || kWritePairOut) {
        if (kPureDp || is_dp) {
          constexpr int kU4PerRow = kBlockN >> 3;
          constexpr int kRowsPerIterU4 = kThreads / kU4PerRow;
          constexpr int kItersU4 = kTileM / kRowsPerIterU4;
          static_assert(kTileM % kRowsPerIterU4 == 0);
          constexpr int kEpiU4Stride = kEpiU32Stride >> 2;
          const int r0 = tid / kU4PerRow;
          const int c4 = FastMod<kU4PerRow>(tid);
          const int64_t n_u4 = N >> 3;
          uint4* dst_u4 = reinterpret_cast<uint4*>(out_ptr) + static_cast<int64_t>(pair_start + r0) * n_u4 +
                          static_cast<int64_t>(nb) * kU4PerRow + c4;
          const uint4* src_u4 = reinterpret_cast<const uint4*>(s_out_u32) + r0 * kEpiU4Stride + c4;
#  pragma unroll
          for (int it = 0; it < kItersU4; ++it) {
            if (r0 + it * kRowsPerIterU4 < tile_len) {
              *dst_u4 = *src_u4;
            }
            dst_u4 += static_cast<int64_t>(kRowsPerIterU4) * n_u4;
            src_u4 += kRowsPerIterU4 * kEpiU4Stride;
          }
        } else {
          constexpr int kRowsPerIterU32 = kThreads / kU32PerRow;
          constexpr int kItersU32 = kTileM / kRowsPerIterU32;
          static_assert(kTileM % kRowsPerIterU32 == 0);
          const int r0 = tid / kU32PerRow;
          const int cu32 = FastMod<kU32PerRow>(tid);
          const uint32_t* s_src = &s_out_u32[r0 * kEpiU32Stride + cu32];
          OutT* g_dst = &out_ptr[static_cast<int64_t>(pair_start + r0) * N + nb * kBlockN + (cu32 << 1)];
#  pragma unroll
          for (int it = 0; it < kItersU32; ++it) {
            if (r0 + it * kRowsPerIterU32 < tile_len) {
              RedGlobalAddU32(g_dst, *s_src);
            }
            s_src += kRowsPerIterU32 * kEpiU32Stride;
            g_dst += static_cast<int64_t>(kRowsPerIterU32) * N;
          }
        }
      } else {
        constexpr int kRowsPerIterU32 = kThreads / kU32PerRow;
        constexpr int kItersU32 = kTileM / kRowsPerIterU32;
        static_assert(kTileM % kRowsPerIterU32 == 0);
        const int r0 = tid / kU32PerRow;
        const int cu32 = FastMod<kU32PerRow>(tid);
        const uint32_t* s_src = &s_out_u32[r0 * kEpiU32Stride + cu32];
        const int64_t col_off = static_cast<int64_t>(nb) * kBlockN + (cu32 << 1);
#  pragma unroll
        for (int it = 0; it < kItersU32; ++it) {
          const int r = r0 + it * kRowsPerIterU32;
          if (r < tile_len) {
            RedGlobalAddU32(&out_ptr[static_cast<int64_t>(s_tok[r]) * N + col_off], *s_src);
          }
          s_src += kRowsPerIterU32 * kEpiU32Stride;
        }
      }
    } else if constexpr (kIsGemm1) {
      float* s_out = reinterpret_cast<float*>(dyn_smem);
#  pragma unroll
      for (int n_m = 0; n_m < kNm; ++n_m) {
        const int row = n_m * 8 + (lane & 3) * 2 + idx;
        const bool valid = (row < tile_len);
        const float row_scale = row_scales[n_m];
        float* s_row = valid ? (s_out + row * kEpiStride + epi_col_base) : nullptr;
#  pragma unroll
        for (int jp = 0; jp < kWgNPairs; ++jp) {
#  pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float* src_acc = acc[jp * 2 + j];
#  pragma unroll
            for (int m = 0; m < 2; ++m) {
              float v0 = src_acc[n_m * 4 + m * 2 + 0];
              float v1 = src_acc[n_m * 4 + m * 2 + 1];
              const float send = (idx == 0) ? v1 : v0;
              const float recv = __shfl_xor_sync(0xffffffff, send, 4);
              if (idx == 0) {
                v1 = recv;
              } else {
                v0 = recv;
              }
              if (valid) {
                *reinterpret_cast<float2*>(&s_row[jp * 128 + j * 16 + m * 8]) =
                    make_float2(v0 * row_scale, v1 * row_scale);
              }
            }
          }
        }
      }
      __syncthreads();

      constexpr int kF4PerRow = kBlockN >> 2;
      const int32_t total_f4 = tile_len * kF4PerRow;
      if (is_dp) {
        for (int32_t i4 = tid; i4 < total_f4; i4 += kThreads) {
          const int r = i4 / kF4PerRow;
          const int col = FastMod<kF4PerRow>(i4) << 2;
          const int64_t g_off = static_cast<int64_t>(pair_start + r) * N + nb * kBlockN + col;
          *reinterpret_cast<float4*>(&out_ptr[g_off]) = *reinterpret_cast<const float4*>(&s_out[r * kEpiStride + col]);
        }
      } else {
        for (int32_t i4 = tid; i4 < total_f4; i4 += kThreads) {
          const int r = i4 / kF4PerRow;
          const int col = FastMod<kF4PerRow>(i4) << 2;
          const float4 fv = *reinterpret_cast<const float4*>(&s_out[r * kEpiStride + col]);
          OutT* dst = &out_ptr[static_cast<int64_t>(pair_start + r) * N + nb * kBlockN + col];
          AtomicAdd2(dst + 0, fv.x, fv.y);
          AtomicAdd2(dst + 2, fv.z, fv.w);
        }
      }
    } else {
      float* s_out = reinterpret_cast<float*>(dyn_smem);
      int32_t* s_tok = reinterpret_cast<int32_t*>(s_out + kTileM * kEpiStride);
      if (tid < tile_len) {
        s_tok[tid] = __ldg(&active_pair_tok_id[pair_start + tid]);
      }
#  pragma unroll
      for (int n_m = 0; n_m < kNm; ++n_m) {
        const int row = n_m * 8 + (lane & 3) * 2 + idx;
        const bool valid = (row < tile_len);
        const float row_scale = row_scales[n_m];
        float* s_row = valid ? (s_out + row * kEpiStride + epi_col_base) : nullptr;
#  pragma unroll
        for (int jp = 0; jp < kWgNPairs; ++jp) {
#  pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float* src_acc = acc[jp * 2 + j];
#  pragma unroll
            for (int m = 0; m < 2; ++m) {
              float v0 = src_acc[n_m * 4 + m * 2 + 0];
              float v1 = src_acc[n_m * 4 + m * 2 + 1];
              const float send = (idx == 0) ? v1 : v0;
              const float recv = __shfl_xor_sync(0xffffffff, send, 4);
              if (idx == 0) {
                v1 = recv;
              } else {
                v0 = recv;
              }
              if (valid) {
                *reinterpret_cast<float2*>(&s_row[jp * 128 + j * 16 + m * 8]) =
                    make_float2(v0 * row_scale, v1 * row_scale);
              }
            }
          }
        }
      }
      __syncthreads();

      constexpr int kF2PerRow = kBlockN >> 1;  // 64, 128, 192, or 256
      const int32_t total_f2 = tile_len * kF2PerRow;
      for (int32_t i2 = tid; i2 < total_f2; i2 += kThreads) {
        const int r = i2 / kF2PerRow;
        const int col2 = FastMod<kF2PerRow>(i2) << 1;
        const int32_t tok = s_tok[r];
        const float2 pv = *reinterpret_cast<const float2*>(&s_out[r * kEpiStride + col2]);
        AtomicAdd2(&out_ptr[static_cast<int64_t>(tok) * N + nb * kBlockN + col2], pv.x, pv.y);
      }
    }
  }  // end Stream-K / Split-K / DP loop
#else
  // Fallback for non-SM90a targets (e.g., SM89/SM120)
  (void)kWritePairOut;
  if constexpr (kBlockN == 128 && kBlockK == 128 && kNumWarpgroups == 1) {
    constexpr int kMSub = (kTileM == 32) ? 2 : 1;
    // Clamp static SMEM pipeline stages so fallback fits within 48KB (0xc000) across SM80/89/90/120:
    // kTileM=32 with kFbStages=3 uses 39,936B; kTileM<=16 with kFbStages=4 uses <= 44,032B.
    constexpr int kFbStages = (kTileM >= 32) ? (kStages < 3 ? kStages : 3) : (kStages < 4 ? kStages : 4);
    constexpr int kSmemAStrideBytes = 144;
    constexpr int kSmemAStrideU32 = kSmemAStrideBytes / 4;
    __shared__ __align__(16) uint8_t smem_a_buf[kFbStages][kTileM * kSmemAStrideBytes];
    __shared__ __align__(16) uint4 smem_b_buf[kFbStages][4][128];
    __shared__ __align__(16) uint8_t smem_bs_buf[kFbStages][4][128];

    const int mma_t_in_g = lane & 3;
    const int a_load_row = tid >> 3;
    const int a_load_col16 = tid & 7;
    const int bs_copy_slab = lane >> 3;
    const int bs_copy_byte = (lane & 7) << 4;

    int32_t dp_idx = blockIdx.x;
    const int32_t sk_total_mnk = mn_blocks * k_chunks;
    int32_t sk_cur = dp_mn * k_chunks + blockIdx.x * sk_iters_per_cta;
    int32_t sk_rem = (sk_cur < sk_total_mnk) ? min(sk_iters_per_cta, sk_total_mnk - sk_cur) : 0;

    bool first_iter = true;
    while (true) {
      int32_t mn = 0, k_chunk_start = 0, k_chunk_count = 0;
      bool is_dp = false;
      if (dp_idx < dp_mn) {
        mn = dp_idx;
        dp_idx += gridDim.x;
        k_chunk_start = 0;
        k_chunk_count = k_chunks;
        is_dp = true;
      } else if (sk_rem > 0) {
        mn = sk_cur / k_chunks;
        k_chunk_start = sk_cur % k_chunks;
        k_chunk_count = min(sk_rem, k_chunks - k_chunk_start);
        sk_cur += k_chunk_count;
        sk_rem -= k_chunk_count;
        is_dp = false;
      } else {
        break;
      }
      if (!first_iter) __syncthreads();
      first_iter = false;

      const int32_t tile_idx = mn / n_blocks;
      const int32_t nb = mn % n_blocks;
      const int32_t e = tile_expert[tile_idx];
      const int32_t pair_start = tile_pair_start[tile_idx];
      const int32_t tile_len = tile_pair_len[tile_idx];

      int32_t row_idx0 = -1, row_idx1 = -1;
      if constexpr (kTileM == 8) {
        if (tid < 64 && a_load_row < tile_len) {
          int32_t p0 = pair_start + a_load_row;
          row_idx0 = kIsGemm1 ? active_pair_tok_id[p0] : p0;
        }
      } else {
        if (a_load_row < tile_len) {
          int32_t p0 = pair_start + a_load_row;
          row_idx0 = kIsGemm1 ? active_pair_tok_id[p0] : p0;
        }
        if constexpr (kTileM == 32) {
          if (a_load_row + 16 < tile_len) {
            int32_t p1 = pair_start + a_load_row + 16;
            row_idx1 = kIsGemm1 ? active_pair_tok_id[p1] : p1;
          }
        }
      }
      const int64_t a_k_byte_base = static_cast<int64_t>(k_chunk_start) * 128 + a_load_col16 * 16;
      const uint8_t* a_ptr0 = (row_idx0 >= 0) ? (A_fp8 + static_cast<int64_t>(row_idx0) * K + a_k_byte_base) : nullptr;
      const uint8_t* a_ptr1 =
          (kTileM == 32 && row_idx1 >= 0) ? (A_fp8 + static_cast<int64_t>(row_idx1) * K + a_k_byte_base) : nullptr;
      const int64_t w_expert_base = static_cast<int64_t>(e) * k_slabs32 * N + static_cast<int64_t>(nb) * 128;

      auto emit_stage_loads = [&](int32_t k_chunk_idx, int stage) {
        const int64_t a_kc_off = static_cast<int64_t>(k_chunk_idx - k_chunk_start) * 128;
        if constexpr (kTileM == 8) {
          if (tid < 64) {
            CpAsyncCg16Zfill(smem_a_buf[stage] + a_load_row * kSmemAStrideBytes + a_load_col16 * 16, a_ptr0 + a_kc_off,
                             row_idx0 >= 0);
          }
        } else {
          CpAsyncCg16Zfill(smem_a_buf[stage] + a_load_row * kSmemAStrideBytes + a_load_col16 * 16, a_ptr0 + a_kc_off,
                           row_idx0 >= 0);
          if constexpr (kTileM == 32) {
            if (tile_len > 16) {
              CpAsyncCg16Zfill(smem_a_buf[stage] + (a_load_row + 16) * kSmemAStrideBytes + a_load_col16 * 16,
                               a_ptr1 + a_kc_off, row_idx1 >= 0);
            }
          }
        }
        const int64_t w_slab_base = w_expert_base + static_cast<int64_t>(k_chunk_idx) * 4 * N + tid;
#  pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
          CpAsyncCg16(&smem_b_buf[stage][sl][tid], &W_u4[w_slab_base + static_cast<int64_t>(sl) * N]);
        }
        if (nw == 0) {
          const int64_t bs_src_off =
              w_expert_base + static_cast<int64_t>(k_chunk_idx * 4 + bs_copy_slab) * N + bs_copy_byte;
          CpAsyncCg16(&smem_bs_buf[stage][bs_copy_slab][bs_copy_byte], &W_scale[bs_src_off]);
        }
      };

      float acc[kMSub][4][kTileM == 8 ? 2 : 4];
#  pragma unroll
      for (int ms = 0; ms < kMSub; ++ms)
#  pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#  pragma unroll
          for (int r = 0; r < (kTileM == 8 ? 2 : 4); ++r) acc[ms][ni][r] = 0.0f;

      const int32_t pre_stages = min(kFbStages - 1, k_chunk_count);
      for (int32_t s = 0; s < pre_stages; ++s) {
        emit_stage_loads(k_chunk_start + s, s);
        CpAsyncCommitGroup();
      }
      int32_t in_flight = pre_stages;
      for (int32_t kc = 0; kc < k_chunk_count; ++kc) {
        const int cur_stage = kc % kFbStages;
        CpAsyncWaitUpTo<kFbStages>(in_flight - 1);
        __syncthreads();
        --in_flight;
        const int32_t nxt_kc = kc + kFbStages - 1;
        if (nxt_kc < k_chunk_count) {
          emit_stage_loads(k_chunk_start + nxt_kc, nxt_kc % kFbStages);
          CpAsyncCommitGroup();
          ++in_flight;
        }
        const uint32_t* s_a_u32 = reinterpret_cast<const uint32_t*>(smem_a_buf[cur_stage]);
#  pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
          const uint4 qb = smem_b_buf[cur_stage][k_sub][b_smem_col];
          const uint32_t bs_word = *reinterpret_cast<const uint32_t*>(&smem_bs_buf[cur_stage][k_sub][bs_smem_byte_off]);
          uint32_t b_regs[8];
          uint2 d0 = FusedDequantFp8Mxfp4(qb.x, bs_word & 0xFFu);
          uint2 d1 = FusedDequantFp8Mxfp4(qb.y, (bs_word >> 8) & 0xFFu);
          uint2 d2 = FusedDequantFp8Mxfp4(qb.z, (bs_word >> 16) & 0xFFu);
          uint2 d3 = FusedDequantFp8Mxfp4(qb.w, (bs_word >> 24) & 0xFFu);
          b_regs[0] = d0.x;
          b_regs[1] = d0.y;
          b_regs[2] = d1.x;
          b_regs[3] = d1.y;
          b_regs[4] = d2.x;
          b_regs[5] = d2.y;
          b_regs[6] = d3.x;
          b_regs[7] = d3.y;
          const int a_k_u32 = k_sub * 8 + mma_t_in_g;
#  pragma unroll
          for (int ms = 0; ms < kMSub; ++ms) {
            const int r_lo = ms * 16 + mma_group;
            const int r_hi = ms * 16 + mma_group + 8;
            const uint32_t a0 = s_a_u32[r_lo * kSmemAStrideU32 + a_k_u32];
            const uint32_t a2 = s_a_u32[r_lo * kSmemAStrideU32 + a_k_u32 + 4];
            [[maybe_unused]] const uint32_t a1 = (kTileM >= 16) ? s_a_u32[r_hi * kSmemAStrideU32 + a_k_u32] : 0u;
            [[maybe_unused]] const uint32_t a3 = (kTileM >= 16) ? s_a_u32[r_hi * kSmemAStrideU32 + a_k_u32 + 4] : 0u;
#  pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
              if constexpr (kTileM == 8) {
                float tmp0 = 0.0f, tmp1 = 0.0f;
                MmaM16N8K32Fp8(acc[ms][ni][0], tmp0, acc[ms][ni][1], tmp1, b_regs[ni * 2], b_regs[ni * 2 + 1], 0u, 0u,
                               a0, a2, acc[ms][ni][0], 0.0f, acc[ms][ni][1], 0.0f);
              } else {
                MmaM16N8K32Fp8(acc[ms][ni][0], acc[ms][ni][2], acc[ms][ni][1], acc[ms][ni][3], b_regs[ni * 2],
                               b_regs[ni * 2 + 1], 0u, 0u, a0, a2, acc[ms][ni][0], acc[ms][ni][2], acc[ms][ni][1],
                               acc[ms][ni][3]);
              }
            }
          }
        }
      }
      if constexpr (kIsGemm1) {
        const float gs = 64.0f * __ldg(&global_scale[e]);
#  pragma unroll
        for (int ms = 0; ms < kMSub; ++ms) {
          const int row0 = ms * 16 + mma_group;
          const int row1 = row0 + 8;
          const bool v0 = (row0 < tile_len);
          const bool v1 = (kTileM >= 16) && (row1 < tile_len);
          const int32_t p0 = pair_start + row0;
          const int32_t p1 = pair_start + row1;
          const float s0 = v0 ? (gs * __ldg(&A_scale[__ldg(&active_pair_tok_id[p0])])) : 0.0f;
          const float s1 = v1 ? (gs * __ldg(&A_scale[__ldg(&active_pair_tok_id[p1])])) : 0.0f;
          const int64_t r0_base = static_cast<int64_t>(p0) * N + nb * 128 + nw * 32 + mma_t_in_g * 2;
          const int64_t r1_base = static_cast<int64_t>(p1) * N + nb * 128 + nw * 32 + mma_t_in_g * 2;
#  pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            if (v0) {
              const int64_t dst = r0_base + ni * 8;
              const float x0 = acc[ms][ni][0] * s0;
              const float x1 = acc[ms][ni][1] * s0;
              if constexpr (sizeof(OutT) == 2) {
                const uint32_t raw = PackPairToU32(static_cast<OutT*>(nullptr), x0, x1);
                if (is_dp) {
                  *reinterpret_cast<uint32_t*>(&out_ptr[dst]) = raw;
                } else {
                  RedGlobalAddU32(&out_ptr[dst], raw);
                }
              } else {
                if (is_dp) {
                  *reinterpret_cast<float2*>(&out_ptr[dst]) = make_float2(x0, x1);
                } else {
                  AtomicAdd2(&out_ptr[dst], x0, x1);
                }
              }
            }
            if constexpr (kTileM >= 16) {
              if (v1) {
                const int64_t dst = r1_base + ni * 8;
                const float x2 = acc[ms][ni][2] * s1;
                const float x3 = acc[ms][ni][3] * s1;
                if constexpr (sizeof(OutT) == 2) {
                  const uint32_t raw = PackPairToU32(static_cast<OutT*>(nullptr), x2, x3);
                  if (is_dp) {
                    *reinterpret_cast<uint32_t*>(&out_ptr[dst]) = raw;
                  } else {
                    RedGlobalAddU32(&out_ptr[dst], raw);
                  }
                } else {
                  if (is_dp) {
                    *reinterpret_cast<float2*>(&out_ptr[dst]) = make_float2(x2, x3);
                  } else {
                    AtomicAdd2(&out_ptr[dst], x2, x3);
                  }
                }
              }
            }
          }
        }
      } else {
        const float gs = 64.0f * __ldg(&global_scale[e]);
#  pragma unroll
        for (int ms = 0; ms < kMSub; ++ms) {
          const int row0 = ms * 16 + mma_group;
          const int row1 = row0 + 8;
          const bool v0 = (row0 < tile_len);
          const bool v1 = (kTileM >= 16) && (row1 < tile_len);
          const int32_t p0 = pair_start + row0;
          const int32_t p1 = pair_start + row1;
          const float s0 = v0 ? (gs * __ldg(&A_scale[p0]) * __ldg(&active_pair_weight[p0])) : 0.0f;
          const float s1 = v1 ? (gs * __ldg(&A_scale[p1]) * __ldg(&active_pair_weight[p1])) : 0.0f;
          const int64_t r0_base =
              v0 ? (static_cast<int64_t>(__ldg(&active_pair_tok_id[p0])) * N + nb * 128 + nw * 32 + mma_t_in_g * 2) : 0;
          const int64_t r1_base =
              v1 ? (static_cast<int64_t>(__ldg(&active_pair_tok_id[p1])) * N + nb * 128 + nw * 32 + mma_t_in_g * 2) : 0;
#  pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            if (v0) AtomicAdd2(&out_ptr[r0_base + ni * 8], acc[ms][ni][0] * s0, acc[ms][ni][1] * s0);
            if constexpr (kTileM >= 16) {
              if (v1) AtomicAdd2(&out_ptr[r1_base + ni * 8], acc[ms][ni][2] * s1, acc[ms][ni][3] * s1);
            }
          }
        }
      }
    }
  }
#endif
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ===========================================================================
// Kernel 3: DecodeReduceSiluQuantKernel
//   Reads dequantized BF16/FP16 cache1 directly, 1 __syncthreads(), coalesced FP8 stores.
//   kElemsPerThread == 4 uses 64-bit uint2 loads & uint32 FP8x4 stores (halves SFU ops/thread).
// ===========================================================================
template <int kThreads, bool kSinglePass, int kElemsPerThread, typename T>
__global__ void __launch_bounds__(kThreads)
    DecodeReduceSiluQuantKernel(const T* __restrict__ cache1, const DecodeMoePlan* __restrict__ plan,
                                uint8_t* __restrict__ act2_fp8, float* __restrict__ act2_scale, int32_t inter_size,
                                float swiglu_limit, int32_t known_num_active) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  constexpr int kWarps = kThreads / 32;
  const int32_t n1 = inter_size * 2;
  const bool apply_limit = (swiglu_limit > 0.0f);
  // Dynamic routing needs the plan; otherwise defer the wait to the first row load.
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (known_num_active < 0) cudaGridDependencySynchronize();
#endif
  const int32_t num_active = (known_num_active >= 0) ? known_num_active : plan->num_active_pairs;
  const bool need_end_sync = (static_cast<int32_t>(gridDim.x) < num_active);

  for (int32_t p = blockIdx.x; p < num_active; p += gridDim.x) {
    const T* p_row = cache1 + static_cast<size_t>(p) * n1;
    float local_max = 0.0f;
    __shared__ float s_warp_max[kWarps];

#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    if (known_num_active >= 0 && p == static_cast<int32_t>(blockIdx.x)) cudaGridDependencySynchronize();
#endif
    if constexpr (sizeof(T) == 2 && kElemsPerThread == 4 && kSinglePass) {
      const uint2* gate_u2 = reinterpret_cast<const uint2*>(p_row);
      const uint2* up_u2 = reinterpret_cast<const uint2*>(p_row + inter_size);
      const int32_t vec4_elems = inter_size >> 2;
      float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

      if (tid < vec4_elems) {
        const uint2 g_u2 = __ldg(gate_u2 + tid);
        const uint2 u_u2 = __ldg(up_u2 + tid);
        const float2 g0 = Unpack2ToFloat(static_cast<T*>(nullptr), g_u2.x);
        const float2 g1 = Unpack2ToFloat(static_cast<T*>(nullptr), g_u2.y);
        const float2 u0 = Unpack2ToFloat(static_cast<T*>(nullptr), u_u2.x);
        const float2 u1 = Unpack2ToFloat(static_cast<T*>(nullptr), u_u2.y);
        float gx0 = g0.x, gy0 = g0.y, gx1 = g1.x, gy1 = g1.y;
        float ux0 = u0.x, uy0 = u0.y, ux1 = u1.x, uy1 = u1.y;
        if (apply_limit) {
          gx0 = fminf(gx0, swiglu_limit);
          gy0 = fminf(gy0, swiglu_limit);
          gx1 = fminf(gx1, swiglu_limit);
          gy1 = fminf(gy1, swiglu_limit);
          ux0 = fmaxf(fminf(ux0, swiglu_limit), -swiglu_limit);
          uy0 = fmaxf(fminf(uy0, swiglu_limit), -swiglu_limit);
          ux1 = fmaxf(fminf(ux1, swiglu_limit), -swiglu_limit);
          uy1 = fmaxf(fminf(uy1, swiglu_limit), -swiglu_limit);
        }
        v0.x = gx0 * __frcp_rn(1.0f + __expf(-gx0)) * ux0;
        v0.y = gy0 * __frcp_rn(1.0f + __expf(-gy0)) * uy0;
        v0.z = gx1 * __frcp_rn(1.0f + __expf(-gx1)) * ux1;
        v0.w = gy1 * __frcp_rn(1.0f + __expf(-gy1)) * uy1;
        local_max = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
      }

      local_max = WarpReduceMax(local_max);
      if (lane == 0) s_warp_max[warp_id] = local_max;
      __syncthreads();

      float block_max = 1e-30f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        block_max = fmaxf(block_max, s_warp_max[w]);
      }
      const float scale = block_max / 448.0f;
      const float inv_scale = __frcp_rn(scale);
      if (tid == 0) {
        act2_scale[p] = scale;
      }

      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act2_fp8 + static_cast<size_t>(p) * inter_size);
      if (tid < vec4_elems) {
        dst_u32[tid] = Float4ToFp8x4(v0.x * inv_scale, v0.y * inv_scale, v0.z * inv_scale, v0.w * inv_scale);
      }
    } else if constexpr (sizeof(T) == 2) {
      const uint4* gate_u4 = reinterpret_cast<const uint4*>(p_row);
      const uint4* up_u4 = reinterpret_cast<const uint4*>(p_row + inter_size);
      const int32_t vec8_elems = inter_size >> 3;  // inter_size is a multiple of 128

      float4 v0a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 v0b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 v1a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 v1b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

      auto calc_swiglu8 = [&](int32_t vi, float4& oa, float4& ob) {
        const uint4 g_u4 = __ldg(gate_u4 + vi);
        const uint4 u_u4 = __ldg(up_u4 + vi);
        const float2 g0 = Unpack2ToFloat(static_cast<T*>(nullptr), g_u4.x);
        const float2 g1 = Unpack2ToFloat(static_cast<T*>(nullptr), g_u4.y);
        const float2 g2 = Unpack2ToFloat(static_cast<T*>(nullptr), g_u4.z);
        const float2 g3 = Unpack2ToFloat(static_cast<T*>(nullptr), g_u4.w);
        const float2 u0 = Unpack2ToFloat(static_cast<T*>(nullptr), u_u4.x);
        const float2 u1 = Unpack2ToFloat(static_cast<T*>(nullptr), u_u4.y);
        const float2 u2 = Unpack2ToFloat(static_cast<T*>(nullptr), u_u4.z);
        const float2 u3 = Unpack2ToFloat(static_cast<T*>(nullptr), u_u4.w);

        float gx0 = g0.x, gy0 = g0.y, gx1 = g1.x, gy1 = g1.y;
        float gx2 = g2.x, gy2 = g2.y, gx3 = g3.x, gy3 = g3.y;
        float ux0 = u0.x, uy0 = u0.y, ux1 = u1.x, uy1 = u1.y;
        float ux2 = u2.x, uy2 = u2.y, ux3 = u3.x, uy3 = u3.y;
        if (apply_limit) {
          gx0 = fminf(gx0, swiglu_limit);
          gy0 = fminf(gy0, swiglu_limit);
          gx1 = fminf(gx1, swiglu_limit);
          gy1 = fminf(gy1, swiglu_limit);
          gx2 = fminf(gx2, swiglu_limit);
          gy2 = fminf(gy2, swiglu_limit);
          gx3 = fminf(gx3, swiglu_limit);
          gy3 = fminf(gy3, swiglu_limit);
          ux0 = fmaxf(fminf(ux0, swiglu_limit), -swiglu_limit);
          uy0 = fmaxf(fminf(uy0, swiglu_limit), -swiglu_limit);
          ux1 = fmaxf(fminf(ux1, swiglu_limit), -swiglu_limit);
          uy1 = fmaxf(fminf(uy1, swiglu_limit), -swiglu_limit);
          ux2 = fmaxf(fminf(ux2, swiglu_limit), -swiglu_limit);
          uy2 = fmaxf(fminf(uy2, swiglu_limit), -swiglu_limit);
          ux3 = fmaxf(fminf(ux3, swiglu_limit), -swiglu_limit);
          uy3 = fmaxf(fminf(uy3, swiglu_limit), -swiglu_limit);
        }
        oa.x = gx0 * __frcp_rn(1.0f + __expf(-gx0)) * ux0;
        oa.y = gy0 * __frcp_rn(1.0f + __expf(-gy0)) * uy0;
        oa.z = gx1 * __frcp_rn(1.0f + __expf(-gx1)) * ux1;
        oa.w = gy1 * __frcp_rn(1.0f + __expf(-gy1)) * uy1;
        ob.x = gx2 * __frcp_rn(1.0f + __expf(-gx2)) * ux2;
        ob.y = gy2 * __frcp_rn(1.0f + __expf(-gy2)) * uy2;
        ob.z = gx3 * __frcp_rn(1.0f + __expf(-gx3)) * ux3;
        ob.w = gy3 * __frcp_rn(1.0f + __expf(-gy3)) * uy3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(oa.x), fabsf(oa.y)), fmaxf(fabsf(oa.z), fabsf(oa.w))));
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(ob.x), fabsf(ob.y)), fmaxf(fabsf(ob.z), fabsf(ob.w))));
      };

      if (tid < vec8_elems) calc_swiglu8(tid, v0a, v0b);
      if constexpr (!kSinglePass) {
        if (tid + kThreads < vec8_elems) calc_swiglu8(tid + kThreads, v1a, v1b);
        for (int vi = tid + kThreads * 2; vi < vec8_elems; vi += kThreads) {
          float4 tmpa, tmpb;
          calc_swiglu8(vi, tmpa, tmpb);
        }
      }

      local_max = WarpReduceMax(local_max);
      if (lane == 0) s_warp_max[warp_id] = local_max;
      __syncthreads();

      float block_max = 1e-30f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        block_max = fmaxf(block_max, s_warp_max[w]);
      }
      const float scale = block_max / 448.0f;
      const float inv_scale = __frcp_rn(scale);
      if (tid == 0) {
        act2_scale[p] = scale;
      }

      uint2* dst_u2 = reinterpret_cast<uint2*>(act2_fp8 + static_cast<size_t>(p) * inter_size);
      if (tid < vec8_elems) {
        dst_u2[tid] =
            make_uint2(Float4ToFp8x4(v0a.x * inv_scale, v0a.y * inv_scale, v0a.z * inv_scale, v0a.w * inv_scale),
                       Float4ToFp8x4(v0b.x * inv_scale, v0b.y * inv_scale, v0b.z * inv_scale, v0b.w * inv_scale));
      }
      if constexpr (!kSinglePass) {
        if (tid + kThreads < vec8_elems) {
          dst_u2[tid + kThreads] =
              make_uint2(Float4ToFp8x4(v1a.x * inv_scale, v1a.y * inv_scale, v1a.z * inv_scale, v1a.w * inv_scale),
                         Float4ToFp8x4(v1b.x * inv_scale, v1b.y * inv_scale, v1b.z * inv_scale, v1b.w * inv_scale));
        }
        for (int vi = tid + kThreads * 2; vi < vec8_elems; vi += kThreads) {
          float4 ta, tb;
          calc_swiglu8(vi, ta, tb);
          dst_u2[vi] =
              make_uint2(Float4ToFp8x4(ta.x * inv_scale, ta.y * inv_scale, ta.z * inv_scale, ta.w * inv_scale),
                         Float4ToFp8x4(tb.x * inv_scale, tb.y * inv_scale, tb.z * inv_scale, tb.w * inv_scale));
        }
      }
    } else {
      const float4* gate_v4 = reinterpret_cast<const float4*>(p_row);
      const float4* up_v4 = reinterpret_cast<const float4*>(p_row + inter_size);
      const int32_t vec4_elems = inter_size >> 2;
      float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      auto calc_swiglu4 = [&](int32_t vi) -> float4 {
        const float4 g4 = __ldg(gate_v4 + vi);
        const float4 u4 = __ldg(up_v4 + vi);
        float gx = g4.x, ux = u4.x, gy = g4.y, uy = u4.y, gz = g4.z, uz = u4.z, gw = g4.w, uw = u4.w;
        if (apply_limit) {
          gx = fminf(gx, swiglu_limit);
          gy = fminf(gy, swiglu_limit);
          gz = fminf(gz, swiglu_limit);
          gw = fminf(gw, swiglu_limit);
          ux = fmaxf(fminf(ux, swiglu_limit), -swiglu_limit);
          uy = fmaxf(fminf(uy, swiglu_limit), -swiglu_limit);
          uz = fmaxf(fminf(uz, swiglu_limit), -swiglu_limit);
          uw = fmaxf(fminf(uw, swiglu_limit), -swiglu_limit);
        }
        const float ox = gx * __frcp_rn(1.0f + __expf(-gx)) * ux;
        const float oy = gy * __frcp_rn(1.0f + __expf(-gy)) * uy;
        const float oz = gz * __frcp_rn(1.0f + __expf(-gz)) * uz;
        const float ow = gw * __frcp_rn(1.0f + __expf(-gw)) * uw;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(ox), fabsf(oy)), fmaxf(fabsf(oz), fabsf(ow))));
        return make_float4(ox, oy, oz, ow);
      };
      if (tid < vec4_elems) v0 = calc_swiglu4(tid);
      if (tid + kThreads < vec4_elems) v1 = calc_swiglu4(tid + kThreads);
      for (int vi = tid + kThreads * 2; vi < vec4_elems; vi += kThreads) (void)calc_swiglu4(vi);

      local_max = WarpReduceMax(local_max);
      if (lane == 0) s_warp_max[warp_id] = local_max;
      __syncthreads();
      float block_max = 1e-30f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) block_max = fmaxf(block_max, s_warp_max[w]);
      const float scale = block_max / 448.0f;
      const float inv_scale = __frcp_rn(scale);
      if (tid == 0) act2_scale[p] = scale;
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act2_fp8 + static_cast<size_t>(p) * inter_size);
      if (tid < vec4_elems) {
        dst_u32[tid] = Float4ToFp8x4(v0.x * inv_scale, v0.y * inv_scale, v0.z * inv_scale, v0.w * inv_scale);
      }
      if (tid + kThreads < vec4_elems) {
        dst_u32[tid + kThreads] = Float4ToFp8x4(v1.x * inv_scale, v1.y * inv_scale, v1.z * inv_scale, v1.w * inv_scale);
      }
      for (int vi = tid + kThreads * 2; vi < vec4_elems; vi += kThreads) {
        const float4 o = calc_swiglu4(vi);
        dst_u32[vi] = Float4ToFp8x4(o.x * inv_scale, o.y * inv_scale, o.z * inv_scale, o.w * inv_scale);
      }
    }
    if (need_end_sync) {
      __syncthreads();
    }
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ===========================================================================
// Kernel 5: DecodeMulSumKernel (64 threads per 512-elem output slice of 1 token)
//   Batches all kTopk pair indices and pair_out uint4 loads in parallel before unpack/sum.
// ===========================================================================
template <typename OutT, int kStaticTopk>
__global__ void __launch_bounds__(64)
    DecodeMulSumKernel(OutT* output, const OutT* __restrict__ pair_out, const int32_t* __restrict__ tok_pair_idx,
                       int32_t N, int32_t topk) {
  if constexpr (sizeof(OutT) == 2) {
    const int32_t vec8_n = N >> 3;
    const int32_t tok = static_cast<int32_t>(blockIdx.y);
    const int32_t c8 = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
    if (c8 >= vec8_n) {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
      cudaTriggerProgrammaticLaunchCompletion();
#endif
      return;
    }

    const int32_t* tok_pairs = tok_pair_idx + static_cast<size_t>(tok) * topk;
    const uint4* pair_u4 = reinterpret_cast<const uint4*>(pair_out);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    if constexpr (kStaticTopk > 0) {
      int32_t ps[kStaticTopk];
#pragma unroll
      for (int k = 0; k < kStaticTopk; ++k) {
        ps[k] = __ldg(&tok_pairs[k]);
      }
      uint4 vs[kStaticTopk];
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int k = 0; k < kStaticTopk; ++k) {
        vs[k] = (ps[k] >= 0) ? __ldg(&pair_u4[static_cast<size_t>(ps[k]) * vec8_n + c8]) : z4;
      }
#pragma unroll
      for (int k = 0; k < kStaticTopk; ++k) {
        if (ps[k] >= 0) {
          const float2 f0 = Unpack2ToFloat(static_cast<OutT*>(nullptr), vs[k].x);
          const float2 f1 = Unpack2ToFloat(static_cast<OutT*>(nullptr), vs[k].y);
          const float2 f2 = Unpack2ToFloat(static_cast<OutT*>(nullptr), vs[k].z);
          const float2 f3 = Unpack2ToFloat(static_cast<OutT*>(nullptr), vs[k].w);
          s0 += f0.x;
          s1 += f0.y;
          s2 += f1.x;
          s3 += f1.y;
          s4 += f2.x;
          s5 += f2.y;
          s6 += f3.x;
          s7 += f3.y;
        }
      }
    } else {
      for (int32_t k = 0; k < topk; ++k) {
        const int32_t p = __ldg(&tok_pairs[k]);
        if (p >= 0) {
          const uint4 v = __ldg(&pair_u4[static_cast<size_t>(p) * vec8_n + c8]);
          const float2 f0 = Unpack2ToFloat(static_cast<OutT*>(nullptr), v.x);
          const float2 f1 = Unpack2ToFloat(static_cast<OutT*>(nullptr), v.y);
          const float2 f2 = Unpack2ToFloat(static_cast<OutT*>(nullptr), v.z);
          const float2 f3 = Unpack2ToFloat(static_cast<OutT*>(nullptr), v.w);
          s0 += f0.x;
          s1 += f0.y;
          s2 += f1.x;
          s3 += f1.y;
          s4 += f2.x;
          s5 += f2.y;
          s6 += f3.x;
          s7 += f3.y;
        }
      }
    }

    uint4 out_v;
    out_v.x = PackPairToU32(static_cast<OutT*>(nullptr), s0, s1);
    out_v.y = PackPairToU32(static_cast<OutT*>(nullptr), s2, s3);
    out_v.z = PackPairToU32(static_cast<OutT*>(nullptr), s4, s5);
    out_v.w = PackPairToU32(static_cast<OutT*>(nullptr), s6, s7);
    reinterpret_cast<uint4*>(output)[static_cast<size_t>(tok) * vec8_n + c8] = out_v;
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

inline uintptr_t AlignUpPtr(uintptr_t addr, size_t align) { return (addr + align - 1) & ~(align - 1); }

inline bool IsCurrentDeviceSm90() {
#if defined(HAS_SM90A)
  static std::atomic<int> cached[64];
  static const bool inited = []() {
    for (auto& v : cached) v.store(-1, std::memory_order_relaxed);
    return true;
  }();
  (void)inited;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    return false;
  }
  int val = cached[dev].load(std::memory_order_relaxed);
  if (val < 0) {
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    val = (major == 9 && minor == 0) ? 1 : 0;
    cached[dev].store(val, std::memory_order_relaxed);
  }
  return val == 1;
#else
  return false;
#endif
}

enum class DecodeGemmShapeKind {
  k128x128 = 0,
  k128x128_C3 = 1,
  k256x64 = 2,
  k256x128 = 3,
  k512x64 = 4,
  k128x64 = 5,
  k128x64_C3 = 6,
  k128x128_S5_C4 = 7,
  k128x64_S5_C4 = 8,
  k128x64_S5_C3 = 9,
  k256x64_S5_C3 = 10,
  k512x64_S5_C2 = 11,
  k512x64_S4_C3 = 12,
  k512x64_S3_C3 = 13,
  k128x128_S4_C5 = 14,
  k128x128_S3_C6 = 15,
  k384x128_S3_C2 = 16,
  k512x64_S4_C2 = 17,
  k256x128_S4 = 18,
};

inline void FillShapeMeta(DecodeGemmShapeKind kind, int32_t tile_m, int32_t sm_count, int32_t& out_bn, int32_t& out_bk,
                          int32_t& out_pblocks) {
  switch (kind) {
    case DecodeGemmShapeKind::k128x128:
      out_bn = 128;
      out_bk = 128;
      out_pblocks = sm_count * 4;
      break;
    case DecodeGemmShapeKind::k128x128_C3:
      out_bn = 128;
      out_bk = 128;
      out_pblocks = sm_count * 3;
      break;
    case DecodeGemmShapeKind::k256x64:
      out_bn = 256;
      out_bk = 64;
      out_pblocks = (tile_m == 8) ? (sm_count * 3) : (sm_count * 2);
      break;
    case DecodeGemmShapeKind::k256x128:
    case DecodeGemmShapeKind::k256x128_S4:
      out_bn = 256;
      out_bk = 128;
      out_pblocks = (tile_m == 8) ? (sm_count * 3) : (sm_count * 2);
      break;
    case DecodeGemmShapeKind::k512x64:
    case DecodeGemmShapeKind::k512x64_S5_C2:
    case DecodeGemmShapeKind::k512x64_S4_C2:
      out_bn = 512;
      out_bk = 64;
      out_pblocks = sm_count * 2;
      break;
    case DecodeGemmShapeKind::k512x64_S4_C3:
    case DecodeGemmShapeKind::k512x64_S3_C3:
      out_bn = 512;
      out_bk = 64;
      out_pblocks = sm_count * 3;
      break;
    case DecodeGemmShapeKind::k128x64:
    case DecodeGemmShapeKind::k128x64_S5_C4:
      out_bn = 128;
      out_bk = 64;
      out_pblocks = sm_count * 4;
      break;
    case DecodeGemmShapeKind::k128x64_C3:
    case DecodeGemmShapeKind::k128x64_S5_C3:
      out_bn = 128;
      out_bk = 64;
      out_pblocks = sm_count * 3;
      break;
    case DecodeGemmShapeKind::k128x128_S5_C4:
      out_bn = 128;
      out_bk = 128;
      out_pblocks = sm_count * 4;
      break;
    case DecodeGemmShapeKind::k128x128_S4_C5:
      out_bn = 128;
      out_bk = 128;
      out_pblocks = sm_count * 5;
      break;
    case DecodeGemmShapeKind::k128x128_S3_C6:
      out_bn = 128;
      out_bk = 128;
      out_pblocks = sm_count * 6;
      break;
    case DecodeGemmShapeKind::k384x128_S3_C2:
      out_bn = 384;
      out_bk = 128;
      out_pblocks = sm_count * 2;
      break;
    case DecodeGemmShapeKind::k256x64_S5_C3:
      out_bn = 256;
      out_bk = 64;
      out_pblocks = (tile_m == 8) ? (sm_count * 3) : (sm_count * 2);
      break;
  }
}

inline int32_t EstDecodeUniqueExperts(int32_t est_active, int32_t num_experts, bool has_expert_bias) {
  if (est_active <= 0) return 1;
  if (!has_expert_bias) {
    return std::min<int32_t>(num_experts, est_active);
  }
  const int32_t est = (est_active <= 24) ? est_active : (24 + (est_active - 24) / 2);
  return std::min<int32_t>(num_experts, std::max<int32_t>(1, est));
}

inline void SelectDecodeGemmShape(bool is_gemm1, int32_t N, int32_t K, int32_t tile_m, int32_t est_active,
                                  int32_t num_experts, bool has_expert_bias, int32_t sm_count, bool is_sm90,
                                  DecodeGemmShapeKind& out_kind, int32_t& out_bn, int32_t& out_bk,
                                  int32_t& out_pblocks) {
  // Estimate unique active tiles under uniform vs bias-weighted routing.
  const int32_t est_unique_experts = EstDecodeUniqueExperts(est_active, num_experts, has_expert_bias);
  const int32_t est_tiles = std::max(est_unique_experts, (est_active + tile_m - 1) / tile_m);
#if defined(HAS_SM90A)
  // Short non-128-aligned K (e.g. inter_size=576 in DSv4.1 TP4 GEMM2: N=5120, K=576):
  //   - For TileM<=8: 512x64_S3_C3 (pblocks=sm_count*3, 53.8KB SMEM) cuts A/metadata traffic 4x vs BN=128
  //     and outperforms S4_C3 (71.7KB SMEM) across M=6..170 with lower SMEM pressure.
  //   - For TileM=16: 512x64_S3_C3/S4_C3 spills 32-48B, so keep 512x64_S5_C2 (STACK:0) at large M
  //     and 128x64_S5_C4 for smaller M.
  if (is_sm90 && (K % 128 != 0)) {
    if (tile_m <= 8) {
      if ((N % 512 == 0) && (K % 64 == 0)) {
        out_kind = DecodeGemmShapeKind::k512x64_S3_C3;
        out_bn = 512;
        out_bk = 64;
        out_pblocks = sm_count * 3;
      } else {
        out_kind = DecodeGemmShapeKind::k128x64_S5_C4;
        out_bn = 128;
        out_bk = 64;
        out_pblocks = sm_count * 4;
      }
    } else if (tile_m <= 16) {
      if ((N % 512 == 0) && (K % 64 == 0) &&
          ((est_active >= 700 && static_cast<int64_t>(est_tiles) * (N / 512) >= static_cast<int64_t>(sm_count) * 20) ||
           est_active >= 900)) {
        out_kind = DecodeGemmShapeKind::k512x64_S5_C2;
        out_bn = 512;
        out_bk = 64;
        out_pblocks = sm_count * 2;
      } else {
        out_kind = DecodeGemmShapeKind::k128x64_S5_C4;
        out_bn = 128;
        out_bk = 64;
        out_pblocks = sm_count * 4;
      }
    } else {
      out_kind = DecodeGemmShapeKind::k128x64_C3;
      out_bn = 128;
      out_bk = 64;
      out_pblocks = sm_count * 3;
    }
    return;
  }
  if (is_sm90 && tile_m <= 16) {
    // 512x64_S5_C2 (5 stages, 2 WGs, 256T, 2 CTAs/SM, REG:118 STACK:0) for 128-aligned large-N GEMMs.
    if ((N % 512 == 0) && (K % 128 == 0) &&
        ((static_cast<int64_t>(est_tiles) * (N / 512) >= 64 && N <= 2048) ||
         (static_cast<int64_t>(est_tiles) * (N / 512) >= static_cast<int64_t>(sm_count) * 2) ||
         (N >= 4096 && est_tiles >= 16))) {
      out_kind = DecodeGemmShapeKind::k512x64_S5_C2;
      out_bn = 512;
      out_bk = 64;
      out_pblocks = sm_count * 2;
      return;
    }
    // 384x128_S3_C2 (3 stages, 3 WGs, 384T, 2 CTAs/SM, REG:79 STACK:0) for 384-aligned GEMM1 (e.g. N=1152, K=5120):
    // reduces A/metadata traffic 3x vs BN=128 once MN waves fill >= 1.5*sm_count.
    if (is_gemm1 && (N % 384 == 0) && (K % 128 == 0) &&
        (static_cast<int64_t>(est_tiles) * (N / 384) >= (static_cast<int64_t>(sm_count) * 3 + 1) / 2)) {
      out_kind = DecodeGemmShapeKind::k384x128_S3_C2;
      out_bn = 384;
      out_bk = 128;
      out_pblocks = sm_count * 2;
      return;
    }
    // 256x128 (2 WGs, 256 threads, C3 for TileM=8, C2 for TileM=16): 128B swizzle + fewer K chunks + high reuse.
    if ((N % 256 == 0) && (K % 128 == 0) && (K >= 2048 || N >= 4096) &&
        (static_cast<int64_t>(est_tiles) * (N / 256) >= sm_count)) {
      out_kind = DecodeGemmShapeKind::k256x128;
      out_bn = 256;
      out_bk = 128;
      out_pblocks = (tile_m == 8) ? (sm_count * 3) : (sm_count * 2);
      return;
    }
    // 256x64 (2 WGs, 256 threads, C3 for TileM=8, C2 for TileM=16)
    if ((N % 256 == 0) && (K % 64 == 0) && (N >= 2048) && (static_cast<int64_t>(est_tiles) * (N / 256) >= sm_count)) {
      out_kind = DecodeGemmShapeKind::k256x64;
      out_bn = 256;
      out_bk = 64;
      out_pblocks = (tile_m == 8) ? (sm_count * 3) : (sm_count * 2);
      return;
    }
    // Small-M / bandwidth-bound GEMM1 fallback: 128x128 (S4, 4 CTAs/SM) wins at very low M (<= 48 pairs);
    // above 288 pairs, 128x128_S5_C4 (4 CTAs/SM) wins.
    out_bn = 128;
    out_bk = 128;
    out_pblocks = sm_count * 4;
    if (is_gemm1 && est_active <= 288) {
      out_kind = DecodeGemmShapeKind::k128x128;
    } else {
      out_kind = DecodeGemmShapeKind::k128x128_S5_C4;
    }
    return;
  }
#endif
  (void)is_sm90;
  if (tile_m <= 16) {
    out_kind = (K % 128 != 0) ? DecodeGemmShapeKind::k128x64 : DecodeGemmShapeKind::k128x128;
    out_bn = 128;
    out_bk = (K % 128 != 0) ? 64 : 128;
    out_pblocks = sm_count * 4;
  } else {
    out_kind = (K % 128 != 0) ? DecodeGemmShapeKind::k128x64_C3 : DecodeGemmShapeKind::k128x128_C3;
    out_bn = 128;
    out_bk = (K % 128 != 0) ? 64 : 128;
    out_pblocks = sm_count * 3;
  }
}

template <int kTileM, int kBlockN, int kBlockK, int kStages, int kMinBlocksPerSm, int kNumWarpgroups, bool kIsGemm1,
          bool kWritePairOut, typename OutT>
void LaunchOneGemmKernel(bool is_sm90, int32_t pblocks, const uint8_t* A_fp8, const float* A_scale, const uint4* W_u4,
                         const uint8_t* W_scale, const float* global_scale, const DecodeMoePlan* plan,
                         const int32_t* active_pair_tok_id, const float* active_pair_weight, const int32_t* tile_expert,
                         const int32_t* tile_pair_start, const int32_t* tile_pair_len, OutT* out_ptr, int32_t N,
                         int32_t K, cudaStream_t stream) {
  size_t smem_bytes = 0;
  if (is_sm90) {
    smem_bytes = sizeof(DecodeSmemStage<kTileM, kBlockN, kBlockK>) * kStages;
    if (smem_bytes > 48u * 1024u) {
      static std::atomic<uint64_t> configured_mask{0};
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        const uint64_t bit = 1ULL << dev;
        if ((configured_mask.load(std::memory_order_relaxed) & bit) == 0) {
          cudaFuncSetAttribute(DecodeWfp4Afp8GemmKernel<kTileM, kBlockN, kBlockK, kStages, kMinBlocksPerSm,
                                                        kNumWarpgroups, kIsGemm1, kWritePairOut, OutT>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
          configured_mask.fetch_or(bit, std::memory_order_relaxed);
        }
      }
    }
  }
  constexpr auto kernel = DecodeWfp4Afp8GemmKernel<kTileM, kBlockN, kBlockK, kStages, kMinBlocksPerSm, kNumWarpgroups,
                                                   kIsGemm1, kWritePairOut, OutT>;
  LAUNCH_KERNEL_WITH_PDL(kernel, pblocks, 128 * kNumWarpgroups, smem_bytes, stream, A_fp8, A_scale, W_u4, W_scale,
                         global_scale, plan, active_pair_tok_id, active_pair_weight, tile_expert, tile_pair_start,
                         tile_pair_len, out_ptr, N, K);
}

template <bool kIsGemm1, bool kWritePairOut, typename OutT>
void DispatchGemmKernel(DecodeGemmShapeKind kind, bool is_sm90, int32_t tile_m, int32_t pblocks, const uint8_t* A_fp8,
                        const float* A_scale, const uint4* W_u4, const uint8_t* W_scale, const float* global_scale,
                        const DecodeMoePlan* plan, const int32_t* active_pair_tok_id, const float* active_pair_weight,
                        const int32_t* tile_expert, const int32_t* tile_pair_start, const int32_t* tile_pair_len,
                        OutT* out_ptr, int32_t N, int32_t K, cudaStream_t stream) {
  switch (kind) {
    case DecodeGemmShapeKind::k512x64:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 512, 64, 3, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 512, 64, 3, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k256x128:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 256, 128, 3, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 256, 128, 3, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k256x64:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 256, 64, 3, 3, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 256, 64, 3, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x64:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 64, 4, 4, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 128, 64, 4, 4, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x64_C3:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 64, 4, 3, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else if (tile_m == 16) {
        LaunchOneGemmKernel<16, 128, 64, 4, 3, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<32, 128, 64, 4, 3, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x128:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 128, 4, 4, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 128, 128, 4, 4, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x128_S5_C4:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 128, 5, 4, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 128, 128, 5, 4, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x64_S5_C4:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 64, 5, 4, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 128, 64, 5, 4, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x64_S5_C3:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 64, 5, 3, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 128, 64, 5, 3, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k256x64_S5_C3:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 256, 64, 5, 3, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 256, 64, 5, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k512x64_S5_C2:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 512, 64, 5, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 512, 64, 5, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k512x64_S4_C3:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 512, 64, 4, 3, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 512, 64, 4, 3, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k512x64_S3_C3:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 512, 64, 3, 3, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 512, 64, 3, 3, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x128_S4_C5:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 128, 4, 5, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 128, 128, 4, 5, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x128_S3_C6:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 128, 3, 6, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 128, 128, 3, 6, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k384x128_S3_C2:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 384, 128, 3, 2, 3, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 384, 128, 3, 2, 3, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k512x64_S4_C2:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 512, 64, 4, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 512, 64, 4, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k256x128_S4:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 256, 128, 4, 3, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<16, 256, 128, 4, 2, 2, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
    case DecodeGemmShapeKind::k128x128_C3:
    default:
      if (tile_m == 8) {
        LaunchOneGemmKernel<8, 128, 128, 4, 3, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else if (tile_m == 16) {
        LaunchOneGemmKernel<16, 128, 128, 4, 3, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      } else {
        LaunchOneGemmKernel<32, 128, 128, 4, 3, 1, kIsGemm1, kWritePairOut, OutT>(
            is_sm90, pblocks, A_fp8, A_scale, W_u4, W_scale, global_scale, plan, active_pair_tok_id, active_pair_weight,
            tile_expert, tile_pair_start, tile_pair_len, out_ptr, N, K, stream);
      }
      break;
  }
}

struct DecodeResolvedConfig {
  int32_t tile_m = 8;
  int32_t tile_m2 = 8;
  int32_t denom = 1;
  int32_t est_active = 0;
  bool is_sm90 = false;
  DecodeGemmShapeKind kind1 = DecodeGemmShapeKind::k128x128;
  DecodeGemmShapeKind kind2 = DecodeGemmShapeKind::k128x128;
  int32_t bn1 = 128, bk1 = 128, pblocks1 = 312;
  int32_t bn2 = 128, bk2 = 128, pblocks2 = 312;
  size_t cache1_bytes_aligned = 0;
  size_t scratch_avail_bytes = 0;
  bool gemm2_use_mulsum = false;
};

template <typename T>
inline bool IsDecodeAbsorbSharedActive(const DecodeMoeLaunchParams<T>& p) {
  return p.absorb_shared_expert && (p.ep_size <= 1) && (p.local_expert_start == 0) &&
         (p.num_experts + 1 <= kDecodeMoeMaxExperts);
}

template <typename T>
inline DecodeResolvedConfig ResolveDecodeConfig(const DecodeMoeLaunchParams<T>& p, uintptr_t partials_addr) {
  DecodeResolvedConfig cfg;
  const bool eff_absorb = IsDecodeAbsorbSharedActive(p);
  const int32_t active_experts = eff_absorb ? (p.num_experts + 1) : p.num_experts;
  const int32_t eff_topk = eff_absorb ? (p.topk + 1) : p.topk;
  const int32_t n1 = p.inter_size * 2;
  const int32_t k1 = p.hidden_size;
  const int32_t n2 = p.hidden_size;
  const int32_t k2 = p.inter_size;
  const int32_t sm_count = std::max(1, p.sm_count);
  cfg.tile_m = (p.force_tile_m > 0)
                   ? p.force_tile_m
                   : SelectDecodeTileM(p.total_tokens, eff_topk, active_experts, p.ep_size, p.has_expert_bias);
  cfg.tile_m2 = (p.force_tile_m2 > 0)
                    ? p.force_tile_m2
                    : SelectDecodeTileMForGemm2(p.total_tokens, eff_topk, active_experts, p.ep_size, p.has_expert_bias);
  cfg.denom = std::max<int32_t>(1, p.ep_size);
  cfg.est_active = (p.total_tokens * eff_topk + cfg.denom - 1) / cfg.denom;
  cfg.is_sm90 = IsCurrentDeviceSm90();

  SelectDecodeGemmShape(true, n1, k1, cfg.tile_m, cfg.est_active, active_experts, p.has_expert_bias, sm_count,
                        cfg.is_sm90, cfg.kind1, cfg.bn1, cfg.bk1, cfg.pblocks1);
  if (p.force_kind1 >= 0) {
    cfg.kind1 = static_cast<DecodeGemmShapeKind>(p.force_kind1);
    FillShapeMeta(cfg.kind1, cfg.tile_m, sm_count, cfg.bn1, cfg.bk1, cfg.pblocks1);
  }
  SelectDecodeGemmShape(false, n2, k2, cfg.tile_m2, cfg.est_active, active_experts, p.has_expert_bias, sm_count,
                        cfg.is_sm90, cfg.kind2, cfg.bn2, cfg.bk2, cfg.pblocks2);
  if (p.force_kind2 >= 0) {
    cfg.kind2 = static_cast<DecodeGemmShapeKind>(p.force_kind2);
    FillShapeMeta(cfg.kind2, cfg.tile_m2, sm_count, cfg.bn2, cfg.bk2, cfg.pblocks2);
  }

  const int32_t total_pairs_cap = p.total_tokens * eff_topk;
  const uintptr_t scratch_end = reinterpret_cast<uintptr_t>(p.scratch_base) + p.scratch_bytes;
  cfg.scratch_avail_bytes = (scratch_end > partials_addr) ? (scratch_end - partials_addr) : 0;
  const size_t cache1_bytes_raw = static_cast<size_t>(total_pairs_cap) * n1 * sizeof(T);
  cfg.cache1_bytes_aligned = (cache1_bytes_raw + 255) & ~size_t(255);
  const size_t pair_out_bytes = static_cast<size_t>(total_pairs_cap) * n2 * sizeof(T);

  const int32_t est_unique_experts = EstDecodeUniqueExperts(cfg.est_active, active_experts, p.has_expert_bias);
  const int32_t est_tiles2 = std::max<int32_t>(est_unique_experts, (cfg.est_active + cfg.tile_m2 - 1) / cfg.tile_m2);
  const bool pair_out_supported = cfg.is_sm90 && (sizeof(T) == 2) && (n2 % 128 == 0) &&
                                  ((reinterpret_cast<uintptr_t>(p.output) & 15u) == 0) && (eff_topk <= 16) &&
                                  (cfg.scratch_avail_bytes >= cfg.cache1_bytes_aligned + pair_out_bytes);
  const bool mulsum_supported = pair_out_supported && k2 / cfg.bk2 <= 16;
  if (p.force_mulsum == 0) {
    cfg.gemm2_use_mulsum = false;
  } else if (p.force_mulsum > 0) {
    cfg.gemm2_use_mulsum = mulsum_supported;
  } else {
    // Direct RedGlobalAddU32 avoids pair_out GMEM writes + MulSum read/add kernel overhead.
    // On SM90, keep direct reduction active through decode active pairs <= 1600 (~M<=256 topk=6/7).
    constexpr int32_t kMulSumMinActivePairs = 1600;
    cfg.gemm2_use_mulsum = mulsum_supported && (cfg.est_active > kMulSumMinActivePairs) &&
                           (static_cast<int64_t>(est_tiles2) * (n2 / cfg.bn2) >= static_cast<int64_t>(sm_count) * 2);
  }
  if (p.shared_output != nullptr && p.force_mulsum > 0) cfg.gemm2_use_mulsum = pair_out_supported;
  return cfg;
}

}  // namespace

template <typename T>
bool LaunchHummingWfp4Afp8DecodeMoe(const DecodeMoeLaunchParams<T>& p, cudaStream_t stream) {
  if (p.total_tokens <= 0 || p.hidden_size <= 0 || p.inter_size <= 0 || p.num_experts <= 0 || p.topk <= 0) {
    return false;
  }
  if (p.absorb_shared_expert && !IsDecodeAbsorbSharedActive(p)) {
    return false;
  }
  if (p.scratch_base == nullptr) {
    std::fprintf(stderr, "[LaunchHummingWfp4Afp8DecodeMoe] null scratch_base; skipping launch.\n");
    return false;
  }

  if (p.shared_output != nullptr) {
    if constexpr (sizeof(T) != 2) return false;
    if (p.output == nullptr || (reinterpret_cast<uintptr_t>(p.output) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(p.shared_output) & 15u) != 0 || p.hidden_size % 128 != 0 || p.topk > 16 ||
        p.total_tokens > kDecodeMoeMaxTokens)
      return false;
  }

  const bool eff_absorb = IsDecodeAbsorbSharedActive(p);
  const int32_t routed_experts = p.num_experts;
  const int32_t active_experts = eff_absorb ? (routed_experts + 1) : routed_experts;
  const int32_t routed_topk = p.topk;
  const int32_t eff_topk = eff_absorb ? (routed_topk + 1) : routed_topk;
  const size_t max_pairs = static_cast<size_t>(std::min<int32_t>(kDecodeMoeMaxPairs, p.total_tokens * eff_topk));
  uintptr_t cur = AlignUpPtr(reinterpret_cast<uintptr_t>(p.scratch_base), 256);

  DecodeMoePlan* plan = reinterpret_cast<DecodeMoePlan*>(cur);
  cur = AlignUpPtr(cur + sizeof(DecodeMoePlan), 256);

  int32_t* active_pair_tok_id = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  int32_t* active_pair_expert_id = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  float* active_pair_weight = reinterpret_cast<float*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(float), 256);

  int32_t* tile_expert = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  int32_t* tile_pair_start = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  int32_t* tile_pair_len = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  int32_t* tile_expert2 = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  int32_t* tile_pair_start2 = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  int32_t* tile_pair_len2 = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  float* act2_scale = reinterpret_cast<float*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(float), 256);

  int32_t* scratch_topk_ids = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  float* scratch_topk_weights = reinterpret_cast<float*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(float), 256);

  int32_t* tok_pair_idx = reinterpret_cast<int32_t*>(cur);
  cur = AlignUpPtr(cur + max_pairs * sizeof(int32_t), 256);

  const uintptr_t partials_addr = AlignUpPtr(cur, 256);
  T* cache1_out = reinterpret_cast<T*>(partials_addr);

  uint8_t* act1_fp8 = reinterpret_cast<uint8_t*>(p.fp8_activation);
  uint8_t* act2_fp8 = reinterpret_cast<uint8_t*>(p.fp8_activation);
  float* act1_scale = p.fp8_scales;

  const int32_t n1 = p.inter_size * 2;
  const int32_t k1 = p.hidden_size;
  const int32_t n2 = p.hidden_size;
  const int32_t k2 = p.inter_size;
  const int32_t sm_count = std::max(1, p.sm_count);
  const DecodeResolvedConfig cfg = ResolveDecodeConfig(p, partials_addr);
  const int32_t tile_m = cfg.tile_m;
  const int32_t tile_m2 = cfg.tile_m2;
  const int32_t denom = cfg.denom;
  const bool is_sm90 = cfg.is_sm90;
  const DecodeGemmShapeKind kind1 = cfg.kind1;
  const DecodeGemmShapeKind kind2 = cfg.kind2;
  const int32_t bn1 = cfg.bn1, bk1 = cfg.bk1, pblocks1 = cfg.pblocks1;
  const int32_t bn2 = cfg.bn2, bk2 = cfg.bk2, pblocks2 = cfg.pblocks2;
  const int32_t total_pairs_cap = p.total_tokens * eff_topk;
  const size_t scratch_avail_bytes = cfg.scratch_avail_bytes;
  const size_t cache1_bytes_aligned = cfg.cache1_bytes_aligned;
  const bool gemm2_use_mulsum = cfg.gemm2_use_mulsum;

  const uintptr_t scratch_base_addr = reinterpret_cast<uintptr_t>(p.scratch_base);
  const size_t meta_used_bytes = static_cast<size_t>(partials_addr - scratch_base_addr);
  if (p.scratch_bytes <= meta_used_bytes || scratch_avail_bytes < cache1_bytes_aligned) {
    std::fprintf(stderr,
                 "[LaunchHummingWfp4Afp8DecodeMoe] scratch_bytes=%zu too small (avail_after_meta=%zu, "
                 "required_cache1=%zu, tokens=%d, eff_topk=%d, inter_size=%d); skipping launch to prevent OOB write.\n",
                 p.scratch_bytes, scratch_avail_bytes, cache1_bytes_aligned, p.total_tokens, eff_topk, p.inter_size);
    return false;
  }

  const size_t pair_out_bytes = static_cast<size_t>(total_pairs_cap) * n2 * sizeof(T);
  const int32_t sk_mode1 = (p.force_sk_mode1 >= 0) ? p.force_sk_mode1 : (is_sm90 ? 5 : 1);
  // Pure DP on pair_out (STG.128, zero REDG, zero pair_out zeroing) vs Stream-K on pair_out (sk_mode=5).
  const int32_t sk_mode2 =
      (p.force_sk_mode2 >= 0) ? p.force_sk_mode2 : (gemm2_use_mulsum ? 3 : ((k2 / bk2 <= 12) ? 2 : 4));
  const bool gemm2_needs_zero = gemm2_use_mulsum && (sk_mode2 != 3);
  const size_t req_zero_bytes = cache1_bytes_aligned + (gemm2_needs_zero ? pair_out_bytes : 0);

  const size_t total_zero_bytes = std::min(scratch_avail_bytes, req_zero_bytes);
  const size_t zero_vec4 = total_zero_bytes >> 4;

  // 1. Prep (+ optional fused gating & EP map) + Quantize hidden_states + Zero workspace
  if (p.evt_prep_start) cudaEventRecord(p.evt_prep_start, stream);
  const int32_t num_global_experts = routed_experts * denom;
  const bool compact512_fast = (active_experts <= 512 && total_pairs_cap <= 4096);
  const bool compact512_256 = (active_experts <= 512 && total_pairs_cap <= 1024);
  const bool can_gate = (p.gating_output != nullptr && num_global_experts <= 512 && routed_topk <= 16 &&
                         eff_topk <= 16 && p.total_tokens <= kDecodeMoeMaxTokens);
  const int32_t gate_single_max_m = (p.force_single_prep_max_m > 0) ? p.force_single_prep_max_m : 16;
  const bool single_prep512 = (active_experts <= 512 && total_pairs_cap <= 1024 &&
                               (can_gate ? (p.total_tokens <= gate_single_max_m) : (p.total_tokens <= 64)));
  int32_t* mulsum_pair_idx = gemm2_use_mulsum ? tok_pair_idx : nullptr;
  const uintptr_t out_begin = reinterpret_cast<uintptr_t>(p.output);
  const uintptr_t out_end = out_begin + static_cast<size_t>(p.total_tokens) * p.hidden_size * sizeof(T);
  const uintptr_t gate_begin = reinterpret_cast<uintptr_t>(p.gating_output);
  const size_t gate_elem_bytes = p.gating_is_fp32 ? sizeof(float) : sizeof(T);
  const uintptr_t gate_end = gate_begin + static_cast<size_t>(p.total_tokens) * num_global_experts * gate_elem_bytes;
  // Defer output initialization when it overlaps gating_output and GEMM2 reduces directly
  // until after the fused gate finishes reading gating_output so parallel CTAs/warps cannot overwrite logits.
  const bool out_overlaps_gate =
      can_gate && !gemm2_use_mulsum && (p.output != nullptr) && (out_begin < gate_end) && (gate_begin < out_end);
  const bool skip_output_init_in_prep = gemm2_use_mulsum || out_overlaps_gate;
  const T* init_shared_output = gemm2_use_mulsum ? nullptr : p.shared_output;
  if (single_prep512) {
    const int prep_blocks = std::max(2, sm_count);
    if (can_gate && skip_output_init_in_prep) {
      constexpr auto kernel = DecodeSinglePrep512Kernel<T, true, true>;
      LAUNCH_KERNEL_WITH_PDL(
          kernel, prep_blocks, 512, 0, stream, p.hidden_states, p.output, init_shared_output, p.topk_ids,
          p.topk_weights, p.gating_output, p.gating_is_fp32, p.e_score_bias, p.renormalize, p.routed_scaling_factor,
          act1_fp8, act1_scale, cache1_out, plan, active_pair_tok_id, active_pair_expert_id, active_pair_weight,
          tile_expert, tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2, mulsum_pair_idx,
          p.total_tokens, p.hidden_size, p.inter_size, active_experts, routed_topk, eff_absorb, p.ep_size,
          p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2, sk_mode1, sk_mode2, zero_vec4);
    } else if (can_gate) {
      constexpr auto kernel = DecodeSinglePrep512Kernel<T, true, false>;
      LAUNCH_KERNEL_WITH_PDL(
          kernel, prep_blocks, 512, 0, stream, p.hidden_states, p.output, init_shared_output, p.topk_ids,
          p.topk_weights, p.gating_output, p.gating_is_fp32, p.e_score_bias, p.renormalize, p.routed_scaling_factor,
          act1_fp8, act1_scale, cache1_out, plan, active_pair_tok_id, active_pair_expert_id, active_pair_weight,
          tile_expert, tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2, mulsum_pair_idx,
          p.total_tokens, p.hidden_size, p.inter_size, active_experts, routed_topk, eff_absorb, p.ep_size,
          p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2, sk_mode1, sk_mode2, zero_vec4);
    } else if (skip_output_init_in_prep) {
      constexpr auto kernel = DecodeSinglePrep512Kernel<T, false, true>;
      LAUNCH_KERNEL_WITH_PDL(
          kernel, prep_blocks, 512, 0, stream, p.hidden_states, p.output, init_shared_output, p.topk_ids,
          p.topk_weights, nullptr, p.gating_is_fp32, p.e_score_bias, p.renormalize, p.routed_scaling_factor, act1_fp8,
          act1_scale, cache1_out, plan, active_pair_tok_id, active_pair_expert_id, active_pair_weight, tile_expert,
          tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2, mulsum_pair_idx,
          p.total_tokens, p.hidden_size, p.inter_size, active_experts, routed_topk, eff_absorb, p.ep_size,
          p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2, sk_mode1, sk_mode2, zero_vec4);
    } else {
      constexpr auto kernel = DecodeSinglePrep512Kernel<T, false, false>;
      LAUNCH_KERNEL_WITH_PDL(
          kernel, prep_blocks, 512, 0, stream, p.hidden_states, p.output, init_shared_output, p.topk_ids,
          p.topk_weights, nullptr, p.gating_is_fp32, p.e_score_bias, p.renormalize, p.routed_scaling_factor, act1_fp8,
          act1_scale, cache1_out, plan, active_pair_tok_id, active_pair_expert_id, active_pair_weight, tile_expert,
          tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2, mulsum_pair_idx,
          p.total_tokens, p.hidden_size, p.inter_size, active_experts, routed_topk, eff_absorb, p.ep_size,
          p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2, sk_mode1, sk_mode2, zero_vec4);
    }
  } else if (can_gate) {
    const int gate_blocks = p.total_tokens + sm_count;
    if (skip_output_init_in_prep) {
      constexpr auto kernel = DecodeFastGateQuantZeroKernel<T, true>;
      LAUNCH_KERNEL_WITH_PDL(kernel, gate_blocks, 256, 0, stream, p.hidden_states, p.output, init_shared_output,
                             p.gating_output, p.gating_is_fp32, p.e_score_bias, p.renormalize, p.routed_scaling_factor,
                             act1_fp8, act1_scale, cache1_out, scratch_topk_ids, scratch_topk_weights, p.total_tokens,
                             p.hidden_size, num_global_experts, routed_topk, zero_vec4);
    } else {
      constexpr auto kernel = DecodeFastGateQuantZeroKernel<T, false>;
      LAUNCH_KERNEL_WITH_PDL(kernel, gate_blocks, 256, 0, stream, p.hidden_states, p.output, init_shared_output,
                             p.gating_output, p.gating_is_fp32, p.e_score_bias, p.renormalize, p.routed_scaling_factor,
                             act1_fp8, act1_scale, cache1_out, scratch_topk_ids, scratch_topk_weights, p.total_tokens,
                             p.hidden_size, num_global_experts, routed_topk, zero_vec4);
    }
    if (compact512_fast) {
      if (total_pairs_cap <= 1024) {
        constexpr auto kernel = DecodeFastPrep512Kernel<2>;
        LAUNCH_KERNEL_WITH_PDL(kernel, 1, 512, 0, stream, scratch_topk_ids, scratch_topk_weights, plan,
                               active_pair_tok_id, active_pair_expert_id, active_pair_weight, tile_expert,
                               tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2,
                               mulsum_pair_idx, p.total_tokens, p.hidden_size, p.inter_size, active_experts,
                               routed_topk, eff_absorb, p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2,
                               bk2, pblocks2, sk_mode1, sk_mode2);
      } else if (total_pairs_cap <= 2048) {
        constexpr auto kernel = DecodeFastPrep512Kernel<4>;
        LAUNCH_KERNEL_WITH_PDL(kernel, 1, 512, 0, stream, scratch_topk_ids, scratch_topk_weights, plan,
                               active_pair_tok_id, active_pair_expert_id, active_pair_weight, tile_expert,
                               tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2,
                               mulsum_pair_idx, p.total_tokens, p.hidden_size, p.inter_size, active_experts,
                               routed_topk, eff_absorb, p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2,
                               bk2, pblocks2, sk_mode1, sk_mode2);
      } else {
        constexpr auto kernel = DecodeFastPrep512Kernel<8>;
        LAUNCH_KERNEL_WITH_PDL(kernel, 1, 512, 0, stream, scratch_topk_ids, scratch_topk_weights, plan,
                               active_pair_tok_id, active_pair_expert_id, active_pair_weight, tile_expert,
                               tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2,
                               mulsum_pair_idx, p.total_tokens, p.hidden_size, p.inter_size, active_experts,
                               routed_topk, eff_absorb, p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2,
                               bk2, pblocks2, sk_mode1, sk_mode2);
      }
    } else {
      constexpr auto kernel = DecodeFastPrepKernel<false>;
      LAUNCH_KERNEL_WITH_PDL(kernel, 1, 256, 0, stream, scratch_topk_ids, scratch_topk_weights, plan,
                             active_pair_tok_id, active_pair_expert_id, active_pair_weight, tile_expert,
                             tile_pair_start, tile_pair_len, tile_expert2, tile_pair_start2, tile_pair_len2,
                             mulsum_pair_idx, p.total_tokens, p.hidden_size, p.inter_size, active_experts, routed_topk,
                             eff_absorb, p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2,
                             sk_mode1, sk_mode2);
    }
  } else {
    const int prep_blocks = std::max(2, sm_count);
    if (compact512_256) {
      constexpr auto kernel = DecodePrepQuant1Kernel<T, false, true>;
      LAUNCH_KERNEL_WITH_PDL(kernel, prep_blocks, 256, 0, stream, p.hidden_states, p.output, init_shared_output,
                             p.topk_ids, p.topk_weights, nullptr, p.gating_is_fp32, p.e_score_bias, p.renormalize,
                             p.routed_scaling_factor, act1_fp8, act1_scale, cache1_out, plan, active_pair_tok_id,
                             active_pair_expert_id, active_pair_weight, tile_expert, tile_pair_start, tile_pair_len,
                             tile_expert2, tile_pair_start2, tile_pair_len2, mulsum_pair_idx, p.total_tokens,
                             p.hidden_size, p.inter_size, active_experts, routed_topk, eff_absorb, p.ep_size,
                             p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2, sk_mode1,
                             sk_mode2, zero_vec4, skip_output_init_in_prep);
    } else {
      constexpr auto kernel = DecodePrepQuant1Kernel<T, false, false>;
      LAUNCH_KERNEL_WITH_PDL(kernel, prep_blocks, 256, 0, stream, p.hidden_states, p.output, init_shared_output,
                             p.topk_ids, p.topk_weights, nullptr, p.gating_is_fp32, p.e_score_bias, p.renormalize,
                             p.routed_scaling_factor, act1_fp8, act1_scale, cache1_out, plan, active_pair_tok_id,
                             active_pair_expert_id, active_pair_weight, tile_expert, tile_pair_start, tile_pair_len,
                             tile_expert2, tile_pair_start2, tile_pair_len2, mulsum_pair_idx, p.total_tokens,
                             p.hidden_size, p.inter_size, active_experts, routed_topk, eff_absorb, p.ep_size,
                             p.local_expert_start, tile_m, tile_m2, bn1, bk1, pblocks1, bn2, bk2, pblocks2, sk_mode1,
                             sk_mode2, zero_vec4, skip_output_init_in_prep);
    }
  }
  if (out_overlaps_gate) {
    const size_t out_bytes = static_cast<size_t>(p.total_tokens) * p.hidden_size * sizeof(T);
    if (init_shared_output != nullptr) {
      if (p.output != init_shared_output)
        cudaMemcpyAsync(p.output, init_shared_output, out_bytes, cudaMemcpyDeviceToDevice, stream);
    } else {
      cudaMemsetAsync(p.output, 0, out_bytes, stream);
    }
  }
  if (p.evt_prep_end) cudaEventRecord(p.evt_prep_end, stream);

  // 2. GEMM 1 (WGMMA + Static Split-K / Stream-K) -> cache1_out (dequantized BF16/FP16/FP32)
  if (p.evt_gemm1_start) cudaEventRecord(p.evt_gemm1_start, stream);
  DispatchGemmKernel<true, true, T>(kind1, is_sm90, tile_m, pblocks1, act1_fp8, act1_scale,
                                    reinterpret_cast<const uint4*>(p.w1), reinterpret_cast<const uint8_t*>(p.w1_scales),
                                    p.w1_global_scale, plan, active_pair_tok_id, active_pair_weight, tile_expert,
                                    tile_pair_start, tile_pair_len, cache1_out, n1, k1, stream);
  if (p.evt_gemm1_end) cudaEventRecord(p.evt_gemm1_end, stream);

  // 3. SwiGLU + FP8 Quant -> act2_fp8 + act2_scale
  if (p.evt_silu_start) cudaEventRecord(p.evt_silu_start, stream);
  const int32_t known_active = (denom <= 1) ? total_pairs_cap : -1;
  if (p.inter_size <= 512 && sizeof(T) == 2) {
    const int reduce_blocks = std::max(1, std::min(total_pairs_cap, sm_count * 8));
    constexpr auto kernel = DecodeReduceSiluQuantKernel<128, true, 4, T>;
    LAUNCH_KERNEL_WITH_PDL(kernel, reduce_blocks, 128, 0, stream, cache1_out, plan, act2_fp8, act2_scale, p.inter_size,
                           p.swiglu_limit, known_active);
  } else if (p.inter_size <= 640 && sizeof(T) == 2) {
    const int reduce_blocks = std::max(1, std::min(total_pairs_cap, sm_count * 8));
    constexpr auto kernel = DecodeReduceSiluQuantKernel<160, true, 4, T>;
    LAUNCH_KERNEL_WITH_PDL(kernel, reduce_blocks, 160, 0, stream, cache1_out, plan, act2_fp8, act2_scale, p.inter_size,
                           p.swiglu_limit, known_active);
  } else if (p.inter_size <= 768) {
    const int reduce_blocks = std::max(1, std::min(total_pairs_cap, sm_count * 8));
    constexpr auto kernel = DecodeReduceSiluQuantKernel<96, true, 8, T>;
    LAUNCH_KERNEL_WITH_PDL(kernel, reduce_blocks, 96, 0, stream, cache1_out, plan, act2_fp8, act2_scale, p.inter_size,
                           p.swiglu_limit, known_active);
  } else if (p.inter_size <= 1024) {
    const int reduce_blocks = std::max(1, std::min(total_pairs_cap, sm_count * 8));
    constexpr auto kernel = DecodeReduceSiluQuantKernel<128, true, 8, T>;
    LAUNCH_KERNEL_WITH_PDL(kernel, reduce_blocks, 128, 0, stream, cache1_out, plan, act2_fp8, act2_scale, p.inter_size,
                           p.swiglu_limit, known_active);
  } else {
    const int reduce_blocks =
        (p.ep_size > 1)
            ? std::max(1, std::min(total_pairs_cap,
                                   std::max(sm_count * 2, (total_pairs_cap + p.ep_size - 1) / p.ep_size * 2)))
            : std::max(1, std::min(total_pairs_cap, sm_count * 8));
    constexpr auto kernel = DecodeReduceSiluQuantKernel<256, false, 8, T>;
    LAUNCH_KERNEL_WITH_PDL(kernel, reduce_blocks, 256, 0, stream, cache1_out, plan, act2_fp8, act2_scale, p.inter_size,
                           p.swiglu_limit, known_active);
  }
  if (p.evt_silu_end) cudaEventRecord(p.evt_silu_end, stream);

  // 4. GEMM 2 -> either direct atomicAdd into output, or DP STG.128 / SK REDG pair_out + DecodeMulSumKernel
  if (p.evt_gemm2_start) cudaEventRecord(p.evt_gemm2_start, stream);
  T* gemm2_out = gemm2_use_mulsum ? reinterpret_cast<T*>(partials_addr + cache1_bytes_aligned) : p.output;
  const int32_t* g2_tile_expert = (tile_m2 != tile_m) ? tile_expert2 : tile_expert;
  const int32_t* g2_tile_pair_start = (tile_m2 != tile_m) ? tile_pair_start2 : tile_pair_start;
  const int32_t* g2_tile_pair_len = (tile_m2 != tile_m) ? tile_pair_len2 : tile_pair_len;
  if constexpr (sizeof(T) == 2) {
    if (gemm2_use_mulsum) {
      DispatchGemmKernel<false, true, T>(
          kind2, is_sm90, tile_m2, pblocks2, act2_fp8, act2_scale, reinterpret_cast<const uint4*>(p.w2),
          reinterpret_cast<const uint8_t*>(p.w2_scales), p.w2_global_scale, plan, active_pair_tok_id,
          active_pair_weight, g2_tile_expert, g2_tile_pair_start, g2_tile_pair_len, gemm2_out, n2, k2, stream);
    } else {
      DispatchGemmKernel<false, false, T>(
          kind2, is_sm90, tile_m2, pblocks2, act2_fp8, act2_scale, reinterpret_cast<const uint4*>(p.w2),
          reinterpret_cast<const uint8_t*>(p.w2_scales), p.w2_global_scale, plan, active_pair_tok_id,
          active_pair_weight, g2_tile_expert, g2_tile_pair_start, g2_tile_pair_len, gemm2_out, n2, k2, stream);
    }
  } else {
    DispatchGemmKernel<false, false, T>(
        kind2, is_sm90, tile_m2, pblocks2, act2_fp8, act2_scale, reinterpret_cast<const uint4*>(p.w2),
        reinterpret_cast<const uint8_t*>(p.w2_scales), p.w2_global_scale, plan, active_pair_tok_id, active_pair_weight,
        g2_tile_expert, g2_tile_pair_start, g2_tile_pair_len, gemm2_out, n2, k2, stream);
  }
  if (gemm2_use_mulsum && p.shared_output != nullptr) {
    if (p.evt_gemm2_end) cudaEventRecord(p.evt_gemm2_end, stream);
    if (p.evt_mulsum_start) cudaEventRecord(p.evt_mulsum_start, stream);
    InvokeHummingMoeFinalize(gemm2_out, nullptr, nullptr, tok_pair_idx, p.shared_output, p.output, p.total_tokens, n2,
                             eff_topk, false, stream);
    if (p.evt_mulsum_end) cudaEventRecord(p.evt_mulsum_end, stream);
    return true;
  }
  if (gemm2_use_mulsum) {
    if (p.evt_mulsum_start) cudaEventRecord(p.evt_mulsum_start, stream);
    const int32_t x_blocks = ((n2 >> 3) + 63) / 64;
    const dim3 mul_grid(x_blocks, p.total_tokens);
    if (eff_topk == 6) {
      constexpr auto kernel = DecodeMulSumKernel<T, 6>;
      LAUNCH_KERNEL_WITH_PDL(kernel, mul_grid, 64, 0, stream, p.output, gemm2_out, tok_pair_idx, n2, eff_topk);
    } else if (eff_topk == 7) {
      constexpr auto kernel = DecodeMulSumKernel<T, 7>;
      LAUNCH_KERNEL_WITH_PDL(kernel, mul_grid, 64, 0, stream, p.output, gemm2_out, tok_pair_idx, n2, eff_topk);
    } else if (eff_topk == 3) {
      constexpr auto kernel = DecodeMulSumKernel<T, 3>;
      LAUNCH_KERNEL_WITH_PDL(kernel, mul_grid, 64, 0, stream, p.output, gemm2_out, tok_pair_idx, n2, eff_topk);
    } else if (eff_topk == 8) {
      constexpr auto kernel = DecodeMulSumKernel<T, 8>;
      LAUNCH_KERNEL_WITH_PDL(kernel, mul_grid, 64, 0, stream, p.output, gemm2_out, tok_pair_idx, n2, eff_topk);
    } else {
      constexpr auto kernel = DecodeMulSumKernel<T, 0>;
      LAUNCH_KERNEL_WITH_PDL(kernel, mul_grid, 64, 0, stream, p.output, gemm2_out, tok_pair_idx, n2, eff_topk);
    }
    if (p.evt_mulsum_end) cudaEventRecord(p.evt_mulsum_end, stream);
  } else {
    if (p.evt_mulsum_start) cudaEventRecord(p.evt_mulsum_start, stream);
    if (p.evt_mulsum_end) cudaEventRecord(p.evt_mulsum_end, stream);
  }
  if (p.evt_gemm2_end) cudaEventRecord(p.evt_gemm2_end, stream);
  return true;
}

template bool LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(const DecodeMoeLaunchParams<__nv_bfloat16>&, cudaStream_t);
template bool LaunchHummingWfp4Afp8DecodeMoe<__half>(const DecodeMoeLaunchParams<__half>&, cudaStream_t);
template bool LaunchHummingWfp4Afp8DecodeMoe<float>(const DecodeMoeLaunchParams<float>&, cudaStream_t);

}  // namespace llm_kernels::nvidia::moe
