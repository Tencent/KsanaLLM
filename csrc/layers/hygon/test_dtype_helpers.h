/* Copyright 2026 Tencent Inc.  All rights reserved.

Test-only helpers shared by the DCU kernel-level gtest
(`csrc/kernels/hygon/hygon_kernels_test.cpp`) and the DCU layer-level gtest
(`csrc/layers/hygon/hygon_layer_test.cpp`):

- bit-level fp16 / bf16 ↔ float conversions (the dtk-26.04 host compiler
  doesn't expose `hip_bfloat16(float)` / `__float2half` outside hipcc TUs),
- CPU references for RMSNorm, SiLU multiplication, and addition,
- random-fill,
- max_abs / max_rel comparison,
- dtype-specific absolute and relative error tolerances.

The conversions use IEEE 754 round-to-nearest-even and are sufficient for
inputs / outputs in the normal range. Inf / NaN paths exist but aren't used
by the kernels we test here.
==============================================================================*/
#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>

namespace ksana_llm {
namespace hygon_test {

inline uint16_t FloatToBf16Bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);  // Preserve NaN and quiet its payload.
  }
  // Round-to-nearest-even.
  const uint32_t rounded = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(rounded >> 16);
}
inline float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t FloatToHalfBits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t frac = u & 0x7FFFFFu;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);  // inf
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t significand = frac | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t rounded = significand >> shift;
    const uint32_t remainder = significand & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (remainder > halfway || (remainder == halfway && (rounded & 1u))) ++rounded;
    return static_cast<uint16_t>(sign | rounded);
  }
  uint32_t result = sign | (static_cast<uint32_t>(exp) << 10) | (frac >> 13);
  const uint32_t lsb_mask = (1u << 13);
  const uint32_t round_mask = lsb_mask - 1;
  if ((frac & round_mask) > (lsb_mask >> 1) || ((frac & round_mask) == (lsb_mask >> 1) && (result & 1u))) {
    result++;
  }
  return static_cast<uint16_t>(result);
}
inline float HalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
  uint32_t exp = (bits >> 10) & 0x1Fu;
  uint32_t frac = bits & 0x3FFu;
  uint32_t u;
  if (exp == 0) {
    if (frac == 0) {
      u = sign;
    } else {
      // Subnormal — normalize.
      while (!(frac & 0x400u)) {
        frac <<= 1;
        exp = static_cast<uint32_t>(static_cast<int32_t>(exp) - 1);
      }
      frac &= 0x3FFu;
      const uint32_t exp_bias = static_cast<uint32_t>(127 - 15 + 1) + exp;
      u = sign | (exp_bias << 23) | (frac << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (frac << 13);
  } else {
    u = sign | ((exp + 127u - 15u) << 23) | (frac << 13);
  }
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

template <typename T>
T FromFloat(float v);
template <>
inline float FromFloat<float>(float v) {
  return v;
}
template <>
inline uint16_t FromFloat<uint16_t>(float v) {
  return FloatToHalfBits(v);
}
template <>
inline hip_bfloat16 FromFloat<hip_bfloat16>(float v) {
  hip_bfloat16 out;
  const uint16_t bits = FloatToBf16Bits(v);
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

template <typename T>
float ToFloat(T v);
template <>
inline float ToFloat<float>(float v) {
  return v;
}
template <>
inline float ToFloat<uint16_t>(uint16_t v) {
  return HalfBitsToFloat(v);
}
template <>
inline float ToFloat<hip_bfloat16>(hip_bfloat16 v) {
  uint16_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  return Bf16BitsToFloat(bits);
}

// CPU references use fp32 accumulation for both kernel and layer tests.
template <typename T>
void RmsNormHost(const T* x, const T* w, T* out, int M, int N, float eps) {
  for (int i = 0; i < M; ++i) {
    float ss = 0.0f;
    for (int j = 0; j < N; ++j) {
      const float v = ToFloat<T>(x[i * N + j]);
      ss += v * v;
    }
    const float scale = 1.0f / std::sqrt(ss / N + eps);
    for (int j = 0; j < N; ++j) {
      const float v = ToFloat<T>(x[i * N + j]) * scale * ToFloat<T>(w[j]);
      out[i * N + j] = FromFloat<T>(v);
    }
  }
}

inline float SiluHost(float x) { return x / (1.0f + std::exp(-x)); }

template <typename T>
void SiluMulHost(const T* in, T* out, int M, int N) {
  // [M, 2N] -> [M, N]. gate first, then up.
  for (int i = 0; i < M; ++i) {
    const T* gate = in + static_cast<size_t>(i) * 2 * N;
    const T* up = gate + N;
    for (int j = 0; j < N; ++j) {
      const float g = ToFloat<T>(gate[j]);
      const float u = ToFloat<T>(up[j]);
      out[i * N + j] = FromFloat<T>(SiluHost(g) * u);
    }
  }
}

template <typename T>
void AddHost(const T* a, const T* b, T* out, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    out[i] = FromFloat<T>(ToFloat<T>(a[i]) + ToFloat<T>(b[i]));
  }
}

template <typename T>
void FillRandom(T* dst, size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  for (size_t i = 0; i < n; ++i) {
    dst[i] = FromFloat<T>(dist(rng));
  }
}

template <typename T>
struct DiffStats {
  float max_abs;
  float max_rel;
};

template <typename T>
DiffStats<T> Compare(const T* actual, const T* expected, size_t n) {
  float max_abs = 0.0f;
  float max_rel = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    const float a = ToFloat<T>(actual[i]);
    const float e = ToFloat<T>(expected[i]);
    if (!std::isfinite(a) || !std::isfinite(e)) {
      return {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
    }
    const float ad = std::fabs(a - e);
    const float denominator = std::fabs(e) > 1e-3f ? std::fabs(e) : 1e-3f;
    const float rd = ad / denominator;
    if (ad > max_abs) max_abs = ad;
    if (rd > max_rel) max_rel = rd;
  }
  return {max_abs, max_rel};
}

// Dtype-specific (max_abs, max_rel) tolerances.
template <typename T>
constexpr float AbsTol();
template <>
constexpr float AbsTol<float>() {
  return 1e-4f;
}
template <>
constexpr float AbsTol<uint16_t>() {
  return 5e-2f;
}
template <>
constexpr float AbsTol<hip_bfloat16>() {
  return 1e-1f;
}

template <typename T>
constexpr float RelTol();
template <>
constexpr float RelTol<float>() {
  return 1e-5f;
}
template <>
constexpr float RelTol<uint16_t>() {
  return 5e-3f;
}
template <>
constexpr float RelTol<hip_bfloat16>() {
  return 2e-2f;
}

}  // namespace hygon_test
}  // namespace ksana_llm
