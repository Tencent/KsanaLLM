/* Copyright 2026 Tencent Inc.  All rights reserved.

Standalone perf microbench for hygon SiluMul kernels.
Run as: ./build/bin/silu_mul_perf

Used by the kernel-optimization workflow to measure baseline and post-optimization
GPU time for SiluMul without spinning up the full server. Validates correctness
against a host-side scalar reference.
==============================================================================*/
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "csrc/kernels/hygon/activation/activation.h"

namespace {

#define HIP_CHECK(stmt)                                                                            \
  do {                                                                                             \
    hipError_t _e = (stmt);                                                                        \
    if (_e != hipSuccess) {                                                                        \
      std::fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

template <typename T>
struct DTypeName;
template <>
struct DTypeName<float> {
  static constexpr const char* value = "fp32";
};
template <>
struct DTypeName<__half> {
  static constexpr const char* value = "fp16";
};
template <>
struct DTypeName<hip_bfloat16> {
  static constexpr const char* value = "bf16";
};

template <typename T>
T FromFloatHost(float v);
template <>
float FromFloatHost<float>(float v) {
  return v;
}
template <>
__half FromFloatHost<__half>(float v) {
  return __float2half(v);
}
template <>
hip_bfloat16 FromFloatHost<hip_bfloat16>(float v) {
  return hip_bfloat16(v);
}

template <typename T>
float ToFloatHost(T v);
template <>
float ToFloatHost<float>(float v) {
  return v;
}
template <>
float ToFloatHost<__half>(__half v) {
  return __half2float(v);
}
template <>
float ToFloatHost<hip_bfloat16>(hip_bfloat16 v) {
  return static_cast<float>(v);
}

inline float SiluHost(float x) { return x / (1.0f + std::exp(-x)); }

template <typename T>
void RandomFillHost(T* dst, size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  for (size_t i = 0; i < n; ++i) {
    dst[i] = FromFloatHost<T>(dist(rng));
  }
}

template <typename T>
void ComputeReferenceFused(const T* h_in, T* h_ref, int M, int N) {
  // Input layout: [M, 2 * N] arranged as [gate | up], output: [M, N].
  for (int i = 0; i < M; ++i) {
    const T* gate = h_in + static_cast<size_t>(i) * 2 * N;
    const T* up = gate + N;
    T* out = h_ref + static_cast<size_t>(i) * N;
    for (int j = 0; j < N; ++j) {
      const float g = ToFloatHost<T>(gate[j]);
      const float u = ToFloatHost<T>(up[j]);
      out[j] = FromFloatHost<T>(SiluHost(g) * u);
    }
  }
}

struct ErrorStats {
  float max_abs;
  float max_rel;
};

template <typename T>
ErrorStats CompareToRef(const T* a, const T* b, size_t n) {
  float max_abs = 0.0f;
  float max_rel = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    const float fa = ToFloatHost<T>(a[i]);
    const float fb = ToFloatHost<T>(b[i]);
    const float ad = std::fabs(fa - fb);
    const float rd = (std::fabs(fb) > 1e-6f) ? (ad / std::fabs(fb)) : ad;
    if (!std::isfinite(fa) || !std::isfinite(fb)) return {INFINITY, INFINITY};
    if (ad > max_abs) max_abs = ad;
    if (rd > max_rel) max_rel = rd;
  }
  return {max_abs, max_rel};
}

template <typename T>
void RunFusedCase(int M, int N, int warmup, int iters, double peak_bw_gbps) {
  using llm_kernels::hygon::InvokeSiluMul;

  const size_t in_n = static_cast<size_t>(M) * 2 * N;
  const size_t out_n = static_cast<size_t>(M) * N;
  const size_t in_bytes = in_n * sizeof(T);
  const size_t out_bytes = out_n * sizeof(T);

  std::vector<T> h_in(in_n);
  std::vector<T> h_out(out_n);
  std::vector<T> h_ref(out_n);
  RandomFillHost<T>(h_in.data(), in_n, -2.0f, 2.0f, 0xC0FFEEu + static_cast<uint32_t>(M));
  ComputeReferenceFused<T>(h_in.data(), h_ref.data(), M, N);

  T* d_in = nullptr;
  T* d_out = nullptr;
  HIP_CHECK(hipMalloc(&d_in, in_bytes));
  HIP_CHECK(hipMalloc(&d_out, out_bytes));
  HIP_CHECK(hipMemcpy(d_in, h_in.data(), in_bytes, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  for (int i = 0; i < warmup; ++i) {
    InvokeSiluMul<T>(d_out, d_in, M, static_cast<uint32_t>(N), stream);
  }
  HIP_CHECK(hipStreamSynchronize(stream));

  HIP_CHECK(hipMemcpy(h_out.data(), d_out, out_bytes, hipMemcpyDeviceToHost));
  const ErrorStats err = CompareToRef<T>(h_out.data(), h_ref.data(), out_n);
  const float atol = std::is_same<T, float>::value ? 1e-5f : (std::is_same<T, __half>::value ? 2e-3f : 2e-2f);
  const float rtol = std::is_same<T, float>::value ? 1e-4f : (std::is_same<T, __half>::value ? 2e-3f : 2e-2f);
  for (size_t i = 0; i < out_n; ++i) {
    const float actual = ToFloatHost<T>(h_out[i]);
    const float expected = ToFloatHost<T>(h_ref[i]);
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::fabs(actual - expected) > atol + rtol * std::fabs(expected)) {
      std::fprintf(stderr, "SiluMul correctness failed: dtype=%s M=%d N=%d index=%zu actual=%g expected=%g\n",
                   DTypeName<T>::value, M, N, i, actual, expected);
      std::exit(EXIT_FAILURE);
    }
  }

  hipEvent_t start;
  hipEvent_t stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  HIP_CHECK(hipEventRecord(start, stream));
  for (int i = 0; i < iters; ++i) {
    InvokeSiluMul<T>(d_out, d_in, M, static_cast<uint32_t>(N), stream);
  }
  HIP_CHECK(hipEventRecord(stop, stream));
  HIP_CHECK(hipEventSynchronize(stop));
  float total_ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&total_ms, start, stop));

  const double avg_us = static_cast<double>(total_ms) * 1000.0 / iters;
  const double bytes_per_iter = 3.0 * static_cast<double>(M) * N * sizeof(T);
  const double bw_gbps = bytes_per_iter / (avg_us * 1e-6) / 1e9;
  const double util = (peak_bw_gbps > 0.0) ? (100.0 * bw_gbps / peak_bw_gbps) : 0.0;

  std::printf("  [%s] M=%6d N=%6d  avg=%9.2f us  bw=%7.1f GB/s  util=%5.1f%%  max_abs=%.3e  max_rel=%.3e\n",
              DTypeName<T>::value, M, N, avg_us, bw_gbps, util, err.max_abs, err.max_rel);

  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(d_in));
  HIP_CHECK(hipFree(d_out));
}

}  // namespace

int main() {
  hipDeviceProp_t prop{};
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&prop, device));

  // Z100L / Z100 / etc: take vendor-published peak HBM as bandwidth ceiling.
  // 1.6 TB/s is a conservative ceiling for the Z100-class DCU we target.
  const double peak_bw_gbps = 1600.0;

  std::printf("Device: %s (gcnArchName=%s)\n", prop.name, prop.gcnArchName);
  std::printf("Assumed HBM peak bandwidth: %.0f GB/s\n", peak_bw_gbps);
  std::printf("Bench: 5 warmup + 100 measured iters, hipEvent timing.\n");
  std::printf("\n");

  // (M, N) covers: decode batch=1, small concurrent decode, prefill mid, llama2-7b compat.
  const std::vector<std::pair<int, int>> shapes = {
      {1, 18944},
      {8, 18944},
      {2048, 18944},
      {4096, 11008},
  };

  std::printf("=== InvokeSiluMul (fused [gate|up] -> silu(gate)*up) ===\n");

  std::printf("[bf16]\n");
  for (const auto& s : shapes) RunFusedCase<hip_bfloat16>(s.first, s.second, 5, 100, peak_bw_gbps);
  std::printf("[fp16]\n");
  for (const auto& s : shapes) RunFusedCase<__half>(s.first, s.second, 5, 100, peak_bw_gbps);
  std::printf("[fp32]\n");
  for (const auto& s : shapes) RunFusedCase<float>(s.first, s.second, 5, 100, peak_bw_gbps);

  return 0;
}
