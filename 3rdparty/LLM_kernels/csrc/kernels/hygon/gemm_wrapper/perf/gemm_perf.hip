/* Copyright 2026 Tencent Inc.  All rights reserved.

Standalone perf microbench for hygon hipBLASLt GEMM wrapper + skinny-GEMM kernel.
Run as:
  ./build/bin/gemm_perf

For each Qwen2-7B GEMM shape and M in {1, 2, 4, 8, 2048}, the bench times both
the in-house skinny-GEMM kernel (when eligible) and the cached hipBLASLt path,
and compares their outputs. The bench sets KSANA_DCU_DISABLE_SKINNY_GEMM=1 at
startup so the wrapper's hipBLASLt path is used for the baseline; the skinny
kernel is called directly via TryInvokeSkinnyGemm for the comparison column.

KSANA_DCU_DISABLE_BLASLT_CACHE=1 still toggles the hipBLASLt algo cache for an
orthogonal A/B on the baseline column.
==============================================================================*/
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "csrc/kernels/hygon/gemm_wrapper/gemm_wrapper.h"
#include "csrc/kernels/hygon/gemm_wrapper/skinny_gemm.h"
#include "csrc/utils/hygon/env_utils.h"

namespace {

#define HIP_CHECK(stmt)                                                                            \
  do {                                                                                             \
    hipError_t _e = (stmt);                                                                        \
    if (_e != hipSuccess) {                                                                        \
      std::fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

#define HIPBLASLT_CHECK(stmt)                                                                \
  do {                                                                                       \
    hipblasStatus_t _s = (stmt);                                                             \
    if (_s != HIPBLAS_STATUS_SUCCESS) {                                                      \
      std::fprintf(stderr, "hipBLASLt error at %s:%d: status=%d\n", __FILE__, __LINE__, _s); \
      std::exit(1);                                                                          \
    }                                                                                        \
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

template <typename T>
void RandomFillHost(T* dst, size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  for (size_t i = 0; i < n; ++i) {
    dst[i] = FromFloatHost<T>(dist(rng));
  }
}

// Element-wise max absolute and relative diff between two host vectors at
// dtype T. Used to compare skinny-GEMM output against the cached hipBLASLt
// output for the same A, B, m, n, k.
template <typename T>
struct DiffStats {
  float max_abs;
  float max_rel;
  bool finite;
};

template <typename T>
DiffStats<T> CompareT(const T* a, const T* b, size_t n) {
  float max_abs = 0.0f;
  float max_rel = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    const float fa = ToFloatHost<T>(a[i]);
    const float fb = ToFloatHost<T>(b[i]);
    if (!std::isfinite(fa) || !std::isfinite(fb)) {
      return {INFINITY, INFINITY, false};
    }
    const float ad = std::fabs(fa - fb);
    const float rd = (std::fabs(fb) > 1e-3f) ? (ad / std::fabs(fb)) : ad;
    if (ad > max_abs) max_abs = ad;
    if (rd > max_rel) max_rel = rd;
  }
  return {max_abs, max_rel, true};
}

template <typename T>
double TimeIters(hipStream_t stream, int iters, const std::function<void()>& fn) {
  hipEvent_t start;
  hipEvent_t stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  HIP_CHECK(hipEventRecord(start, stream));
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  HIP_CHECK(hipEventRecord(stop, stream));
  HIP_CHECK(hipEventSynchronize(stop));
  float total_ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&total_ms, start, stop));
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  return static_cast<double>(total_ms) * 1000.0 / iters;
}

template <typename T>
bool RunCase(hipblasLtHandle_t handle, int m, int n, int k, int warmup, int iters, void* workspace,
             size_t workspace_size) {
  using llm_kernels::hygon::InvokeHipBlasLtGemm;
  using llm_kernels::hygon::TryInvokeSkinnyGemm;

  const size_t a_n = static_cast<size_t>(m) * k;
  const size_t b_n = static_cast<size_t>(k) * n;
  const size_t c_n = static_cast<size_t>(m) * n;

  std::vector<T> h_A(a_n);
  std::vector<T> h_B(b_n);
  RandomFillHost<T>(h_A.data(), a_n, -1.0f, 1.0f, 0xC0FFEEu + static_cast<uint32_t>(m * 31 + n));
  RandomFillHost<T>(h_B.data(), b_n, -1.0f, 1.0f, 0xBADF00Du + static_cast<uint32_t>(k));

  T* d_A = nullptr;
  T* d_B = nullptr;
  T* d_C_sk = nullptr;
  T* d_C_bl = nullptr;
  HIP_CHECK(hipMalloc(&d_A, a_n * sizeof(T)));
  HIP_CHECK(hipMalloc(&d_B, b_n * sizeof(T)));
  HIP_CHECK(hipMalloc(&d_C_sk, c_n * sizeof(T)));
  HIP_CHECK(hipMalloc(&d_C_bl, c_n * sizeof(T)));
  HIP_CHECK(hipMemcpy(d_A, h_A.data(), a_n * sizeof(T), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_B, h_B.data(), b_n * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  bool passed = true;
  // hipBLASLt baseline (skinny is disabled via env in main()).
  for (int i = 0; i < warmup; ++i) {
    HIPBLASLT_CHECK(InvokeHipBlasLtGemm<T>(handle, m, n, k, d_A, d_B, d_C_bl, stream, workspace, workspace_size));
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  const double bl_us = TimeIters<T>(stream, iters, [&]() {
    HIPBLASLT_CHECK(InvokeHipBlasLtGemm<T>(handle, m, n, k, d_A, d_B, d_C_bl, stream, workspace, workspace_size));
  });

  // Skinny path (direct, no env check).
  bool skinny_eligible = false;
  double sk_us = 0.0;
  {
    HIP_CHECK(hipMemset(d_C_sk, 0, c_n * sizeof(T)));
    bool launched = TryInvokeSkinnyGemm<T>(m, n, k, d_A, d_B, d_C_sk, stream);
    if (launched) {
      HIP_CHECK(hipStreamSynchronize(stream));
      skinny_eligible = true;
      for (int i = 0; i < warmup; ++i) {
        TryInvokeSkinnyGemm<T>(m, n, k, d_A, d_B, d_C_sk, stream);
      }
      HIP_CHECK(hipStreamSynchronize(stream));
      sk_us = TimeIters<T>(stream, iters, [&]() { TryInvokeSkinnyGemm<T>(m, n, k, d_A, d_B, d_C_sk, stream); });
    }
  }

  const double flops_per_iter = 2.0 * static_cast<double>(m) * n * k;
  const double bl_tflops = flops_per_iter / (bl_us * 1e-6) / 1e12;

  if (skinny_eligible) {
    // Compare skinny output vs hipBLASLt output.
    std::vector<T> h_C_sk(c_n);
    std::vector<T> h_C_bl(c_n);
    HIP_CHECK(hipMemcpy(h_C_sk.data(), d_C_sk, c_n * sizeof(T), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_C_bl.data(), d_C_bl, c_n * sizeof(T), hipMemcpyDeviceToHost));
    const DiffStats<T> diff = CompareT<T>(h_C_sk.data(), h_C_bl.data(), c_n);
    const double sk_tflops = flops_per_iter / (sk_us * 1e-6) / 1e12;
    const double speedup = bl_us / sk_us;
    passed = diff.finite && diff.max_rel < 5e-2f;
    const char* ok = passed ? "OK" : "FAIL";
    std::printf(
        "  [%s] M=%4d N=%6d K=%6d  skinny=%8.2f us (%.2f TF/s)  hipblas=%8.2f us (%.2f TF/s)"
        "  speedup=%.2fx  max_abs=%.2e max_rel=%.2e %s\n",
        DTypeName<T>::value, m, n, k, sk_us, sk_tflops, bl_us, bl_tflops, speedup, diff.max_abs, diff.max_rel, ok);
  } else {
    std::printf("  [%s] M=%4d N=%6d K=%6d  skinny=N/A           hipblas=%8.2f us (%.2f TF/s)\n", DTypeName<T>::value, m,
                n, k, bl_us, bl_tflops);
  }

  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(d_A));
  HIP_CHECK(hipFree(d_B));
  HIP_CHECK(hipFree(d_C_sk));
  HIP_CHECK(hipFree(d_C_bl));
  return passed;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--self-test") {
    const float finite[] = {1.f, 2.f};
    const float nan_values[] = {NAN, 2.f};
    const float inf_values[] = {1.f, INFINITY};
    const float wrong[] = {2.f, 4.f};
    const auto equal = CompareT(finite, finite, 2);
    return equal.finite && equal.max_rel == 0.f && !CompareT(nan_values, finite, 2).finite &&
                   !CompareT(finite, inf_values, 2).finite && CompareT(wrong, finite, 2).max_rel > 5e-2f
               ? 0
               : 1;
  }
  // Force the wrapper's hipBLASLt-only baseline. The skinny path is exercised
  // directly via TryInvokeSkinnyGemm for the side-by-side comparison.
  setenv("KSANA_DCU_DISABLE_SKINNY_GEMM", "1", /*overwrite=*/1);

  hipDeviceProp_t prop{};
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&prop, device));

  hipblasLtHandle_t handle = nullptr;
  HIPBLASLT_CHECK(hipblasLtCreate(&handle));

  const size_t kWorkspace = llm_kernels::hygon::GetHipBlasLtGemmWorkspaceSize();
  std::printf("hipBLASLt workspace: %zu bytes (production configuration)\n", kWorkspace);
  void* workspace = nullptr;
  HIP_CHECK(hipMalloc(&workspace, kWorkspace));

  const bool cache_on = !llm_kernels::hygon::ReadBoolFromEnv("KSANA_DCU_DISABLE_BLASLT_CACHE");

  std::printf("Device: %s (gcnArchName=%s)\n", prop.name, prop.gcnArchName);
  std::printf("hipBLASLt algo cache: %s\n", cache_on ? "ON" : "OFF (KSANA_DCU_DISABLE_BLASLT_CACHE=1)");
  std::printf("Skinny path: queried directly (M in {1,2,4,8} + fp16/bf16 + N%%8==0)\n");
  std::printf("Bench: 5 warmup + 100 measured iters per path, hipEvent timing.\n");
  std::printf("\n");

  // Qwen2-7B-Instruct GEMM shapes per layer (TP=1, hidden=3584, inter=18944, kv=512):
  //   QKV-proj : [M, 3584] x [3584, 4608]    = N=4608,   K=3584
  //   O-proj   : [M, 3584] x [3584, 3584]    = N=3584,   K=3584
  //   GateUp   : [M, 3584] x [3584, 2*18944] = N=37888,  K=3584
  //   Down-proj: [M, 18944] x [18944, 3584]  = N=3584,   K=18944
  //   LM head  : [M, 3584] x [3584, 152064]  = N=152064, K=3584
  struct Shape {
    const char* label;
    int n;
    int k;
  };
  const std::vector<Shape> shapes = {
      {"qkv   ", 4608, 3584},  {"o     ", 3584, 3584},   {"gateup", 37888, 3584},
      {"down  ", 3584, 18944}, {"lmhead", 152064, 3584},
  };
  const std::vector<int> ms = {1, 2, 4, 8, 2048};

  bool all_passed = true;
  for (int m : ms) {
    std::printf("=== M=%d (bf16) ===\n", m);
    for (const auto& s : shapes) {
      std::printf("  shape=%s ", s.label);
      all_passed = RunCase<hip_bfloat16>(handle, m, s.n, s.k, 5, 100, workspace, kWorkspace) && all_passed;
    }
    std::printf("=== M=%d (fp16) ===\n", m);
    for (const auto& s : shapes) {
      std::printf("  shape=%s ", s.label);
      all_passed = RunCase<__half>(handle, m, s.n, s.k, 5, 100, workspace, kWorkspace) && all_passed;
    }
  }

  HIP_CHECK(hipFree(workspace));
  HIPBLASLT_CHECK(hipblasLtDestroy(handle));
  return all_passed ? 0 : 1;
}
