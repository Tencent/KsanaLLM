/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "gemm_wrapper.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "skinny_gemm.h"

namespace llm_kernels {
namespace hygon {

namespace {
template <typename T>
constexpr hipDataType HipDataTypeOf() {
  if (std::is_same<T, float>::value) return HIP_R_32F;
  if (std::is_same<T, __half>::value) return HIP_R_16F;
  if (std::is_same<T, hip_bfloat16>::value) return HIP_R_16BF;
  return HIP_R_32F;
}

// hipBLAS still exposes its legacy hipblasDatatype_t API when HIPBLAS_V2 is
// not defined for a target. Under HIPBLAS_V2 this type aliases hipDataType, so
// this helper is valid for both header modes.
template <typename T>
constexpr hipblasDatatype_t HipBlasDataTypeOf() {
  if (std::is_same<T, float>::value) return HIPBLAS_R_32F;
  if (std::is_same<T, __half>::value) return HIPBLAS_R_16F;
  if (std::is_same<T, hip_bfloat16>::value) return HIPBLAS_R_16B;
  return HIPBLAS_R_32F;
}

// Process-wide algo cache key. Tied to handle because heuristic results are
// device-specific (handle is per-device), and to workspace_size because the
// heuristic filters algos by workspace ceiling.
struct GemmCacheKey {
  hipblasLtHandle_t handle;
  int m;
  int n;
  int k;
  hipDataType dt;
  size_t workspace_size;

  bool operator==(const GemmCacheKey& o) const {
    return handle == o.handle && m == o.m && n == o.n && k == o.k && dt == o.dt && workspace_size == o.workspace_size;
  }
};

struct GemmCacheKeyHash {
  size_t operator()(const GemmCacheKey& k) const {
    size_t h = reinterpret_cast<uintptr_t>(k.handle);
    auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(static_cast<size_t>(k.m));
    mix(static_cast<size_t>(k.n));
    mix(static_cast<size_t>(k.k));
    mix(static_cast<size_t>(k.dt));
    mix(k.workspace_size);
    return h;
  }
};

// Owned descriptor + layouts + selected algo. Descriptors and layouts are pure
// host-side metadata per hipBLASLt docs — safe to share across streams and
// threads once constructed. We never destroy them; they live for the process.
struct GemmCacheEntry {
  hipblasLtMatmulDesc_t desc{};
  hipblasLtMatrixLayout_t layout_B{};
  hipblasLtMatrixLayout_t layout_A{};
  hipblasLtMatrixLayout_t layout_C{};
  hipblasLtMatmulAlgo_t algo{};
  bool algo_valid{false};
  bool autotune_attempted{false};
};

std::unordered_map<GemmCacheKey, GemmCacheEntry, GemmCacheKeyHash>& Cache() {
  static std::unordered_map<GemmCacheKey, GemmCacheEntry, GemmCacheKeyHash> c;
  return c;
}

std::mutex& CacheMutex() {
  static std::mutex m;
  return m;
}

bool CacheEnabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("KSANA_HYGON_GEMM_NO_CACHE");
    return !(v && v[0] == '1' && v[1] == '\0');
  }();
  return enabled;
}

bool EnvFlag(const char* name, bool default_value = false) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return default_value;
  return value[0] == '1' && value[1] == '\0';
}

int EnvInt(const char* name, int default_value, int min_value, int max_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return default_value;
  char* end = nullptr;
  const auto parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed < min_value || parsed > max_value) return default_value;
  return static_cast<int>(parsed);
}

bool AutotuneEnabled() { return EnvFlag("KSANA_HYGON_GEMM_AUTOTUNE"); }

bool AutotuneLogEnabled() { return EnvFlag("KSANA_HYGON_GEMM_AUTOTUNE_LOG"); }

int AutotuneCandidateCount() { return EnvInt("KSANA_HYGON_GEMM_TUNE_CANDIDATES", 16, 1, 64); }

int AutotuneWarmupIters() { return EnvInt("KSANA_HYGON_GEMM_TUNE_WARMUP", 1, 0, 20); }

int AutotuneMeasureIters() { return EnvInt("KSANA_HYGON_GEMM_TUNE_ITERS", 3, 1, 100); }

bool StreamIsCapturing(hipStream_t stream) {
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  // Fail closed: an unknown capture state must not enter the synchronizing
  // autotune path.
  return hipStreamIsCapturing(stream, &status) != hipSuccess || status != hipStreamCaptureStatusNone;
}

// Build the immutable descriptors/layouts for one exact GEMM shape. Algorithm
// discovery and optional measurement are separate so a capture-time fallback
// can be upgraded by a later eager call.
GemmCacheEntry BuildEntry(hipblasLtHandle_t handle, int m, int n, int k, hipDataType dt) {
  GemmCacheEntry e{};
  hipblasLtMatmulDescCreate(&e.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);

  hipblasOperation_t op_n = HIPBLAS_OP_N;
  hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n));
  hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));

  // Column-major layouts for the transposed computation; see header comment.
  hipblasLtMatrixLayoutCreate(&e.layout_B, dt, n, k, n);
  hipblasLtMatrixLayoutCreate(&e.layout_A, dt, k, m, k);
  hipblasLtMatrixLayoutCreate(&e.layout_C, dt, n, m, n);

  return e;
}

std::vector<hipblasLtMatmulHeuristicResult_t> GetCandidates(hipblasLtHandle_t handle, const GemmCacheEntry& e,
                                                            size_t workspace_size, int requested_count) {
  hipblasLtMatmulPreference_t pref = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) return {};
  if (hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size,
                                            sizeof(workspace_size)) != HIPBLAS_STATUS_SUCCESS) {
    hipblasLtMatmulPreferenceDestroy(pref);
    return {};
  }

  std::vector<hipblasLtMatmulHeuristicResult_t> candidates(static_cast<size_t>(requested_count));
  int returned = 0;
  const hipblasStatus_t status =
      hipblasLtMatmulAlgoGetHeuristic(handle, e.desc, e.layout_B, e.layout_A, e.layout_C, e.layout_C, pref,
                                      requested_count, candidates.data(), &returned);
  hipblasLtMatmulPreferenceDestroy(pref);
  if (status != HIPBLAS_STATUS_SUCCESS || returned <= 0) return {};

  candidates.resize(static_cast<size_t>(returned));
  std::vector<hipblasLtMatmulHeuristicResult_t> valid;
  valid.reserve(candidates.size());
  for (const auto& candidate : candidates) {
    if (candidate.state == HIPBLAS_STATUS_SUCCESS && candidate.workspaceSize <= workspace_size) {
      valid.push_back(candidate);
    }
  }
  return valid;
}

hipblasStatus_t LaunchAlgo(hipblasLtHandle_t handle, const GemmCacheEntry& e, const hipblasLtMatmulAlgo_t& algo,
                           const void* A, const void* B, void* C, hipStream_t stream, void* workspace,
                           size_t workspace_size) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  return hipblasLtMatmul(handle, e.desc, &alpha, B, e.layout_B, A, e.layout_A, &beta, C, e.layout_C, C, e.layout_C,
                         &algo, workspace, workspace_size, stream);
}

bool TuneEntry(hipblasLtHandle_t handle, int m, int n, int k, GemmCacheEntry& entry,
               const std::vector<hipblasLtMatmulHeuristicResult_t>& candidates, const void* A, const void* B, void* C,
               hipStream_t stream, void* workspace, size_t workspace_size) {
  entry.autotune_attempted = true;
  if (candidates.empty()) return false;

  // Always retain a valid heuristic fallback if event creation or timing fails.
  entry.algo = candidates.front().algo;
  entry.algo_valid = true;
  if (!AutotuneEnabled() || StreamIsCapturing(stream) || candidates.size() == 1) return true;

  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  if (hipEventCreate(&start) != hipSuccess) return true;
  if (hipEventCreate(&stop) != hipSuccess) {
    (void)hipEventDestroy(start);
    return true;
  }

  const int warmup_iters = AutotuneWarmupIters();
  const int measure_iters = AutotuneMeasureIters();
  float best_ms = std::numeric_limits<float>::infinity();
  int best_index = 0;
  int successful_candidates = 0;

  for (size_t candidate_index = 0; candidate_index < candidates.size(); ++candidate_index) {
    const auto& candidate = candidates[candidate_index];
    bool launch_ok = true;
    for (int i = 0; i < warmup_iters; ++i) {
      if (LaunchAlgo(handle, entry, candidate.algo, A, B, C, stream, workspace, workspace_size) !=
          HIPBLAS_STATUS_SUCCESS) {
        launch_ok = false;
        break;
      }
    }
    if (!launch_ok || hipEventRecord(start, stream) != hipSuccess) continue;
    for (int i = 0; i < measure_iters; ++i) {
      if (LaunchAlgo(handle, entry, candidate.algo, A, B, C, stream, workspace, workspace_size) !=
          HIPBLAS_STATUS_SUCCESS) {
        launch_ok = false;
        break;
      }
    }
    if (!launch_ok || hipEventRecord(stop, stream) != hipSuccess || hipEventSynchronize(stop) != hipSuccess) continue;

    float elapsed_ms = 0.0f;
    if (hipEventElapsedTime(&elapsed_ms, start, stop) != hipSuccess || elapsed_ms <= 0.0f) continue;
    ++successful_candidates;
    const float average_ms = elapsed_ms / static_cast<float>(measure_iters);
    if (average_ms < best_ms) {
      best_ms = average_ms;
      best_index = static_cast<int>(candidate_index);
    }
  }

  (void)hipEventDestroy(stop);
  (void)hipEventDestroy(start);
  if (successful_candidates == 0) return true;

  entry.algo = candidates[static_cast<size_t>(best_index)].algo;
  if (AutotuneLogEnabled()) {
    std::fprintf(stderr,
                 "[KSANA][GEMM] autotune m=%d n=%d k=%d candidates=%zu successful=%d selected=%d "
                 "latency_us=%.3f workspace=%zu\n",
                 m, n, k, candidates.size(), successful_candidates, best_index, best_ms * 1000.0f, workspace_size);
  }
  return true;
}

void DestroyEntry(GemmCacheEntry& e) {
  if (e.layout_C) hipblasLtMatrixLayoutDestroy(e.layout_C);
  if (e.layout_A) hipblasLtMatrixLayoutDestroy(e.layout_A);
  if (e.layout_B) hipblasLtMatrixLayoutDestroy(e.layout_B);
  if (e.desc) hipblasLtMatmulDescDestroy(e.desc);
  e = {};
  return;
}

// Skinny GEMM is only valid for fp16/bf16. Gate its visibility via SFINAE so
// the fp32 template instantiation doesn't pull the kernel in.
template <typename T>
typename std::enable_if<std::is_same<T, __half>::value || std::is_same<T, hip_bfloat16>::value, bool>::type
MaybeRouteSkinny(int m, int n, int k, const void* A, const void* B, void* C, hipStream_t stream) {
  if (!SkinnyGemmEnabled()) return false;
  return TryInvokeSkinnyGemm<T>(m, n, k, static_cast<const T*>(A), static_cast<const T*>(B), static_cast<T*>(C),
                                stream);
}

template <typename T>
typename std::enable_if<!(std::is_same<T, __half>::value || std::is_same<T, hip_bfloat16>::value), bool>::type
MaybeRouteSkinny(int, int, int, const void*, const void*, void*, hipStream_t) {
  return false;
}

}  // namespace

DenseGemmBackend GetDenseGemmBackend() {
  static const DenseGemmBackend backend = []() {
    const char* value = std::getenv("KSANA_HYGON_GEMM_BACKEND");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "hipblaslt") == 0) {
      return DenseGemmBackend::kHipBlasLt;
    }
    if (std::strcmp(value, "rocblas") == 0) {
      const char* tensile_path = std::getenv("ROCBLAS_TENSILE_LIBPATH");
      std::fprintf(stderr, "[KSANA][GEMM] backend=rocblas tensile_library=%s\n",
                   tensile_path == nullptr || tensile_path[0] == '\0' ? "<rocBLAS default>" : tensile_path);
      return DenseGemmBackend::kRocBlas;
    }
    std::fprintf(stderr,
                 "[KSANA][GEMM] invalid KSANA_HYGON_GEMM_BACKEND=%s; expected hipblaslt or rocblas; "
                 "falling back to hipblaslt\n",
                 value);
    return DenseGemmBackend::kHipBlasLt;
  }();
  return backend;
}

const char* DenseGemmBackendName(DenseGemmBackend backend) {
  switch (backend) {
    case DenseGemmBackend::kRocBlas:
      return "rocblas";
    case DenseGemmBackend::kHipBlasLt:
    default:
      return "hipblaslt";
  }
}

size_t GetHipBlasLtGemmWorkspaceSize() {
  constexpr size_t kMiB = 1024u * 1024u;
  return static_cast<size_t>(EnvInt("KSANA_HYGON_GEMM_WORKSPACE_MB", 256, 0, 1024)) * kMiB;
}

template <typename T>
hipblasStatus_t InvokeRocBlasGemm(hipblasHandle_t handle, int m, int n, int k, const void* A, const void* B, void* C,
                                  hipStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return HIPBLAS_STATUS_SUCCESS;
  if (handle == nullptr || A == nullptr || B == nullptr || C == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;

  // hipBLAS on this DCU build is the rocBLAS front-end. Bind the execution
  // stream explicitly because Graph capture can use a stream other than the
  // context's primary stream.
  hipblasStatus_t status = hipblasSetStream(handle, stream);
  if (status != HIPBLAS_STATUS_SUCCESS) return status;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const hipblasDatatype_t dt = HipBlasDataTypeOf<T>();

  // Inputs are row-major. Interpret their storage as transposed column-major
  // matrices and compute C^T[n,m] = B^T[n,k] * A^T[k,m].
#ifdef HIPBLAS_V2
  return hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m, k, &alpha, B, dt, n, A, dt, k, &beta, C, dt, n,
                       HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
#else
  return hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m, k, &alpha, B, dt, n, A, dt, k, &beta, C, dt, n,
                       HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT);
#endif
}

// Computes C[m x n] = A[m x k] * B[k x n] in row-major. We ask hipBLASLt to compute
// C^T[n x m] = B^T[n x k] * A^T[k x m] in column-major, which is bit-identical and
// avoids pre/post-transpose kernels. So we pass A as "B"-operand, B as "A"-operand,
// both with HIPBLAS_OP_N, with leading dimensions equal to each matrix's row count
// in column-major view: ld_B_T = n, ld_A_T = k, ld_C_T = n.
template <typename T>
hipblasStatus_t InvokeHipBlasLtGemm(hipblasLtHandle_t handle, int m, int n, int k, const void* A, const void* B,
                                    void* C, hipStream_t stream, void* workspace, size_t workspace_size) {
  if (m <= 0 || n <= 0 || k <= 0 || handle == nullptr || A == nullptr || B == nullptr || C == nullptr)
    return HIPBLAS_STATUS_INVALID_VALUE;
  // Never advertise workspace that the caller did not actually provide.
  if (workspace == nullptr) workspace_size = 0;

  // Skinny path: M ≤ 8 + fp16/bf16 + N%8==0. Avoids the heavyweight hipBLASLt
  // algos that don't tile well for GEMV-shaped decode calls.
  if (MaybeRouteSkinny<T>(m, n, k, A, B, C, stream)) {
    return HIPBLAS_STATUS_SUCCESS;
  }

  const hipDataType dt = HipDataTypeOf<T>();

  if (!CacheEnabled()) {
    // Legacy path — rebuild descriptors every call. Kept behind env var so we
    // can A/B against the cached path and bisect regressions.
    GemmCacheEntry e = BuildEntry(handle, m, n, k, dt);
    const auto candidates = GetCandidates(handle, e, workspace_size, 1);
    if (candidates.empty()) {
      DestroyEntry(e);
      return HIPBLAS_STATUS_NOT_SUPPORTED;
    }
    e.algo = candidates.front().algo;
    e.algo_valid = true;
    const hipblasStatus_t status = LaunchAlgo(handle, e, e.algo, A, B, C, stream, workspace, workspace_size);
    DestroyEntry(e);
    return status;
  }

  // Cached path: only construct desc + run heuristic the first time we see a
  // given (handle, m, n, k, dt, workspace_size) tuple. The matmul call itself
  // is issued outside the lock so concurrent streams aren't serialized.
  const GemmCacheKey key{handle, m, n, k, dt, workspace_size};
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t layout_B = nullptr;
  hipblasLtMatrixLayout_t layout_A = nullptr;
  hipblasLtMatrixLayout_t layout_C = nullptr;
  hipblasLtMatmulAlgo_t algo{};
  bool algo_valid = false;
  {
    std::lock_guard<std::mutex> lock(CacheMutex());
    auto& map = Cache();
    auto it = map.find(key);
    if (it == map.end()) {
      GemmCacheEntry entry = BuildEntry(handle, m, n, k, dt);
      const bool can_tune = AutotuneEnabled() && !StreamIsCapturing(stream);
      const int candidate_count = can_tune ? AutotuneCandidateCount() : 1;
      const auto candidates = GetCandidates(handle, entry, workspace_size, candidate_count);
      TuneEntry(handle, m, n, k, entry, candidates, A, B, C, stream, workspace, workspace_size);
      // A capture-time fallback is provisional: a later eager call may tune it.
      entry.autotune_attempted = !AutotuneEnabled() || can_tune;
      it = map.emplace(key, std::move(entry)).first;
    } else if (AutotuneEnabled() && !it->second.autotune_attempted && !StreamIsCapturing(stream)) {
      const auto candidates = GetCandidates(handle, it->second, workspace_size, AutotuneCandidateCount());
      TuneEntry(handle, m, n, k, it->second, candidates, A, B, C, stream, workspace, workspace_size);
    }
    desc = it->second.desc;
    layout_B = it->second.layout_B;
    layout_A = it->second.layout_A;
    layout_C = it->second.layout_C;
    algo = it->second.algo;
    algo_valid = it->second.algo_valid;
  }

  if (!algo_valid) return HIPBLAS_STATUS_NOT_SUPPORTED;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  return hipblasLtMatmul(handle, desc, &alpha, B, layout_B, A, layout_A, &beta, C, layout_C, C, layout_C, &algo,
                         workspace, workspace_size, stream);
}

template hipblasStatus_t InvokeHipBlasLtGemm<float>(hipblasLtHandle_t, int, int, int, const void*, const void*, void*,
                                                    hipStream_t, void*, size_t);
template hipblasStatus_t InvokeHipBlasLtGemm<__half>(hipblasLtHandle_t, int, int, int, const void*, const void*, void*,
                                                     hipStream_t, void*, size_t);
template hipblasStatus_t InvokeHipBlasLtGemm<hip_bfloat16>(hipblasLtHandle_t, int, int, int, const void*, const void*,
                                                           void*, hipStream_t, void*, size_t);

template hipblasStatus_t InvokeRocBlasGemm<float>(hipblasHandle_t, int, int, int, const void*, const void*, void*,
                                                  hipStream_t);
template hipblasStatus_t InvokeRocBlasGemm<__half>(hipblasHandle_t, int, int, int, const void*, const void*, void*,
                                                   hipStream_t);
template hipblasStatus_t InvokeRocBlasGemm<hip_bfloat16>(hipblasHandle_t, int, int, int, const void*, const void*,
                                                         void*, hipStream_t);

}  // namespace hygon
}  // namespace llm_kernels
