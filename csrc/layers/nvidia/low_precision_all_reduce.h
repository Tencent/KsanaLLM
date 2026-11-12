/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

#include "utils/status.h"

namespace ksana_llm {

enum class LparMode : uint32_t { kBf16, kFp8, kInvalid };
LparMode ParseLparMode(const char* value);
const char* LparModeName(LparMode mode);
float LparEncodingLimit(LparMode mode, int world);

// Numeric thresholds are original BF16 input bytes per rank, with strict >.
enum class LparThresholdKind : uint32_t { kDisabled, kAuto, kBytes, kInvalid };
struct LparThreshold {
  LparThresholdKind kind{LparThresholdKind::kDisabled};
  uint64_t bytes{0};
  bool Enabled() const { return kind == LparThresholdKind::kAuto || kind == LparThresholdKind::kBytes; }
};
LparThreshold ParseLparThreshold(const char* value);
std::string LparThresholdName(const LparThreshold& threshold);

// Every member of the actual communicator must call this, including BF16 ranks.
// The host-visible agreement prevents a mismatched environment/policy from
// selecting different collectives later. signature excludes rank/device IDs.
Status AgreeLparConfiguration(ncclComm_t comm, uint64_t signature, cudaStream_t stream);

// Official NCCL feature minima, followed by an executable SUM probe in Init.
// Kept separate from PHB/model policy so the layer and collective share one check.
Status CheckLparNcclSupport(int header_version, int runtime_version, int sm);
Status GetLparNcclSupport(int sm, int* runtime_version);
// All ranks participate even when local workspace/AOT initialization failed.
Status AgreeLparInitialization(ncclComm_t comm, const Status& local, cudaStream_t stream);

// Optional device snapshots for numerical diagnostics only. The caller owns
// buffers sized to elements (encoding) and one float (shared_amax), and waits
// for the execution stream before reading them. Normal serving leaves these null.
struct LparDiagnostics {
  uint8_t* local_encoding{nullptr};
  uint8_t* reduced_encoding{nullptr};
  float* shared_amax{nullptr};
  // Optional seven caller-owned timing events; never set by formal serving.
  const cudaEvent_t* timing_events{nullptr};
  double* finite_check_ms{nullptr};
};

// Production implementation shared with the numerical and timing tests.
// One instance per communicator/execution lane; it never allocates in Forward.
class LowPrecisionAllReduce {
 public:
  LowPrecisionAllReduce() = default;
  ~LowPrecisionAllReduce();
  LowPrecisionAllReduce(const LowPrecisionAllReduce&) = delete;
  LowPrecisionAllReduce& operator=(const LowPrecisionAllReduce&) = delete;

  Status Init(ncclComm_t comm, size_t capacity, LparMode mode, cudaStream_t stream = nullptr, void* workspace = nullptr,
              size_t workspace_bytes = 0);
  Status Forward(const __nv_bfloat16* input, __nv_bfloat16* output, size_t elements, cudaStream_t stream,
                 const LparDiagnostics& diagnostics = {}, void* workspace = nullptr, size_t workspace_bytes = 0);
  static size_t GetWorkspaceSize(size_t capacity);
  size_t WorkspaceBytes() const;
  float EncodingLimit() const { return cap_; }

 private:
  ncclComm_t comm_{nullptr};
  int device_{-1};
  int world_{1};
  size_t capacity_{0};
  LparMode mode_{LparMode::kInvalid};
  float cap_{0};
  uint8_t* encoded_{nullptr};
  // Partials alias encoded_ until quantization starts; stream order protects reuse.
  float* partials_{nullptr};
  size_t encoded_bytes_{0};
  float* amax_{nullptr};
  float* host_amax_{nullptr};
  cudaEvent_t done_{nullptr};
  bool initialized_{false};
  bool owns_workspace_{false};
  std::mutex mutex_;
};

}  // namespace ksana_llm
