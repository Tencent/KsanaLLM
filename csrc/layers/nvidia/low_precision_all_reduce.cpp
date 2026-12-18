/* Copyright 2026 Tencent Inc. All rights reserved. */
#include "layers/nvidia/low_precision_all_reduce.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#include "kernels/nvidia/triton_args.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {
constexpr int kBlock = 4096;
size_t Blocks(size_t n) { return (n + kBlock - 1) / kBlock; }

Status CudaStatus(cudaError_t error) {
  return error == cudaSuccess ? Status() : Status(RetCode::RET_INFER_FAILED, cudaGetErrorString(error));
}
Status NcclStatus(ncclResult_t error) {
  return error == ncclSuccess ? Status() : Status(RetCode::RET_INFER_FAILED, ncclGetErrorString(error));
}

struct CompletionRecord {
  cudaEvent_t event;
  cudaStream_t stream;
  bool active{true};
  ~CompletionRecord() {
    if (active) cudaEventRecord(event, stream);
  }
  Status Record() {
    auto error = cudaEventRecord(event, stream);
    if (error == cudaSuccess) active = false;
    return CudaStatus(error);
  }
};

void Amax(const __nv_bfloat16* input, float* partials, float* amax, int n, cudaStream_t stream) {
  auto wrapper = Singleton<TritonWrapper>::GetInstance();
  auto first = TritonArgs(&input, &partials, &n);
  wrapper->InvokeTritonKernel("lpar_amax", first.data(), {}, Blocks(n), 1, 1, stream);
  int blocks = static_cast<int>(Blocks(n));
  auto finish = TritonArgs(&partials, &amax, &blocks);
  wrapper->InvokeTritonKernel("lpar_amax_finish", finish.data(), {}, 1, 1, 1, stream);
}

void Quantize(const __nv_bfloat16* input, uint8_t* encoded, float* amax, int n, float cap, LparMode mode,
              cudaStream_t stream) {
  auto args = TritonArgs(&input, &encoded, &amax, &n, &cap);
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("lpar_quantize", args.data(),
                                                              {{"MODE", LparModeName(mode)}},
                                                              (static_cast<size_t>(n) + 1023) / 1024, 1, 1, stream);
}

void Restore(uint8_t* encoded, __nv_bfloat16* output, float* amax, int n, float cap, LparMode mode,
             cudaStream_t stream) {
  auto args = TritonArgs(&encoded, &output, &amax, &n, &cap);
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("lpar_restore", args.data(),
                                                              {{"MODE", LparModeName(mode)}},
                                                              (static_cast<size_t>(n) + 1023) / 1024, 1, 1, stream);
}
}  // namespace

LparMode ParseLparMode(const char* value) {
  if (value == nullptr || std::string(value) == "bf16") return LparMode::kBf16;
  if (std::string(value) == "fp8") return LparMode::kFp8;
  return LparMode::kInvalid;
}

LparThreshold ParseLparThreshold(const char* value) {
  if (value == nullptr || std::string(value) == "auto") return {LparThresholdKind::kAuto, 0};
  if (std::string(value) == "inf") return {};
  const std::string text(value);
  uint64_t bytes = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), bytes);
  if (text.empty() || parsed.ec != std::errc() || parsed.ptr != text.data() + text.size()) {
    return {LparThresholdKind::kInvalid, 0};
  }
  return {LparThresholdKind::kBytes, bytes};
}

std::string LparThresholdName(const LparThreshold& threshold) {
  switch (threshold.kind) {
    case LparThresholdKind::kDisabled:
      return "inf";
    case LparThresholdKind::kAuto:
      return "auto";
    case LparThresholdKind::kBytes:
      return std::to_string(threshold.bytes);
    default:
      return "invalid";
  }
}

const char* LparModeName(LparMode mode) {
  switch (mode) {
    case LparMode::kBf16:
      return "bf16";
    case LparMode::kFp8:
      return "fp8";
    default:
      return "invalid";
  }
}

float LparEncodingLimit(LparMode mode, int world) {
  if (world < 1) return 0;
  if (mode != LparMode::kFp8) return 0;
  const int exponent = static_cast<int>(std::floor(std::log2(448.0 / world) - (world - 1) * std::log2(1.0625)));
  if (exponent < -6) return 0;  // Less than E4M3's minimum normal: unvalidated large group.
  return std::ldexp(1.0f, exponent);
}

Status AgreeLparConfiguration(ncclComm_t comm, uint64_t signature, cudaStream_t stream) {
  int world = 1;
  STATUS_CHECK_RETURN(NcclStatus(ncclCommCount(comm, &world)));
  uint64_t* device = nullptr;
  STATUS_CHECK_RETURN(CudaStatus(cudaMallocAsync(&device, (world + 1) * sizeof(uint64_t), stream)));
  std::vector<uint64_t> all(world);
  Status status = CudaStatus(cudaMemcpyAsync(device, &signature, sizeof(signature), cudaMemcpyHostToDevice, stream));
  if (status.OK()) status = NcclStatus(ncclAllGather(device, device + 1, 1, ncclUint64, comm, stream));
  if (status.OK())
    status =
        CudaStatus(cudaMemcpyAsync(all.data(), device + 1, world * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
  if (status.OK()) status = CudaStatus(cudaStreamSynchronize(stream));
  cudaFreeAsync(device, stream);
  if (!status.OK()) return status;
  if (!std::all_of(all.begin(), all.end(), [signature](uint64_t value) { return value == signature; })) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR mode/policy differs across TP ranks");
  }
  return Status();
}

Status CheckLparNcclSupport(int header_version, int runtime_version, int sm) {
  // NCCL 2.24.3 introduced FP8; 2.25.1 introduced Blackwell support.
  // The minimum is necessary, not sufficient: a custom runtime can omit GPU code.
  if (header_version < NCCL_VERSION(2, 24, 3)) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "NCCL headers lack native E4M3 SUM (requires >=2.24.3)");
  }
  if (runtime_version < NCCL_VERSION(2, 24, 3)) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  "Loaded NCCL " + std::to_string(runtime_version) + " lacks native E4M3 SUM (requires >=2.24.3)");
  }
  if (sm < 90) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "NCCL E4M3 SUM requires SM90 or later");
  }
  if (sm >= 100 && (header_version < NCCL_VERSION(2, 25, 1) || runtime_version < NCCL_VERSION(2, 25, 1))) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  "NCCL headers/runtime require >=2.25.1 for Blackwell; loaded=" + std::to_string(runtime_version));
  }
  return Status();
}

Status GetLparNcclSupport(int sm, int* runtime_version) {
  STATUS_CHECK_RETURN(NcclStatus(ncclGetVersion(runtime_version)));
  return CheckLparNcclSupport(NCCL_VERSION_CODE, *runtime_version, sm);
}

Status AgreeLparInitialization(ncclComm_t comm, const Status& local, cudaStream_t stream) {
  if (!comm) return local;
  const auto agreement = AgreeLparConfiguration(comm, local.OK() ? 1 : 0, stream);
  if (!agreement.OK()) {
    return Status(RetCode::RET_INFER_FAILED, "LPAR initialization failed on a TP rank: " + agreement.GetMessage() +
                                                 (local.OK() ? "" : "; local: " + local.GetMessage()));
  }
  return local;
}

size_t LowPrecisionAllReduce::GetWorkspaceSize(size_t capacity) {
  const size_t encoded_bytes = std::max(capacity, Blocks(capacity) * sizeof(float));
  return ((encoded_bytes + sizeof(float) - 1) / sizeof(float) + 1) * sizeof(float);
}

Status LowPrecisionAllReduce::Init(ncclComm_t comm, size_t capacity, LparMode mode, cudaStream_t stream,
                                   void* workspace, size_t workspace_bytes) {
  if (device_ != -1) return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR already initialized");
  STATUS_CHECK_RETURN(CudaStatus(cudaGetDevice(&device_)));
  comm_ = comm;
  capacity_ = capacity;
  mode_ = mode;
  if (comm_) STATUS_CHECK_RETURN(NcclStatus(ncclCommCount(comm_, &world_)));
  Status prerequisite;
  if (mode == LparMode::kInvalid || capacity == 0 || capacity > std::numeric_limits<int>::max()) {
    prerequisite =
        Status(RetCode::RET_INVALID_ARGUMENT, "LPAR requires a valid mode and nonempty int32-sized capacity");
  }
  int runtime_version = 0;
  cudaDeviceProp properties{};
  if (prerequisite.OK() && mode == LparMode::kFp8 && world_ > 1) {
    prerequisite = CudaStatus(cudaGetDeviceProperties(&properties, device_));
    if (prerequisite.OK())
      prerequisite = GetLparNcclSupport(properties.major * 10 + properties.minor, &runtime_version);
  }
  STATUS_CHECK_RETURN(AgreeLparInitialization(comm_, prerequisite, stream));
  if (comm_) {
    // Include the actual runtime version even when two different versions both pass.
    const uint64_t signature = (static_cast<uint64_t>(capacity) * UINT64_C(1099511628211)) ^
                               (static_cast<uint64_t>(runtime_version) << 32) ^ (static_cast<uint64_t>(mode) << 16) ^
                               (properties.major * 10 + properties.minor);
    STATUS_CHECK_RETURN(AgreeLparConfiguration(comm_, signature, stream));
  }
  if (mode == LparMode::kBf16 || world_ == 1) {
    initialized_ = true;
    return Status();
  }
  cap_ = LparEncodingLimit(mode, world_);
  if (cap_ == 0) return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR communicator is too large for safe SUM");
  // MAX consumes all partials before quantization writes encoded_. Keep enough
  // space for a float even when a numerical test uses a one-element capacity.
  encoded_bytes_ = std::max(capacity_, Blocks(capacity_) * sizeof(float));
  const size_t required = GetWorkspaceSize(capacity_);
  Status status;
  if (workspace) {
    if (workspace_bytes < required || reinterpret_cast<uintptr_t>(workspace) % alignof(float) != 0) {
      status = Status(RetCode::RET_INVALID_ARGUMENT, "LPAR shared workspace is too small or unaligned");
    } else {
      encoded_ = static_cast<uint8_t*>(workspace);
    }
  } else {
    // Standalone numerical tests may own scratch; serving always supplies the
    // layer workspace. The amax scalar shares the same allocation.
    owns_workspace_ = true;
    status = CudaStatus(cudaMallocAsync(&encoded_, required, stream));
  }
  partials_ = reinterpret_cast<float*>(encoded_);
  if (status.OK()) amax_ = reinterpret_cast<float*>(encoded_ + required - sizeof(float));
  if (status.OK()) status = CudaStatus(cudaMallocHost(&host_amax_, sizeof(float)));
  if (status.OK()) status = CudaStatus(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
  // Load the AOT artifacts before the timed forward, with a tiny zero input.
  __nv_bfloat16* dummy = nullptr;
  if (status.OK()) status = CudaStatus(cudaMallocAsync(&dummy, sizeof(__nv_bfloat16), stream));
  if (status.OK()) status = CudaStatus(cudaMemsetAsync(dummy, 0, sizeof(__nv_bfloat16), stream));
  if (status.OK()) {
    try {
      Amax(dummy, partials_, amax_, 1, stream);
      Quantize(dummy, encoded_, amax_, 1, cap_, mode_, stream);
      Restore(encoded_, dummy, amax_, 1, cap_, mode_, stream);
      status = CudaStatus(cudaEventRecord(done_, stream));
    } catch (const std::exception& e) {
      status = Status(RetCode::RET_INFER_FAILED, e.what());
    }
  }
  if (dummy) cudaFreeAsync(dummy, stream);
  auto sync = CudaStatus(cudaStreamSynchronize(stream));
  if (status.OK()) status = sync;
  // No FP8 collective may start until every rank's workspace and AOT are ready.
  STATUS_CHECK_RETURN(AgreeLparInitialization(comm_, status, stream));
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 24, 3)
  // Exercise the actual loaded NCCL GPU implementation, including its datatype.
  // 256 exact ones cover vectorized SUM as well as scalar handling. TP4/TP8
  // have exact E4M3 sums; this is startup work, never repeated in Forward.
  constexpr size_t kProbeElements = 256;
  const size_t probe_elements = std::min(capacity_, kProbeElements);
  std::array<uint8_t, kProbeElements> probe{};
  status = CudaStatus(cudaMemsetAsync(encoded_, 0x38, probe_elements, stream));  // E4M3 1.0
  STATUS_CHECK_RETURN(AgreeLparInitialization(comm_, status, stream));
  status = NcclStatus(ncclAllReduce(encoded_, encoded_, probe_elements, ncclFloat8e4m3, ncclSum, comm_, stream));
  if (status.OK())
    status = CudaStatus(cudaMemcpyAsync(probe.data(), encoded_, probe_elements, cudaMemcpyDeviceToHost, stream));
  sync = CudaStatus(cudaStreamSynchronize(stream));
  if (status.OK()) status = sync;
  const auto expected = __nv_fp8_e4m3(static_cast<float>(world_)).__x;
  if (status.OK() && !std::all_of(probe.begin(), probe.begin() + probe_elements,
                                  [expected](uint8_t value) { return value == expected; })) {
    status = Status(RetCode::RET_INFER_FAILED, "Loaded NCCL failed the native E4M3 SUM startup probe");
  }
#endif
  status = AgreeLparInitialization(comm_, status, stream);
  initialized_ = status.OK();
  return status;
}

LowPrecisionAllReduce::~LowPrecisionAllReduce() {
  if (device_ == -1) return;
  int previous = device_;
  cudaGetDevice(&previous);
  cudaSetDevice(device_);
  if (done_) cudaEventSynchronize(done_);
  if (encoded_ && owns_workspace_) cudaFree(encoded_);
  if (host_amax_) cudaFreeHost(host_amax_);
  if (done_) cudaEventDestroy(done_);
  cudaSetDevice(previous);
}

size_t LowPrecisionAllReduce::WorkspaceBytes() const { return encoded_ ? GetWorkspaceSize(capacity_) : 0; }

Status LowPrecisionAllReduce::Forward(const __nv_bfloat16* input, __nv_bfloat16* output, size_t elements,
                                      cudaStream_t stream, const LparDiagnostics& diagnostics, void* workspace,
                                      size_t workspace_bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!initialized_ || !input || !output || elements == 0 || elements > capacity_) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Invalid LPAR buffer or element count");
  }
  if (world_ == 1) {
    if (input == output) return Status();
    return CudaStatus(
        cudaMemcpyAsync(output, input, elements * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  }
  if (mode_ == LparMode::kBf16) {
    return NcclStatus(ncclAllReduce(input, output, elements, ncclBfloat16, ncclSum, comm_, stream));
  }
  cudaStreamCaptureStatus capturing;
  STATUS_CHECK_RETURN(CudaStatus(cudaStreamIsCapturing(stream, &capturing)));
  if (capturing != cudaStreamCaptureStatusNone) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Strict LPAR cannot run inside a CUDA Graph capture");
  }
  // Protect scratch even when the execution lane changes its stream.
  STATUS_CHECK_RETURN(CudaStatus(cudaStreamWaitEvent(stream, done_, 0)));
  if (!owns_workspace_) {
    const size_t required = GetWorkspaceSize(capacity_);
    if (!workspace || workspace_bytes < required || reinterpret_cast<uintptr_t>(workspace) % alignof(float) != 0) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR requires its current shared workspace");
    }
    const uintptr_t begin = reinterpret_cast<uintptr_t>(workspace);
    const auto overlaps = [&](const void* pointer) {
      const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
      return address < begin + required && begin < address + elements * sizeof(__nv_bfloat16);
    };
    if (overlaps(input) || overlaps(output)) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR input/output overlaps shared scratch");
    }
    // The manager may grow its Tensor during model construction. Never retain
    // its old address for a later Forward, or free memory owned by the manager.
    encoded_ = static_cast<uint8_t*>(workspace);
    partials_ = reinterpret_cast<float*>(encoded_);
    amax_ = reinterpret_cast<float*>(encoded_ + required - sizeof(float));
  }
  CompletionRecord completion{done_, stream};
  try {
    auto mark = [&](size_t index) {
      return diagnostics.timing_events ? CudaStatus(cudaEventRecord(diagnostics.timing_events[index], stream))
                                       : Status();
    };
    STATUS_CHECK_RETURN(mark(0));
    Amax(input, partials_, amax_, static_cast<int>(elements), stream);
    STATUS_CHECK_RETURN(mark(1));
    STATUS_CHECK_RETURN(NcclStatus(ncclAllReduce(amax_, amax_, 1, ncclFloat32, ncclMax, comm_, stream)));
    STATUS_CHECK_RETURN(mark(2));
    const auto finite_began =
        diagnostics.finite_check_ms ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    STATUS_CHECK_RETURN(CudaStatus(cudaMemcpyAsync(host_amax_, amax_, sizeof(float), cudaMemcpyDeviceToHost, stream)));
    STATUS_CHECK_RETURN(CudaStatus(cudaStreamSynchronize(stream)));
    if (diagnostics.finite_check_ms) {
      *diagnostics.finite_check_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - finite_began).count();
    }
    STATUS_CHECK_RETURN(mark(3));
    if (!std::isfinite(*host_amax_)) {
      return Status(RetCode::RET_INFER_FAILED, "LPAR input contains NaN/Inf on a TP rank; native SUM was not launched");
    }
    Quantize(input, encoded_, amax_, static_cast<int>(elements), cap_, mode_, stream);
    STATUS_CHECK_RETURN(mark(4));
    if (diagnostics.shared_amax) {
      STATUS_CHECK_RETURN(
          CudaStatus(cudaMemcpyAsync(diagnostics.shared_amax, amax_, sizeof(float), cudaMemcpyDeviceToDevice, stream)));
    }
    if (diagnostics.local_encoding) {
      STATUS_CHECK_RETURN(CudaStatus(
          cudaMemcpyAsync(diagnostics.local_encoding, encoded_, elements, cudaMemcpyDeviceToDevice, stream)));
    }
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 24, 3)
    constexpr ncclDataType_t type = ncclFloat8e4m3;
#else
    return Status(RetCode::RET_INVALID_ARGUMENT, "Native E4M3 SUM is unavailable in these NCCL headers");
#endif
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 24, 3)
    STATUS_CHECK_RETURN(NcclStatus(ncclAllReduce(encoded_, encoded_, elements, type, ncclSum, comm_, stream)));
#endif
    STATUS_CHECK_RETURN(mark(5));
    if (diagnostics.reduced_encoding) {
      STATUS_CHECK_RETURN(CudaStatus(
          cudaMemcpyAsync(diagnostics.reduced_encoding, encoded_, elements, cudaMemcpyDeviceToDevice, stream)));
    }
    Restore(encoded_, output, amax_, static_cast<int>(elements), cap_, mode_, stream);
    STATUS_CHECK_RETURN(mark(6));
    return completion.Record();
  } catch (const std::exception& e) {
    return Status(RetCode::RET_INFER_FAILED, e.what());
  }
}

}  // namespace ksana_llm
