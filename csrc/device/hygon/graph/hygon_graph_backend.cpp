/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "device/hygon/graph/graph_executor.h"

#ifdef ENABLE_DCU

#  include <ATen/hip/HIPGraph.h>
#  include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#  include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#  include <hip/hip_runtime.h>

#  include <exception>
#  include <memory>
#  include <string>

namespace ksana_llm {
namespace {

Status HipStatus(hipError_t error, const char* operation, RetCode code = RET_RUNTIME_FAILED) {
  if (error == hipSuccess) {
    return Status();
  }
  return Status(code, std::string("HIP graph operation failed at ") + operation + ": " + hipGetErrorString(error));
}

Status AtenGraphStatus(const std::exception& error, const char* operation, RetCode code) {
  return Status(code, std::string("ATen HIP graph operation failed at ") + operation + ": " + error.what());
}

hipStreamCaptureMode ToHipCaptureMode(GraphCaptureMode mode) {
  switch (mode) {
    case GraphCaptureMode::GLOBAL:
      return hipStreamCaptureModeGlobal;
    case GraphCaptureMode::RELAXED:
      return hipStreamCaptureModeRelaxed;
    case GraphCaptureMode::THREAD_LOCAL:
    default:
      return hipStreamCaptureModeThreadLocal;
  }
}

class HygonGraphPool final : public DeviceGraphPool {
 public:
  HygonGraphPool() : handle_(at::cuda::graph_pool_handle()) {}

  const c10::MempoolId_t& Handle() const { return handle_; }

 private:
  c10::MempoolId_t handle_;
};

// Empty-segment detection requires access to the captured raw graph. Keep it
// through node inspection and executable instantiation, then release only the
// raw graph while retaining graph_exec_ for replay.
class HygonCUDAGraph final : public at::cuda::CUDAGraph {
 public:
  HygonCUDAGraph() : at::cuda::CUDAGraph(/*keep_graph=*/true) {}

  Status InstantiateAndReleaseRawGraph() {
    try {
      instantiate();
    } catch (const std::exception& error) {
      return AtenGraphStatus(error, "CUDAGraph::instantiate", RET_GRAPH_CAPTURE_FAILED);
    }
    if (!has_graph_exec_) {
      return Status(RET_GRAPH_CAPTURE_FAILED, "ATen HIP graph instantiate returned without an executable graph.");
    }
    if (!has_graph_ || graph_ == nullptr) {
      return Status(RET_GRAPH_CAPTURE_FAILED, "ATen HIP graph raw graph is unavailable after instantiate.");
    }
    const hipError_t status = hipGraphDestroy(graph_);
    if (status != hipSuccess) {
      return HipStatus(status, "hipGraphDestroy(raw graph)", RET_GRAPH_CAPTURE_FAILED);
    }
    graph_ = nullptr;
    has_graph_ = false;
    return Status();
  }
};

class HygonGraphSegment final : public DeviceGraphSegment {
 public:
  HygonGraphSegment(std::unique_ptr<HygonCUDAGraph> graph, c10::DeviceIndex device_index)
      : graph_(std::move(graph)), device_index_(device_index) {}

  Status Replay(const GraphReplayConfig& config) override {
    if (config.native_stream == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "ATen HIP graph replay requires a native stream.");
    }
    try {
      auto torch_stream = c10::hip::getStreamFromExternalMasqueradingAsCUDA(
          static_cast<hipStream_t>(config.native_stream), device_index_);
      c10::hip::HIPStreamGuardMasqueradingAsCUDA stream_guard(torch_stream);
      graph_->replay();
      return Status();
    } catch (const std::exception& error) {
      return AtenGraphStatus(error, "CUDAGraph::replay", RET_GRAPH_REPLAY_FAILED);
    }
  }

 private:
  // CUDAGraph owns the HIP executable and retains a reference to the program's
  // shared PyTorch graph allocator pool.
  std::unique_ptr<HygonCUDAGraph> graph_;
  c10::DeviceIndex device_index_ = -1;
};

class HygonGraphBackend final : public DeviceGraphBackend {
 public:
  const char* Name() const override { return "ATenHIPGraph"; }

  std::unique_ptr<DeviceGraphPool> CreatePool() override { return std::make_unique<HygonGraphPool>(); }

  bool CaptureContextUsable() const override { return capture_context_usable_; }

  Status BeginCapture(const GraphCaptureConfig& config) override {
    if (!capture_context_usable_) return Status(RET_GRAPH_CAPTURE_FAILED, "ATen HIP capture context is unusable.");
    if (capturing_) {
      return Status(RET_GRAPH_CAPTURE_FORBIDDEN_API, "ATen HIP graph capture is already active.");
    }
    if (config.native_stream == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "ATen HIP graph capture requires a native stream.");
    }
    if (config.pool == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "ATen HIP graph capture requires a program allocator pool.");
    }
    // Pools are created by this backend and owned by the executor until all
    // captured programs and segments have been destroyed.
    auto* hygon_pool = static_cast<HygonGraphPool*>(config.pool);

    int device_index = -1;
    STATUS_CHECK_RETURN(HipStatus(hipGetDevice(&device_index), "hipGetDevice"));
    capture_stream_ = static_cast<hipStream_t>(config.native_stream);
    capture_device_index_ = static_cast<c10::DeviceIndex>(device_index);

    try {
      auto torch_stream = c10::hip::getStreamFromExternalMasqueradingAsCUDA(capture_stream_, capture_device_index_);
      capture_stream_guard_ = std::make_unique<c10::hip::HIPStreamGuardMasqueradingAsCUDA>(torch_stream);
      capture_graph_ = std::make_unique<HygonCUDAGraph>();

      // Segments and programs replay serially in capture order on the primary
      // stream, allowing the executor to share this ATen allocator pool.
      capture_graph_->capture_begin(hygon_pool->Handle(), ToHipCaptureMode(config.mode));
      capturing_ = true;
      return Status();
    } catch (const std::exception& error) {
      // capture_begin may fail after changing ATen allocator/runtime state; reset alone is not proof of recovery.
      capture_context_usable_ = false;
      capture_graph_.reset();
      capture_stream_guard_.reset();
      capture_stream_ = nullptr;
      capture_device_index_ = -1;
      return AtenGraphStatus(error, "CUDAGraph::capture_begin", RET_GRAPH_CAPTURE_FAILED);
    }
  }

  Status EndCapture(std::unique_ptr<DeviceGraphSegment>* segment) override {
    if (segment == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "ATen HIP graph capture requires a non-null output handle.");
    }
    segment->reset();
    if (!capturing_) {
      return Status(RET_GRAPH_CAPTURE_FORBIDDEN_API, "ATen HIP graph capture is not active.");
    }

    const char* operation = "CUDAGraph::capture_end";
    try {
      capture_graph_->capture_end();
      capturing_ = false;  // Later instantiation errors can be retried: stream capture itself ended cleanly.
      size_t node_count = 0;
      const hipError_t nodes_status = hipGraphGetNodes(capture_graph_->raw_cuda_graph(), nullptr, &node_count);
      if (nodes_status != hipSuccess) {
        capture_graph_.reset();
        ResetCaptureState();
        return HipStatus(nodes_status, "hipGraphGetNodes", RET_GRAPH_CAPTURE_FAILED);
      }
      if (node_count == 0) {
        capture_graph_.reset();
        ResetCaptureState();
        return Status();
      }
      operation = "CUDAGraph::instantiate";
      Status instantiate_status = capture_graph_->InstantiateAndReleaseRawGraph();
      if (!instantiate_status.OK()) {
        capture_graph_.reset();
        ResetCaptureState();
        return instantiate_status;
      }
      *segment = std::make_unique<HygonGraphSegment>(std::move(capture_graph_), capture_device_index_);
      ResetCaptureState();
      return Status();
    } catch (const std::exception& error) {
      if (capturing_) capture_context_usable_ = false;
      capture_graph_.reset();
      ResetCaptureState();
      return AtenGraphStatus(error, operation, RET_GRAPH_CAPTURE_FAILED);
    }
  }

  Status AbortCapture() override {
    if (!capturing_) return Status();
    try {
      // ATen does not expose a separate abort primitive. Ending and discarding
      // the graph is the documented way to leave stream capture while keeping
      // the program allocator pool unreferenced by the failed session.
      capture_graph_->capture_end();
      capture_graph_.reset();
      ResetCaptureState();
      return Status();
    } catch (const std::exception& error) {
      capture_graph_.reset();
      ResetCaptureState();
      capture_context_usable_ = false;
      return AtenGraphStatus(error, "CUDAGraph::capture_end(abort)", RET_GRAPH_CAPTURE_FAILED);
    }
  }

  Status Synchronize(void* native_stream) override {
    if (native_stream == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "ATen HIP graph synchronization requires a native stream.");
    }
    return HipStatus(hipStreamSynchronize(static_cast<hipStream_t>(native_stream)), "hipStreamSynchronize");
  }

 private:
  void ResetCaptureState() {
    capturing_ = false;
    capture_stream_guard_.reset();
    capture_stream_ = nullptr;
    capture_device_index_ = -1;
  }

 private:
  bool capturing_ = false;
  bool capture_context_usable_ = true;
  hipStream_t capture_stream_ = nullptr;
  c10::DeviceIndex capture_device_index_ = -1;
  std::unique_ptr<c10::hip::HIPStreamGuardMasqueradingAsCUDA> capture_stream_guard_;
  std::unique_ptr<HygonCUDAGraph> capture_graph_;
};

}  // namespace

std::unique_ptr<DeviceGraphBackend> CreateDeviceGraphBackend() { return std::make_unique<HygonGraphBackend>(); }

}  // namespace ksana_llm

#endif
