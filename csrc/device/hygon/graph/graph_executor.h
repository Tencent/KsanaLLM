/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "utils/status.h"

namespace ksana_llm {

enum class GraphExecutionStage { DECODE, PREFILL };
// DFlash draft execution owns a standalone backbone and currently remains eager,
// so only its target-side verification needs a graph workload key.
enum class GraphWorkload { MAIN, MTP_TARGET_VERIFY, MTP_DRAFT, DFLASH_TARGET_VERIFY };

struct GraphRuntimeContext {
  size_t actual_tokens = 0;
  size_t bucket_tokens = 0;
  void* native_stream = nullptr;
};

// PIECEWISE attention reads the current request metadata between captured segments.
class GraphEagerRunner {
 public:
  virtual ~GraphEagerRunner() = default;
  virtual Status Run(const GraphRuntimeContext& context) = 0;
};

class DeviceGraphPool {
 public:
  virtual ~DeviceGraphPool() = default;
};

struct GraphCaptureConfig {
  void* native_stream = nullptr;
  DeviceGraphPool* pool = nullptr;
  GraphCaptureMode mode = GraphCaptureMode::GLOBAL;
};

struct GraphReplayConfig {
  void* native_stream = nullptr;
};

class DeviceGraphSegment {
 public:
  virtual ~DeviceGraphSegment() = default;
  virtual Status Replay(const GraphReplayConfig& config) = 0;
};

class DeviceGraphBackend {
 public:
  virtual ~DeviceGraphBackend() = default;
  virtual const char* Name() const = 0;
  virtual std::unique_ptr<DeviceGraphPool> CreatePool() = 0;
  // A successful begin receives exactly one end/abort attempt. Failed cleanup
  // must report an unusable context; subsequent model work then fails closed.
  virtual Status BeginCapture(const GraphCaptureConfig& config) = 0;
  virtual bool CaptureContextUsable() const = 0;
  virtual Status EndCapture(std::unique_ptr<DeviceGraphSegment>* segment) = 0;
  virtual Status AbortCapture() = 0;
  virtual Status Synchronize(void* native_stream) = 0;
};

struct GraphExecuteRequest {
  size_t actual_tokens = 0;
  size_t bucket_tokens = 0;
  size_t input_slot = 0;
  bool startup_capture = false;
  void* native_stream = nullptr;
  GraphExecutionStage stage = GraphExecutionStage::PREFILL;
  GraphExecutionMode mode = GraphExecutionMode::PIECEWISE;
  GraphWorkload workload = GraphWorkload::MAIN;
  size_t sequence_bucket = 0;
  size_t batch_size = 0;
  // Full attention captures a query partition and each partition's KV-table stride.
  std::vector<size_t> query_shape;
};

// Existing DCU graph owner: token-wise piecewise regions and shape-specific full decode.
// CommonModel serializes the main and draft entry points around this shared cache.
class GraphExecutor {
 public:
  GraphExecutor(GraphExecutionConfig config, std::unique_ptr<DeviceGraphBackend> backend);
  ~GraphExecutor();
  GraphExecutor(const GraphExecutor&) = delete;
  GraphExecutor& operator=(const GraphExecutor&) = delete;

  bool Available() const;
  Status CheckUsable() const;
  bool EnabledFor(size_t actual_tokens) const;
  bool EnabledFor(GraphExecutionStage stage, size_t actual_tokens, size_t batch_size) const;
  bool HasProgram(const GraphExecuteRequest& request) const;
  Status Execute(const GraphExecuteRequest& request, const std::function<Status()>& workload,
                 const std::function<Status()>& fallback);

 private:
  friend class GraphCaptureContext;
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Active during a shape warmup/capture. Runners retain stable tensor views
// and execute with the current batch metadata each time a program is replayed.
class GraphCaptureContext {
 public:
  static bool IsPiecewiseActive();
  static bool IsCapturing();
  static bool IsFullActive();
  static size_t BucketTokens();
  static Status RunEager(std::unique_ptr<GraphEagerRunner> runner);
};

std::unique_ptr<DeviceGraphBackend> CreateDeviceGraphBackend();

}  // namespace ksana_llm
