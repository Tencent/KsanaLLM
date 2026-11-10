/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <functional>
#include <memory>

#include "configure/schedule_config_parser.h"
#include "utils/status.h"

namespace ksana_llm {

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
};

// DCU cache-free PIECEWISE prefill owner. Token-wise segments use a token-bucket
// key; attention remains eager. CommonModel serializes access with forward_mutex_.
class GraphExecutor {
 public:
  GraphExecutor(GraphExecutionConfig config, std::unique_ptr<DeviceGraphBackend> backend);
  ~GraphExecutor();
  GraphExecutor(const GraphExecutor&) = delete;
  GraphExecutor& operator=(const GraphExecutor&) = delete;

  bool Available() const;
  Status CheckUsable() const;
  bool EnabledFor(size_t actual_tokens) const;
  bool HasProgram(const GraphExecuteRequest& request) const;
  Status Execute(const GraphExecuteRequest& request, const std::function<Status()>& workload,
                 const std::function<Status()>& fallback);

 private:
  friend class GraphCaptureContext;
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Active only during a startup warmup/capture. Runners retain stable tensor views
// and execute with the current batch metadata each time a program is replayed.
class GraphCaptureContext {
 public:
  static bool IsPiecewiseActive();
  static size_t BucketTokens();
  static Status RunEager(std::unique_ptr<GraphEagerRunner> runner);
};

std::unique_ptr<DeviceGraphBackend> CreateDeviceGraphBackend();

}  // namespace ksana_llm
