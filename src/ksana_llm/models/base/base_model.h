/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/base/base_weight.h"
#include "ksana_llm/models/base/buffer_manager.h"
#include "ksana_llm/runtime/forward_request.h"
#include "ksana_llm/utils/context.h"
#include "ksana_llm/utils/perf_profiler.h"
#include "ksana_llm/utils/status.h"
#include "ksana_llm/utils/tensor.h"
#ifdef ENABLE_CUDA
#  include "ksana_llm/runtime/cuda_graph_runner.h"
#endif

namespace ksana_llm {

enum class RunMode {
  kMain,     // default
  kNextN,    // run MTP next n
};

class BaseModel {
 public:
  // Disable a default constructor
  BaseModel();

  virtual ~BaseModel();

  // Forward model.
  virtual Status Forward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                         std::vector<ForwardRequest>& forward_reqs,
                         bool epilogue, RunMode run_mode = RunMode::kMain) = 0;

  // The output logits pointer on device, used by sampler to avoid memory copy.
  virtual float* GetLogitsPtr() = 0;

  virtual Tensor GetHiddenTensor() = 0;

  // Implement this method if cuda graph is used.
  virtual Status WarmUpCudaGraph() { return Status(); }

  // TODO(robertyuan): remove after CommonModel is deleted
  void PushProfileEvent(const std::string& profile_event_name) { perf_profiler_.PushProfileEvent(profile_event_name); }
  void PopProfileEvent() { perf_profiler_.PopProfileEvent(); }

  // Create Buffer tensor
  Status CreateBufferTensor(Tensor& buf_tensor, const std::vector<size_t> shape, const DataType dtype,
                            const MemoryDevice memory_device = MEMORY_DEVICE) {
    return buffer_mgr_.CreateBufferTensor(buf_tensor, shape, dtype, memory_device);
  }

  BufferManager* GetBufferManager() { return &buffer_mgr_; }
  PerfProfiler* GetPerfProfiler() { return &perf_profiler_; }

 protected:
  std::shared_ptr<Context> context_{nullptr};

  int rank_{0};

  BufferManager buffer_mgr_;

  // Whether cuda graph is enabled.
  bool enable_cuda_graph_ = true;

  PerfProfiler perf_profiler_;

#ifdef ENABLE_CUDA
  // The cuda graph runner.
  CudaGraphRunner cuda_graph_runner_;
#endif

 protected:
  // Log total buffer tensors memory used
  const size_t GetBufferTensorsMemoryUsed() { return buffer_mgr_.GetBufferTensorsMemoryUsed(); }
};

}  // namespace ksana_llm
