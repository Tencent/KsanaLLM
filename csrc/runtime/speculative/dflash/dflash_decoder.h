/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "runtime/speculative/common/spec_scheduling_info.h"
#include "runtime/speculative/dflash/dflash_runtime.h"
#include "utils/waiter.h"

namespace ksana_llm {

class ExecutorInferRequest;
class ModelBuilder;
class ScheduleOutput;

// Correctness-first DFlash2 orchestration. The initial path is intentionally
// eager, greedy-only and batch=1; unsupported requests fail explicitly.
class DFlashDecoder {
 public:
  DFlashDecoder(std::shared_ptr<DFlashRuntime> runtime, ModelBuilder* model_builder, std::mutex* infer_req_mutex);

  Status ExecuteForward(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                        std::shared_ptr<ScheduleOutput> schedule_output);
  SpecSchedulingInfo GetSchedulingInfo() const;
  std::shared_ptr<Waiter> GetPrevDoneWaiter() const { return prev_done_; }
  void Shutdown();

 private:
  std::shared_ptr<DFlashRuntime> runtime_;
  ModelBuilder* model_builder_ = nullptr;
  std::mutex* infer_req_mutex_ = nullptr;
  std::shared_ptr<Waiter> prev_done_;

  Tensor embeddings_;
  Tensor hidden_;
  Tensor candidate_ids_;
  Tensor unary_logits_;
  Tensor projected_hidden_;
  Tensor scores_;
  Tensor anchor_ids_;
  Tensor uniforms_;
  Tensor temperatures_;
  Tensor greedy_;
  Tensor sampled_tokens_;
  Tensor q_rows_;
};

}  // namespace ksana_llm
