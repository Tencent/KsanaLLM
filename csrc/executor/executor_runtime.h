/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "executor/executor_request_manager.h"
#include "executor/model_builder.h"
#include "executor/model_executor.h"
#include "executor/model_sampler.h"
#include "runtime/hidden_unit_buffer_pool.h"

namespace ksana_llm {

// The runtime instance, used to execute the real inference process.
// It does not contain any thread itself, but invoked by other pipeline thread.
class ExecutorRuntime {
 public:
  ExecutorRuntime(std::shared_ptr<Environment> env, std::shared_ptr<Context> context);

  // Create model_builder & model_executor & model_sampler.
  Status Initialize();

  void SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime);
  void SetModelInstance(std::shared_ptr<ModelInstance> model_instance);
  void SetModelWeight(std::shared_ptr<WeightInstanceInterface> model_weight);
  void SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);
  void SetHiddenUnitBufferPool(std::shared_ptr<HiddenUnitBufferPool> hidden_unit_buffer_pool);

  Status BuildModelInput(std::shared_ptr<ScheduleOutput> schedule_output, std::shared_ptr<NewModelInput> model_input,
                         const RunMode run_mode);
  Status Forward(std::shared_ptr<NewModelInput> model_input, HiddenUnitDeviceBuffer* hidden_unit,
                 std::shared_ptr<NewModelOutput> model_output);
  Status Sampling(std::shared_ptr<NewModelOutput> model_output, std::shared_ptr<SamplingOutput> sampling_output);
  Status MtpForward(const size_t mtp_step_num, std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                    HiddenUnitDeviceBuffer* hidden_unit, std::shared_ptr<ScheduleOutput> schedule_output);

  // Cache full requests, and update incremental requests.
  void UpdateCachedRequests(std::shared_ptr<ScheduleOutput> schedule_output);

  // Apply incremental patch, get full schedule_output again.
  void RebuildScheduleOutput(std::shared_ptr<ScheduleOutput> schedule_output);

 private:
  std::shared_ptr<Environment> env_ = nullptr;
  std::shared_ptr<Context> context_ = nullptr;

  std::shared_ptr<ModelBuilder> model_builder_ = nullptr;
  std::shared_ptr<ModelExecutor> model_executor_ = nullptr;
  std::shared_ptr<ModelSampler> model_sampler_ = nullptr;

  std::shared_ptr<ModelInstance> model_instance_ = nullptr;
  std::shared_ptr<WeightInstanceInterface> model_weight_ = nullptr;
  std::shared_ptr<BlockAllocatorManager> block_allocator_manager_ = nullptr;

  // The hidden buffer used for manager.
  std::shared_ptr<HiddenUnitBufferPool> hidden_unit_buffer_pool_ = nullptr;

  // Cache all necessary request informations.
  std::shared_ptr<ExecutorRequestManager> executor_request_manager_ = nullptr;
};

}  // namespace ksana_llm
