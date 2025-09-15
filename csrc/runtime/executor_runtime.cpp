/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/executor_runtime.h"
#include "data_hub/data_hub.h"

namespace ksana_llm {

ExecutorRuntime::ExecutorRuntime(std::shared_ptr<Environment> env, std::shared_ptr<Context> context) {
  env_ = env;
  context_ = context;
}

void ExecutorRuntime::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
}

void ExecutorRuntime::SetModelWeight(std::shared_ptr<WeightInstanceInterface> model_weight) {
  model_weight_ = model_weight;
}

void ExecutorRuntime::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
}

Status ExecutorRuntime::Initialize() {
  // Allocate necessary device memory after block manager initialized.
  if (!context_->global->IsStandalone()) {
    GetHiddenUnitBufferPool()->PreAllocateDeviceBuffer();
  }
  InitHiddenUnitsMetaInfoMap(1);

  model_builder_ = std::make_shared<ModelBuilder>(context_);
  model_builder_->SetModelInstance(model_instance_);
  model_builder_->SetBlockAllocatorManager(block_allocator_manager_);

  model_executor_ = std::make_shared<ModelExecutor>();
  model_executor_->SetModelInstance(model_instance_);
  model_executor_->SetModelWeight(model_weight_);
  model_executor_->SetBlockAllocatorManager(block_allocator_manager_);

  model_sampler_ = std::make_shared<ModelSampler>(env_, context_);
  return Status();
}

Status ExecutorRuntime::BuildModelInput(std::shared_ptr<ScheduleOutput> schedule_output,
                                        std::shared_ptr<NewModelInput> model_input) {
  return model_builder_->BuildModelInput(schedule_output, model_input);
}

Status ExecutorRuntime::Forward(std::shared_ptr<NewModelInput> model_input,
                                std::shared_ptr<NewModelOutput> model_output) {
  return model_executor_->Forward(model_input, model_output);
}

Status ExecutorRuntime::Sampling(std::shared_ptr<NewModelOutput> model_output,
                                 std::shared_ptr<SamplingOutput> sampling_output) {
  return model_sampler_->Sampling(model_output, sampling_output);
}

}  // namespace ksana_llm
