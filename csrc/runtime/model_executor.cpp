/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/model_executor.h"

namespace ksana_llm {

void ModelExecutor::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
}

void ModelExecutor::SetModelWeight(std::shared_ptr<WeightInstanceInterface> model_weight) {
  model_weight_ = model_weight;
}

void ModelExecutor::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
}

Status ModelExecutor::Forward(std::shared_ptr<NewModelInput> model_input,
                              std::shared_ptr<NewModelOutput> model_output) {
  model_output->schedule_output = model_input->schedule_output;
  model_output->multi_batch_id = model_input->multi_batch_id;

  // Alloc resources before forwarding
  model_instance_->AllocResources(model_input->multi_batch_id);

  bool epilogue = model_input->schedule_output->is_sampling ? true : false;
  Status result_status = Status();
  for (auto& [stage, vec_req] : model_input->grouped_reqs) {
    Status status = model_instance_->Forward(model_input->multi_batch_id, model_weight_->GetWeight(), stage, vec_req,
                                             epilogue, RunMode::kMain);
    if (!status.OK()) {
      result_status = status;
    }
  }

  model_instance_->FreeResources(model_input->multi_batch_id);
  return result_status;
}

}  // namespace ksana_llm
