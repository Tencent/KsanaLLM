/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "data_hub/model_input.h"
#include "data_hub/model_output.h"
#include "runtime/model_instance.h"
#include "utils/status.h"

namespace ksana_llm {

class ModelExecutor {
 public:
  Status Forward(std::shared_ptr<NewModelInput> model_input, std::shared_ptr<NewModelOutput> model_output);

  void SetModelInstance(std::shared_ptr<ModelInstance> model_instance);
  void SetModelWeight(std::shared_ptr<WeightInstanceInterface> model_weight);
  void SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);

 private:
  std::shared_ptr<ModelInstance> model_instance_ = nullptr;
  std::shared_ptr<WeightInstanceInterface> model_weight_ = nullptr;
  std::shared_ptr<BlockAllocatorManager> block_allocator_manager_ = nullptr;
};

}  // namespace ksana_llm
