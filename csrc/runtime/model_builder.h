/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "data_hub/model_input.h"
#include "data_hub/schedule_output.h"
#include "utils/status.h"

namespace ksana_llm {

class ModelBuilder {
 public:
  explicit ModelBuilder(std::shared_ptr<Context> context);
  Status BuildModelInput(std::shared_ptr<ScheduleOutput> schedule_output, std::shared_ptr<NewModelInput> model_input);

  void SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);

  void SetModelInstance(std::shared_ptr<ModelInstance> model_instance);

 private:
  // Build forward request, group by model name and stage.
  void BuildForwardRequests(size_t multi_batch_id, std::vector<std::shared_ptr<ExecutorInferRequest>> &reqs,
                            std::unordered_map<InferStage, std::vector<ForwardRequest>> &grouped_reqs);

  void BuildForwardRequestFromInferRequest(ForwardRequest &forward_req,
                                           std::shared_ptr<ExecutorInferRequest> &infer_req, uint32_t layer_num,
                                           std::vector<float *> logits_buf);

  // Build ATB KV cache block ids
  void BuildFlatKVCacheBlkIds(uint32_t layer_num, const std::vector<std::vector<int>> &device_block_ids,
                              std::vector<std::vector<int32_t>> &atb_block_ids,
                              std::shared_ptr<BlockAllocatorInterface> block_allocator);

  // Reorder the infer_request list, placing the requests from the Multi-Token Forwarding at the front
  // and the requests from the Single-Token Forwarding at the back.
  void ReorderInferRequests(std::vector<std::shared_ptr<ExecutorInferRequest>> &reqs);

 private:
  std::shared_ptr<Context> context_ = nullptr;

  std::shared_ptr<ModelInstance> model_instance_ = nullptr;
  std::shared_ptr<BlockAllocatorManager> block_allocator_manager_ = nullptr;
};

}  // namespace ksana_llm
