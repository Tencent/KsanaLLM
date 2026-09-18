/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_builder.h"

#include "profiler/profile_event.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

ModelBuilder::ModelBuilder(std::shared_ptr<Context> context) : context_(context) {}

void ModelBuilder::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) { model_instance_ = model_instance; }

void ModelBuilder::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
}

void ModelBuilder::SetDraftBlockAllocatorManager(
    std::shared_ptr<BlockAllocatorManager> draft_block_allocator_manager) {
  draft_block_allocator_manager_ = draft_block_allocator_manager;
}

void ModelBuilder::SetSwaBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> swa_block_allocator_manager) {
  swa_block_allocator_manager_ = swa_block_allocator_manager;
}

void ModelBuilder::BuildForwardRequests(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                        std::vector<ForwardRequest>& forward_reqs) {
  PROFILE_EVENT_SCOPE(build_forward_requests, "Exec.BuildModelInput.BuildForwardRequests");
  const size_t attn_dp_group_id = context_->device->GetDeviceId() / context_->global->GetAttentionTensorParallelSize();
  const size_t attn_dp_rank_id = context_->device->GetDeviceId() % context_->global->GetAttentionTensorParallelSize();
  const uint32_t layer_num = model_instance_->GetLayerNum();

  forward_reqs.reserve(reqs.size());
  for (auto& req_ptr : reqs) {
    req_ptr->block_allocator_manager = block_allocator_manager_;
    // DeepSeek-V4: propagate the SWA block allocator manager so the pd_v2
    // dispatcher can resolve this request's SWA block source pointers via
    // ExecutorInferRequest::GetSWABlockPtrs. nullptr when SWA is disabled.
    req_ptr->swa_block_allocator_manager = swa_block_allocator_manager_;
    // EAGLE3: independent draft KV pool, indexed by Target-owned block IDs.
    req_ptr->draft_block_allocator_manager = draft_block_allocator_manager_;
    req_ptr->model_instance = model_instance_;
    req_ptr->step += 1;

    // Pull from per-request cached ForwardRequest. The cache appends new kv_cache_ptrs and
    // atb_kv_cache_base_blk_ids in place across steps instead of rebuilding from scratch.
    ForwardRequest* cached_req = req_ptr->GetForwardRequest(attn_dp_group_id, attn_dp_rank_id, layer_num);

    forward_reqs.emplace_back(*cached_req);
  }
}

Status ModelBuilder::BuildModelInput(std::shared_ptr<ScheduleOutput> schedule_output,
                                     std::shared_ptr<NewModelInput> model_input, RunMode run_mode) {
  PROFILE_EVENT_SCOPE(build_model_input, "Exec.BuildModelInput.Total");
  model_input->schedule_output = schedule_output;
  model_input->run_mode = run_mode;

  {
    PROFILE_EVENT_SCOPE(reorder_infer_requests, "Exec.BuildModelInput.Reorder");
    auto& running_reqs = model_input->schedule_output->executor_running_reqs;
    // Draft hidden is packed in the preceding main-forward row order. Sorting again by
    // the updated token counts would pair one request's draft with another's hidden.
    if (run_mode != RunMode::kNextN) {
      ReorderInferRequests(running_reqs);
    } else {
      // ReorderInferRequests also rebuilds logits_offset after the sort. Keep that part:
      // sampling_token_num is already 1 for this step, so the main-forward offsets are stale.
      size_t logits_offset = 0;
      for (auto& req : running_reqs) {
        req->logits_offset = logits_offset;
        logits_offset += req->sampling_token_num;
      }
    }
  }
  BuildForwardRequests(model_input->schedule_output->executor_running_reqs, model_input->reqs);

  return Status();
}

}  // namespace ksana_llm
