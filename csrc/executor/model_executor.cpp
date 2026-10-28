/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_executor.h"

#include <utility>

#include "models/base/base_model.h"
#include "runtime/fast_path_controller.h"
#include "runtime/profile_metrics.h"

namespace ksana_llm {

namespace {

ForwardMetricsKind MetricsKindFromRunMode(RunMode run_mode) {
  return run_mode == RunMode::kNextN ? ForwardMetricsKind::kSpeculative : ForwardMetricsKind::kMain;
}

ProfileMetrics* ResolveProfileRoot(std::shared_ptr<NewModelInput>& model_input,
                                   std::shared_ptr<NewModelOutput>& model_output) {
  if (model_output->step_metrics != nullptr) {
    return model_output->step_metrics;
  }
  if (model_input->schedule_output && model_input->schedule_output->step_metrics != nullptr) {
    model_output->step_metrics = model_input->schedule_output->step_metrics;
    return model_output->step_metrics;
  }
  return &model_output->profile_metrics;
}

}  // namespace

void ModelExecutor::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
}

void ModelExecutor::SetModelWeight(std::shared_ptr<BaseWeight> model_weight) {
  model_weight_ = model_weight;
}

void ModelExecutor::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
}

Status ModelExecutor::Forward(std::shared_ptr<NewModelInput> model_input, HiddenUnitDeviceBuffer* hidden_unit,
                              std::shared_ptr<NewModelOutput> model_output) {
  model_output->schedule_output = model_input->schedule_output;
  // Propagate run_mode so ModelSampler::Sampling can tell apart main-forward sampling from
  // MTP/DSpark/speculative-forward sampling per call, instead of relying on a persisted request field.
  model_output->run_mode = model_input->run_mode;
  model_output->frozen_middle_prefill_req_ids.clear();
  if (model_input->needs_middle_prefill_snapshot) {
    for (const auto& req : model_input->reqs) {
      if (req.infer_stage == InferStage::kContext && !req.is_last_prefill_step) {
        model_output->frozen_middle_prefill_req_ids.push_back(req.req_id);
      }
    }
  }
  // 慢路径只需保留 logits_offset；build-ahead 在 Forward 后转移完整请求快照。
  if (!FastPathController::GetInstance().IsEnabledAtStartup()) {
    model_output->frozen_logits_offsets.clear();
    model_output->frozen_logits_offsets.reserve(model_input->reqs.size());
    for (const auto& fr : model_input->reqs) {
      model_output->frozen_logits_offsets.push_back(fr.logits_offset);
    }
  }
  const size_t slot = model_input->slot_index;
  const int64_t* prev_ring_dev = model_input->prev_ring_dev;
  model_output->slot_index = slot;

  const bool gpu_input_already_prepared = model_input->gpu_input_ready;
  const bool need_profile = model_input->schedule_output && model_input->schedule_output->enable_profile_metrics;
  if (need_profile) {
    SetModelPerfSyncOps(model_input->schedule_output->model_perf_config.sync_ops);
  }
  const bool need_tensor_save = model_input->schedule_output &&
                                model_input->schedule_output->model_perf_config.tensor_save.enabled;
  ProfileMetrics* profile_root = ResolveProfileRoot(model_input, model_output);
  ForwardPerfMetrics* current_sub = nullptr;
  int64_t forward_begin_ns = 0;
  if (need_profile) {
    const bool is_first_forward = profile_root->forward_metrics.empty();
    current_sub = &profile_root->GetOrCreate(MetricsKindFromRunMode(model_input->run_mode));
    forward_begin_ns = ModelPerfNowNs();
    if (is_first_forward) {
      const int64_t dispatch_ns = model_input->schedule_output->schedule_dispatch_time_ns;
      if (dispatch_ns > 0 && forward_begin_ns >= dispatch_ns) {
        profile_root->schedule_forward_interval_ns = forward_begin_ns - dispatch_ns;
      }
    }
    model_instance_->SetForwardProfileMetrics(profile_root, current_sub);
  }
  if (need_tensor_save) {
    model_instance_->SetModelPerfTensorSaveContext(model_input->schedule_output->model_perf_config.tensor_save);
  }
  Status result_status = Status();
#ifdef ENABLE_CUDA
  result_status =
      model_instance_->Forward(model_weight_, InferStage::kDecode, model_input->reqs, hidden_unit,
                               model_input->run_mode, slot, prev_ring_dev, gpu_input_already_prepared);
#else
  // KUNLUN splits each main/draft step into a kContext then a kDecode sub-forward. The draft's aux/chain
  // storage is row-0-anchored per sub-forward, so without staging, kDecode would overwrite kContext at row 0.
  // Feed the draft the running row base of the preceding stage: 0 for kContext (always first), the kContext
  // row count for kDecode. Row count of a stage = sum of forwarded token lengths over its requests. Non-EAGLE3
  // models no-op SetDraftRowOffset, so this is inert for them.
  size_t draft_row_offset = 0;
  for (const auto& stage : {InferStage::kContext, InferStage::kDecode}) {
    std::vector<ForwardRequest> stage_reqs;
    stage_reqs.reserve(model_input->reqs.size());
    for (const auto& req : model_input->reqs) {
      if (req.infer_stage == stage) {
        stage_reqs.emplace_back(req);
      }
    }
    if (stage_reqs.empty()) {
      continue;
    }
    model_instance_->GetBaseModel()->SetDraftRowOffset(draft_row_offset);
    const Status status =
        model_instance_->Forward(model_weight_, stage, stage_reqs, hidden_unit, model_input->run_mode,
                                 slot, prev_ring_dev, gpu_input_already_prepared);
    if (!status.OK()) {
      result_status = status;
    }
    for (const auto& req : stage_reqs) {
      draft_row_offset += req.GetInputIdsLength();
    }
  }
#endif
  if (need_profile && current_sub != nullptr) {
    // Spec §5.1: forward_time_ns is always device-synced, independent of sync_ops.
#ifdef ENABLE_CUDA
    DeviceSynchronize();
#endif
    current_sub->forward_time_ns = ModelPerfNowNs() - forward_begin_ns;
    model_instance_->SetForwardProfileMetrics(nullptr, nullptr);
  }
  if (need_tensor_save) {
    ModelPerfTensorSaveContext disabled_context;
    model_instance_->SetModelPerfTensorSaveContext(disabled_context);
  }
  // 透传本步 (req_id, last_offset) 设备指针, 供 HandlePostprocess 内 WriteRing 写入 ring slot.
  // build-ahead 关闭或尚未 fill 时 GetCurBatchPairs 返回 nullptr/0, WriteRing 不会被调用.
  model_instance_->GetCurBatchPairs(slot, &model_output->cur_pairs_dev, &model_output->B_cur);
  if (FastPathController::GetInstance().IsEnabledAtStartup()) {
    model_output->frozen_forward_reqs = std::move(model_input->reqs);
  }
  return result_status;
}

}  // namespace ksana_llm
