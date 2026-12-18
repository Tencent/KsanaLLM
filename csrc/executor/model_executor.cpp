/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_executor.h"

#include <algorithm>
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

class ScopedForwardContext {
 public:
  ScopedForwardContext(ModelInstance& model, bool profile, bool tensor_save)
      : model_(model), profile_(profile), tensor_save_(tensor_save) {}
  ~ScopedForwardContext() {
    if (profile_) model_.SetForwardProfileMetrics(nullptr, nullptr);
    if (tensor_save_) model_.SetModelPerfTensorSaveContext(ModelPerfTensorSaveContext{});
  }

 private:
  ModelInstance& model_;
  bool profile_;
  bool tensor_save_;
};

}  // namespace

void ModelExecutor::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
}

void ModelExecutor::SetModelWeight(std::shared_ptr<BaseWeight> model_weight) { model_weight_ = model_weight; }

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
  // A split-fuse middle chunk has produced no sampled token yet, so it must never enter the
  // sampling draft pass. NextN still writes that chunk's cache before the filter. That is a
  // property of the chunk, not of bounded-replay prefill:
  // enable_decoder_swa_bounded_replay is DeepSeek-V4.1/CUDA-only, so gating on it left every
  // other model (e.g. GLM MTP on Kunlun) drafting over an unfinished prefill.
  // Keep the scheduler's flag too: bounded-replay prefill (DeepSeek-V4.1/CUDA) sets it on its own inputs, so the
  // V4.1 path keeps its behavior while GLM MTP gets the kMain coverage it was missing.
  if (model_input->run_mode == RunMode::kMain || model_input->needs_middle_prefill_snapshot) {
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
  const bool need_tensor_save =
      model_input->schedule_output && model_input->schedule_output->model_perf_config.tensor_save.enabled;
  ProfileMetrics* profile_root = ResolveProfileRoot(model_input, model_output);
  ForwardPerfMetrics* current_sub = nullptr;
  int64_t forward_begin_ns = 0;
  ScopedForwardContext forward_context(*model_instance_, need_profile, need_tensor_save);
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
#elif defined(ENABLE_KUNLUN)
  const bool glm_mtp = model_instance_->GetBaseModelConfig()->type == "glm5_next" &&
                       model_instance_->GetBaseModel()->GetDraftModel() != nullptr;
  // GLM MTP used to be excluded here because its draft rows and logits were booked per stage. One mixed pass keeps
  // both contiguous in request order (ReorderInferRequests puts [prefill | decode]), so the offsets below cover it.
  if (kunlun_mixed_forward_ || model_input->run_mode == RunMode::kDSpark) {
    if (glm_mtp) {
      size_t logits_row_offset = 0;
      model_output->frozen_logits_offsets.resize(model_input->reqs.size());
      for (size_t i = 0; i < model_input->reqs.size(); ++i) {
        model_input->reqs[i].logits_offset = logits_row_offset;
        model_output->frozen_logits_offsets[i] = logits_row_offset;
        logits_row_offset += model_input->reqs[i].own_logits_row_num;
      }
      model_instance_->GetBaseModel()->SetDraftRowOffset(0);
    }
    // KUNLUN single mixed forward for BOTH kMain and kNextN (CUDA-aligned). reqs are already ordered
    // [prefill | decode] by ReorderInferRequests; attention routes per request by GetType(), so the
    // prefill (flash) and decode (paged) segments run in one pass instead of two sub-forwards.
    // The EAGLE3 draft's aux capture (kMain) and consume (kNextN) now share ONE row layout, so
    // Eagle3DraftRuntime::row_offset_ stays 0 (the former kContext/kDecode SetDraftRowOffset staging is
    // no longer invoked — see model_builder.cpp's kNextN force_flash, which keeps each draft batch
    // uniformly flash or uniformly paged). ModelInstance::Forward ignores the stage arg; kDecode is
    // passed only to mirror the CUDA call.
    result_status =
        model_instance_->Forward(model_weight_, InferStage::kDecode, model_input->reqs, hidden_unit,
                                 model_input->run_mode, slot, prev_ring_dev, gpu_input_already_prepared);
  } else {
    // Runtime fallback (setting.global.enable_kunlun_mixed_forward=false): split sub-forwards,
    // same layout ACL keeps unconditionally.
    result_status = ForwardSplitByStage(model_input, hidden_unit, slot, prev_ring_dev, gpu_input_already_prepared,
                                        model_output.get());
  }
#else
  if (model_instance_->RequiresUnifiedForward()) {
    const bool decode_only =
        std::all_of(model_input->reqs.begin(), model_input->reqs.end(),
                    [](const ForwardRequest& req) { return req.infer_stage == InferStage::kDecode; });
    for (auto& req : model_input->reqs) req.allow_bf16_greedy_logits = decode_only;
    result_status = model_instance_->Forward(model_weight_, InferStage::kDecode, model_input->reqs, hidden_unit,
                                             model_input->run_mode, slot, prev_ring_dev, gpu_input_already_prepared);
  } else {
    result_status = ForwardSplitByStage(model_input, hidden_unit, slot, prev_ring_dev, gpu_input_already_prepared);
  }
#endif
  if (need_profile && current_sub != nullptr) {
    // Spec §5.1: forward_time_ns is always device-synced, independent of sync_ops.
#ifdef ENABLE_CUDA
    DeviceSynchronize();
#endif
    current_sub->forward_time_ns = ModelPerfNowNs() - forward_begin_ns;
  }
  // 透传本步 (req_id, last_offset) 设备指针, 供 HandlePostprocess 内 WriteRing 写入 ring slot.
  // build-ahead 关闭或尚未 fill 时 GetCurBatchPairs 返回 nullptr/0, WriteRing 不会被调用.
  model_instance_->GetCurBatchPairs(slot, &model_output->cur_pairs_dev, &model_output->B_cur);
  model_output->logits_dtype = model_instance_->GetLogitsDtype();
  if (FastPathController::GetInstance().IsEnabledAtStartup()) {
    model_output->frozen_forward_reqs = std::move(model_input->reqs);
  }
  return result_status;
}

#if !defined(ENABLE_CUDA)
// Split kContext -> kDecode sub-forwards. The draft's aux/chain storage is row-0-anchored per
// sub-forward, so without staging, kDecode would overwrite kContext at row 0. Feed the draft the
// running row base of the preceding stage: 0 for kContext (always first), the kContext row count
// for kDecode. Row count of a stage = sum of forwarded token lengths over its requests.
// GLM MTP also appends normed hidden spans and publishes matching sampling offsets.
Status ModelExecutor::ForwardSplitByStage(std::shared_ptr<NewModelInput> model_input,
                                          HiddenUnitDeviceBuffer* hidden_unit, size_t slot,
                                          const int64_t* prev_ring_dev, bool gpu_input_already_prepared,
                                          NewModelOutput* model_output) {
  Status result_status = Status();
  size_t draft_row_offset = 0;
#  ifdef ENABLE_KUNLUN
  const bool glm_mtp = model_instance_->GetBaseModelConfig()->type == "glm5_next" &&
                       model_instance_->GetBaseModel()->GetDraftModel() != nullptr;
  size_t logits_row_offset = 0;
  if (glm_mtp) model_output->frozen_logits_offsets.resize(model_input->reqs.size());
#  endif
  for (const auto& stage : {InferStage::kContext, InferStage::kDecode}) {
    std::vector<ForwardRequest> stage_reqs;
    stage_reqs.reserve(model_input->reqs.size());
    for (size_t i = 0; i < model_input->reqs.size(); ++i) {
      const auto& req = model_input->reqs[i];
      if (req.infer_stage == stage) {
        stage_reqs.emplace_back(req);
#  ifdef ENABLE_KUNLUN
        if (glm_mtp) {
          stage_reqs.back().logits_offset = logits_row_offset;
          model_output->frozen_logits_offsets[i] = logits_row_offset;
          logits_row_offset += req.own_logits_row_num;
        }
#  endif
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
  return result_status;
}
#endif

}  // namespace ksana_llm
