/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "executor/model_runner.h"

#include <algorithm>

#include "device/device_utils.h"
#include "executor/model_sampler.h"
#include "profiler/profile_event.h"
#include "runtime/fast_path_controller.h"
#include "samplers/sampler.h"
#include "utils/memory_utils.h"
#include "utils/waiter.h"

namespace ksana_llm {

bool ModelRunner::ProducesBuildAheadToken(const ForwardRequest& req) {
  return req.sampling_token_num > 0 && (req.infer_stage == InferStage::kDecode || req.is_last_prefill_step);
}

bool ModelRunner::HasBuildAheadTokenOutput(const std::vector<ForwardRequest>& reqs) {
  return std::any_of(reqs.begin(), reqs.end(), ProducesBuildAheadToken);
}

void ModelRunner::OpenHiddenRecvGate(const std::shared_ptr<NewModelInput>& model_input,
                                     bool previous_step_published_feedback) {
  if (!model_input->hidden_recv_waiter) {
    return;
  }
  PROFILE_EVENT_SCOPE(hidden_recv_local_ready, "Exec.HandleExecute.HiddenRecvLocalReady");
  const bool is_last_stage = context_->global->IsDistributedLastWorker();
  if (!is_last_stage && !hidden_send_done_waiter_->Wait()) {
    return;
  }
#ifdef ENABLE_CUDA
  if (is_last_stage) {
    // The next recv cannot become runnable while the preceding Forward or
    // Sampling still occupies the last stage, including split-fuse chunks.
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }
#endif
  if (previous_step_published_feedback && is_last_stage) {
    preprocess_drain_waiter_->Wait();
  }
  model_input->hidden_recv_waiter->Notify();
}

void ModelRunner::TrackHiddenRecvWaiter(const std::shared_ptr<Waiter>& waiter) {
  std::lock_guard<std::mutex> lock(hidden_recv_waiters_mutex_);
  hidden_recv_waiters_.erase(std::remove_if(hidden_recv_waiters_.begin(), hidden_recv_waiters_.end(),
                                            [](const std::weak_ptr<Waiter>& tracked) { return tracked.expired(); }),
                             hidden_recv_waiters_.end());
  if (terminated_.load(std::memory_order_relaxed)) {
    waiter->Stop();
  } else {
    hidden_recv_waiters_.emplace_back(waiter);
  }
}

void ModelRunner::StopHiddenRecvWaiters() {
  std::vector<std::shared_ptr<Waiter>> live_waiters;
  {
    std::lock_guard<std::mutex> lock(hidden_recv_waiters_mutex_);
    for (const auto& tracked : hidden_recv_waiters_) {
      if (auto waiter = tracked.lock()) {
        live_waiters.emplace_back(std::move(waiter));
      }
    }
    hidden_recv_waiters_.clear();
  }
  for (const auto& waiter : live_waiters) {
    waiter->Stop();
  }
}

void ModelRunner::ReleaseModelInputSlot(size_t slot) {
#ifdef ENABLE_CUDA
  if (model_input_consumed_events_initialized_) {
    EventRecord(model_input_consumed_events_[slot], context_->device->GetPrimaryComputeStream());
  }
#endif
  free_model_input_slots_.Put(slot);
}

std::shared_ptr<Waiter> ModelRunner::PrepareHiddenUnitTransfer(const std::shared_ptr<ScheduleOutput>& schedule_output,
                                                               bool gate_hidden_recv) {
  if (context_->global->IsStandalone()) {
    return nullptr;
  }

  size_t total_forward_token_count = 0;
  for (const auto& req : schedule_output->executor_running_reqs) {
    const size_t skip_token_num = std::max(req->kv_cached_token_num, static_cast<size_t>(req->prefix_cache_len));
    total_forward_token_count += req->forwarding_tokens.size() - skip_token_num;
  }
  std::vector<size_t> hidden_unit_shape;
  GetHiddenShape(total_forward_token_count, hidden_unit_shape);
  const DataType hidden_unit_data_type = GetHiddenDataType();

  std::shared_ptr<Waiter> recv_waiter;
  if (context_->global->IsDistributedWorker()) {
    if (gate_hidden_recv) {
      recv_waiter = std::make_shared<Waiter>(1);
      TrackHiddenRecvWaiter(recv_waiter);
    }
    hidden_unit_buffer_pool_->AddHiddenUnitRecvMeta(hidden_unit_shape, hidden_unit_data_type, recv_waiter);
  }
  if (!context_->global->IsDistributedLastWorker()) {
    hidden_unit_buffer_pool_->AddHiddenUnitSendMeta(hidden_unit_shape, hidden_unit_data_type);
  }
  return recv_waiter;
}

Status ModelRunner::PrepareBuildAheadToken(const std::shared_ptr<NewModelInput>& model_input) {
  if (!FastPathController::GetInstance().IsEnabledAtStartup()) {
    return Status();
  }

  const auto& dependencies = model_input->schedule_output->build_ahead_dependencies;
  if (dependencies.empty()) {
    return Status();
  }
  if (context_->global->IsStandalone()) {
    model_input->prev_ring_dev =
        executor_runtime_->GetModelSampler()->GetSampler()->GetRingSlot(model_input->slot_index ^ 1u);
    return Status();
  }
  if (!context_->global->IsDistributedMaster()) {
    return Status();
  }

  auto dependency_token_is_buffered = [this](const std::pair<int64_t, size_t>& dependency) {
    auto source_it = pending_build_ahead_tokens_.find(dependency.second);
    return source_it != pending_build_ahead_tokens_.end() && source_it->second.count(dependency.first) != 0;
  };
  while (!std::all_of(dependencies.begin(), dependencies.end(), dependency_token_is_buffered)) {
    const auto token_handoff_output = token_handoff_queue_->Get();
    if (token_handoff_output == nullptr) {
      return Status();
    }
    for (const auto& [req_id, token] : token_handoff_output->build_ahead_tokens) {
      pending_build_ahead_tokens_[token_handoff_output->schedule_id][req_id] = token;
    }
  }

  // Host representation of the replacement ring: [entry_count, request_id, token, ...].
  std::vector<int64_t> host_ring_payload = {static_cast<int64_t>(dependencies.size())};
  host_ring_payload.reserve(1 + 2 * dependencies.size());
  for (const auto& [req_id, source_schedule_id] : dependencies) {
    host_ring_payload.push_back(req_id);
    host_ring_payload.push_back(pending_build_ahead_tokens_.at(source_schedule_id).at(req_id));
    auto& source_tokens = pending_build_ahead_tokens_.at(source_schedule_id);
    source_tokens.erase(req_id);
    if (source_tokens.empty()) {
      pending_build_ahead_tokens_.erase(source_schedule_id);
    }
  }
  int64_t* device_ring_slot =
      executor_runtime_->GetModelSampler()->GetSampler()->GetRingSlot(model_input->slot_index);
  Memcpy(device_ring_slot, host_ring_payload.data(), host_ring_payload.size() * sizeof(int64_t),
         MEMCPY_HOST_TO_DEVICE);
  model_input->prev_ring_dev = device_ring_slot;
  return Status();
}

void ModelRunner::BroadcastBuildAheadRingSlot(size_t slot) {
  if (context_->global->GetTensorParallelSize() <= 1) {
    return;
  }
  auto model_sampler = executor_runtime_->GetModelSampler();
  KLLM_CHECK_WITH_INFO(model_sampler != nullptr,
                       "build_ahead_enabled but ModelSampler is null in BroadcastBuildAheadRingSlot.");
  auto sampler = model_sampler->GetSampler();
  KLLM_CHECK_WITH_INFO(sampler != nullptr, "build_ahead_enabled but Sampler is null in BroadcastBuildAheadRingSlot.");
  sampler->BroadcastRingSlot(slot, context_->device->GetPrimaryComputeStream());
}

void ModelRunner::WriteBuildAheadRingAfterSampling(const std::shared_ptr<NewModelOutput>& model_output) {
  // 将本步采样结果写入 ring slot: 布局 [count, (req_id, token) * count],
  // 供下一步 ReplaceLastTokenKernel 按 req_id 回填 placeholder.
  // 与 Sampling 同处 PrimaryComputeStream, FIFO 保证先采样后写 ring; count=0 时 kernel 内 no-op.
  if (FastPathController::GetInstance().IsEnabledAtStartup()) {
    auto model_sampler = executor_runtime_->GetModelSampler();
    KLLM_CHECK_WITH_INFO(model_sampler != nullptr,
                         "build_ahead_enabled but ModelSampler is null in HandlePostprocess.");
    auto sampler = model_sampler->GetSampler();
    KLLM_CHECK_WITH_INFO(sampler != nullptr, "build_ahead_enabled but Sampler is null in HandlePostprocess.");
    // TP 下仅 rank 0 持有有效 sampled_tokens；非 0 rank 不写 garbage，靠 BroadcastRingSlot 同步。
    if (context_->device->GetDeviceId() == 0) {
#ifdef ENABLE_KUNLUN
      // Kunlun: single persistent ring + carry-forward/evict. 从 executor_running_reqs 提取 req_ids
      // (BuildSamplingRequest 按此顺序写入 device_output_tokens_), 从 finish_req_ids 提取 evict_ids.
      // split-fuse 已回退: 不再过滤 IsPrefillChunkMidStep, 所有 running reqs 均写入 ring.
      std::vector<int64_t> current_request_ids_host;
      current_request_ids_host.reserve(model_output->schedule_output->executor_running_reqs.size());
      for (const auto& req : model_output->schedule_output->executor_running_reqs) {
        current_request_ids_host.push_back(req->req_id);
      }
      std::vector<int64_t> evict_ids_host;
      for (const auto& dp_finished : model_output->schedule_output->finish_req_ids) {
        evict_ids_host.insert(evict_ids_host.end(), dp_finished.begin(), dp_finished.end());
      }
      sampler->WriteRing(model_output->slot_index, current_request_ids_host, evict_ids_host,
                         context_->device->GetPrimaryComputeStream());
#else
      KLLM_CHECK_WITH_INFO(model_output->cur_pairs_dev != nullptr,
                           "build-ahead enabled but model_output->cur_pairs_dev is null in HandlePostprocess.");
      sampler->WriteRing(model_output->slot_index, model_output->cur_pairs_dev, model_output->B_cur,
                         context_->device->GetPrimaryComputeStream());
#endif
    }
  }
}

}  // namespace ksana_llm
