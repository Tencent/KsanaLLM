/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * 事件驱动调度器：单主线程 + 事件队列实现。
 * ==============================================================================*/

#include "batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.h"

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "batch_scheduler/event_driven_scheduler/continuous_batching_backend.h"
#include "cache_manager/cache_event_publisher.h"
#include "configure/environment.h"
#include "profiler/profile_event.h"
#include "profiler/reporter.h"
#include "profiler/timer.h"
#include "runtime/fast_path_controller.h"
#include "runtime/sampling_output.h"
#include "runtime/schedule_output.h"
#include "utils/logger.h"
#include "utils/request.h"

namespace ksana_llm {

namespace {

bool HasReqInQueue(const std::vector<std::shared_ptr<InferRequest>>& queue, int64_t req_id) {
  for (const auto& req : queue) {
    if (req != nullptr && req->req_id == req_id) {
      return true;
    }
  }
  return false;
}

void RemoveReqByIdFromQueue(std::vector<std::shared_ptr<InferRequest>>& queue, int64_t req_id) {
  queue.erase(std::remove_if(queue.begin(), queue.end(),
                             [req_id](const std::shared_ptr<InferRequest>& req) {
                               return req != nullptr && req->req_id == req_id;
                             }),
              queue.end());
}

}  // namespace

bool EventDrivenScheduleProcessor::HandleStopRequest(const std::shared_ptr<InferRequest>& req, Status ret_status,
                                                     size_t dp_idx) {
  if (req == nullptr) {
    KLLM_LOG_FATAL << "req is nullptr";
    return false;
  }
  // Repeat Stop events: request already stopped and cleaned up, nothing to do.
  if (req->IsStopped()) {
    KLLM_LOG_SCHEDULER << "HandleStopRequest: req_id=" << req->req_id << " already stopped, skip";
    return false;
  }
  KLLM_LOG_SCHEDULER << "HandleStopRequest: req_id=" << req->req_id << " dp_idx=" << dp_idx;

  // Locate the whole schedule-state row containing this request's queues.
  const size_t schedule_state_row_index = LookupScheduleStateRowIndex(req->req_id, "HandleStopRequest");
  DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];

  // Stop request is now actually applied, remove it from in-plan ops.
  // Also clear recompute_req_ids in case this request had a pending recompute that was delayed:
  // the delayed HandleRecomputeRequest will see IsStopped()=true and return early without
  // clearing recompute_req_ids, which would permanently block future OOM-triggered recomputes.
  dp_state.in_plan_schedule_ops.stop_req_ids.erase(req->req_id);
  dp_state.in_plan_schedule_ops.recompute_req_ids.erase(req->req_id);

  // 防御性：如果 req 此刻仍有 inflight_task_（例如 stop 与回包竞态），先清掉再 Stop()。
  // 否则该 req 在 batch.running_reqs 中残留 inflight 标记，会污染状态。
  // 虽然 IsLaunchable 已会 skip IsStopped() 的 req，但 inflight 残留仍是不一致的状态机。
  if (req->HasInflightTask()) {
    req->ResetInflightTask();
  }
  req->Stop();

  // Release blocks and notify clients.
  req->finished = true;
  req->finish_status = ret_status;
  StampOnce(req->finish_time_us);

  // Access-log latency + pd_v2 phase metrics (same derivations as the Python access log)
  const size_t output_token_num =
      req->output_tokens.size() > req->input_tokens.size() ? req->output_tokens.size() - req->input_tokens.size() : 0;
  if (!req->is_mock_req && ret_status.OK() && output_token_num > 0 && req->pd_v2.decode_topology.empty()) {
    const uint64_t arrive = req->timestamp_in_us;
    const uint64_t scheduled = req->scheduled_time_us.load();
    const uint64_t first_token = req->first_token_time_us.load();
    const uint64_t finish = req->finish_time_us.load();

    if (finish >= arrive && arrive > 0) {
      REPORT_METRIC("total_latency_us", finish - arrive);
    }
    REPORT_METRIC("output_token_len", output_token_num);
    REPORT_METRIC("input_token_len", req->input_tokens.size());
    if (scheduled >= arrive && arrive > 0) {
      REPORT_METRIC("waiting_latency_us", scheduled - arrive);
    }
    if (first_token >= arrive && arrive > 0) {
      REPORT_METRIC("ttft_us", first_token - arrive);
    }
    if (output_token_num > 1 && first_token > 0 && finish >= first_token) {
      REPORT_METRIC("tpot_us", (finish - first_token) / (output_token_num - 1));
    }

    // ACCESS 对齐：prefix 总量（hook 路径下可能含全局扩展后的 prefill_start_offset）
    // 与计数器 prefix_cache_hit_token_num（仅本地查询瞬间）不同，这里按请求结束时的成员上报分布。
    if (req->prefix_cache_hit_tokens > 0) {
      REPORT_METRIC("access_prefix_cache_hit_tokens", req->prefix_cache_hit_tokens);
    }
    if (req->request_ptr && req->request_ptr->embedding_cache_hit_count > 0) {
      REPORT_METRIC("access_embedding_cache_hit_count", req->request_ptr->embedding_cache_hit_count);
    }
    {
      const int global_ext = req->global_cache_ext_tokens.load(std::memory_order_relaxed);
      if (global_ext > 0) {
        REPORT_METRIC("access_global_cache_ext_tokens", global_ext);
      }
      const int64_t get_us = req->global_cache_get_us.load(std::memory_order_relaxed);
      if (get_us > 0) {
        REPORT_METRIC("access_global_cache_get_us", get_us);
      }
    }

    // pd_v2 Decode-side phase metrics; only for requests that actually went through a remote
    // Prefill (dispatched > 0). Aggregate / non-pd_v2 requests skip these.
    const uint64_t dispatched = req->pd_v2.prefill_dispatched_time_us.load();
    if (dispatched > 0) {
      const uint64_t blocks_alloc = req->pd_v2.blocks_allocated_time_us.load();
      const uint64_t complete = req->pd_v2.prefill_complete_time_us.load();

      // Decode admission / KV-pool wait: arrive -> KV blocks allocated.
      if (blocks_alloc >= arrive && arrive > 0) {
        REPORT_METRIC("pd_v2_admit_us", blocks_alloc - arrive);
      }
      // Full remote round trip (decode clock) + the peer-Prefill's own-clock segments, which
      // arrive together on PrefillComplete. kv_transfer is the network + KV-transfer residual.
      if (complete >= dispatched) {
        const uint64_t remote_rtt = complete - dispatched;
        const uint64_t pf_queue = req->pd_v2.pf_queue_us.load();
        const uint64_t pf_compute = req->pd_v2.pf_compute_us.load();
        const uint64_t pf_send = req->pd_v2.pf_send_us.load();
        REPORT_METRIC("pd_v2_remote_rtt_us", remote_rtt);
        REPORT_METRIC("pd_v2_pf_queue_us", pf_queue);
        REPORT_METRIC("pd_v2_pf_compute_us", pf_compute);
        REPORT_METRIC("pd_v2_pf_send_us", pf_send);
        const uint64_t pf_total = pf_queue + pf_compute + pf_send;
        if (remote_rtt >= pf_total) {
          REPORT_METRIC("pd_v2_kv_transfer_us", remote_rtt - pf_total);
        }
      }
      // Stall after first token: the first token came from the remote Prefill, but the request
      // still waited in the decode queue for a running-batch slot before token #2.
      if (scheduled >= first_token && first_token > 0) {
        REPORT_METRIC("pd_v2_decode_queue_us", scheduled - first_token);
      }
    }
  }

  // An external async reader still uses the local blocks (and executor-side
  // resources freed by finish_req_ids). Finish the request now so the client is
  // not delayed, but keep every resource until EventReleaseHoldCleared.
  if (req->release_hold) {
    req->release_deferred = true;
    req->release_deferred_dp_idx = dp_idx;
    req->Notify();
    KLLM_LOG_SCHEDULER << "HandleStopRequest: release hold, defer release req_id=" << req->req_id
                       << ", dp_idx=" << dp_idx;
    return false;
  }

  ReleaseStoppedRequest(req, dp_idx, /*notify_client=*/true);
  return true;
}

void EventDrivenScheduleProcessor::ReleaseStoppedRequest(const std::shared_ptr<InferRequest>& req, size_t dp_idx,
                                                         bool notify_client) {
  // Capture req_id up front: req_id_to_req_ptr.erase() below may drop the last
  // owner of `req` when it aliases that map slot.
  const int64_t req_id = req->req_id;
  const size_t schedule_state_row_index = LookupScheduleStateRowIndex(req_id, "ReleaseStoppedRequest");
  DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];

  if (!global_cache_put_tracker_ || !global_cache_put_tracker_->DeferDestructionIfNeeded(req_id, dp_idx)) {
    KLLM_LOG_SCHEDULER << "ReleaseStoppedRequest: immediate release, req_id=" << req_id << ", dp_idx=" << dp_idx;
    dp_cache_managers_[dp_idx]->DestroyFinishedRequest(req_id);
  } else {
    KLLM_LOG_SCHEDULER << "ReleaseStoppedRequest: deferred release (put pending), req_id=" << req_id
                       << ", dp_idx=" << dp_idx;
  }
  req->kv_cache_blocks.clear();
  if (notify_client && !req->is_mock_req) {
    req->Notify();
  }
  dp_state.schedule_ops_for_nodes.stopped_req_ids.push_back(req_id);
  if (schedule_hook_manager_) {
    schedule_hook_manager_->OnEvent(HookEvent(HookEventType::kRequestExited, req_id));
  }
  schedule_state_.req_id_to_req_ptr.erase(req_id);
  schedule_state_.req_to_batch_idx.erase(req_id);
}

void EventDrivenScheduleProcessor::FillLiveReqIds(ScheduleOutput& schedule_output) const {
  // req_id_to_req_ptr holds every admitted, not-yet-released request regardless of which PP batch
  // or queue it sits in — exactly the engine-wide live set the executor needs.
  schedule_output.live_req_ids.clear();
  schedule_output.live_req_ids.reserve(schedule_state_.req_id_to_req_ptr.size());
  for (const auto& entry : schedule_state_.req_id_to_req_ptr) {
    schedule_output.live_req_ids.push_back(entry.first);
  }
}

void EventDrivenScheduleProcessor::HoldReleaseIfNeeded(const std::shared_ptr<InferRequest>& req) {
  // is_last_prefill_step is written at planning time (ContinuousBatchingBackend);
  // nothing may rewrite it between planning and this launch-time check.
  if (!release_hold_predicate_ || !req->is_last_prefill_step || req->infer_stage != InferStage::kContext ||
      req->release_hold_cleared || !release_hold_predicate_(*req)) {
    return;
  }
  req->release_hold = true;
}

EventDrivenScheduleProcessor::ReleaseHoldSettledCallback EventDrivenScheduleProcessor::ConfigureReleaseHold(
    ReleaseHoldPredicate predicate, ReleaseHoldSettledCallback settle_callback) {
  KLLM_CHECK_WITH_INFO(predicate != nullptr, "release hold predicate must not be empty");
  KLLM_CHECK_WITH_INFO(settle_callback != nullptr, "release hold settle callback must not be empty");
  release_hold_predicate_ = std::move(predicate);
  return settle_callback;
}

void EventDrivenScheduleProcessor::ClearReleaseHold(int64_t req_id) {
  auto info = std::make_shared<EventReleaseHoldClearedInfo>();
  info->req_ids.push_back(req_id);
  event_queue_.Put(SchedEvent(std::move(info)));
}

void EventDrivenScheduleProcessor::OnEventReleaseHoldCleared(const std::shared_ptr<EventReleaseHoldClearedInfo>& info) {
  bool has_resource_released = false;
  for (const int64_t req_id : info->req_ids) {
    auto it = schedule_state_.req_id_to_req_ptr.find(req_id);
    if (it == schedule_state_.req_id_to_req_ptr.end() || it->second == nullptr) {
      KLLM_LOG_DEBUG << "OnEventReleaseHoldCleared: req_id=" << req_id << " not tracked, skip";
      continue;
    }
    // Copy: ReleaseStoppedRequest erases the map slot this iterator points to.
    std::shared_ptr<InferRequest> req = it->second;
    req->release_hold_cleared = true;
    req->release_hold = false;
    if (!req->release_deferred) {
      KLLM_LOG_SCHEDULER << "OnEventReleaseHoldCleared: req_id=" << req_id << " cleared before stop";
      continue;
    }
    req->release_deferred = false;
    KLLM_LOG_SCHEDULER << "OnEventReleaseHoldCleared: release deferred req_id=" << req_id;
    ReleaseStoppedRequest(req, req->release_deferred_dp_idx);
    has_resource_released = true;
  }
  if (has_resource_released && schedule_hook_manager_) {
    schedule_hook_manager_->OnEvent(HookEvent(HookEventType::kBlocksFreed));
  }
}

void EventDrivenScheduleProcessor::HandleHookFailAndEnd(const std::shared_ptr<InferRequest>& req, size_t dp_idx,
                                                        const std::string& reason) {
  if (req == nullptr) {
    KLLM_LOG_ERROR << "HandleHookFailAndEnd: req is nullptr";
    return;
  }
  // Already stopped — nothing to clean up.
  if (req->IsStopped()) {
    KLLM_LOG_SCHEDULER << "HandleHookFailAndEnd: req_id=" << req->req_id << " already stopped, skip";
    return;
  }

  // Locate the whole schedule-state row containing this request's queues.
  const size_t schedule_state_row_index = LookupScheduleStateRowIndex(req->req_id, "HandleHookFailAndEnd");
  DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];
  // Capture req_id up front: the final req_id_to_req_ptr.erase() below drops
  // the map's shared_ptr (often the last owner), which would dangle `req`
  // (a reference into that map slot). Use the local for all bookkeeping and
  // the trailing log so nothing dereferences `req` after the erase.
  const int64_t req_id = req->req_id;
  dp_state.preprocessing_reqs.erase(req_id);
  RemoveReqByIdFromQueue(dp_state.prefilling_reqs, req_id);
  RemoveReqByIdFromQueue(dp_state.decoding_reqs, req_id);

  req->Stop();
  // 请求可能已被 GlobalCacheFetcher 拒绝并 Notify，需避免重复通知
  bool already_finished = req->finished;
  req->finished = true;
  // Preserve a more specific terminal status if a deferred-stop set-point
  // already recorded one (RET_REQUEST_TIMEOUT on waiting-timeout,
  // RET_REQUEST_TERMINATED on client abort); only fall back to the generic
  // hook-failure reason for genuine hook failures. A request the pd_v2 Decode hook ended because
  // the token(s) the peer Prefill sampled already complete it is not a failure, so it keeps its
  // OK status.
  const bool completed_by_hook = req->finish_status.OK() && req->IsCompletedBeforeDecode();
  if (req->finish_status.OK() && !completed_by_hook) {
    req->finish_status = Status(RET_RUNTIME_FAILED, reason);
  }
  StampOnce(req->finish_time_us);
  if (req->release_hold) {
    req->release_deferred = true;
    req->release_deferred_dp_idx = dp_idx;
    if (!already_finished) {
      req->Notify();
    }
    KLLM_LOG_SCHEDULER << "HandleHookFailAndEnd: release hold, defer release req_id=" << req_id
                       << ", dp_idx=" << dp_idx;
    return;
  }
  // GlobalCacheQueryHook 的准入失败（P 侧 block 耗尽 / hook 出错）发生在 prefill 前向之前，
  // 此时没有在途传输；仅需遵守 global-cache put 的既有生命周期约束。
  if (!global_cache_put_tracker_ || !global_cache_put_tracker_->DeferDestructionIfNeeded(req_id, dp_idx)) {
    KLLM_LOG_SCHEDULER << "HandleHookFailAndEnd: immediate release, req_id=" << req_id << ", dp_idx=" << dp_idx;
    dp_cache_managers_[dp_idx]->DestroyFinishedRequest(req_id);
  } else {
    KLLM_LOG_SCHEDULER << "HandleHookFailAndEnd: deferred release (put pending), req_id=" << req_id
                       << ", dp_idx=" << dp_idx;
  }
  req->kv_cache_blocks.clear();
  if (!already_finished) {
    req->Notify();
  }
  // This path releases the request internally but skips ReleaseStoppedRequest's stop id; without
  // it the executor never frees the request's resources (compressor slot included).
  dp_state.schedule_ops_for_nodes.stopped_req_ids.push_back(req_id);
  // pd_v2 Decode: 该 req 彻底离场, 从 GlobalCacheQueryHook 的 in-flight 集合移除。
  if (schedule_hook_manager_) {
    schedule_hook_manager_->OnEvent(HookEvent(HookEventType::kRequestExited, req_id));
  }
  schedule_state_.req_id_to_req_ptr.erase(req_id);
  schedule_state_.req_to_batch_idx.erase(req_id);
  if (completed_by_hook) {
    KLLM_LOG_SCHEDULER << "Hook end req_id=" << req_id << ": completed before decoding (stop token / max_new_tokens)";
  } else {
    KLLM_LOG_WARNING << "Hook fail-and-end req_id=" << req_id << ", reason=" << reason;
  }
}

bool EventDrivenScheduleProcessor::HandleRecomputeRequest(const std::shared_ptr<InferRequest>& req, Status ret_status,
                                                          size_t dp_idx) {
  if (req == nullptr) {
    KLLM_LOG_ERROR << "req is nullptr";
    return false;
  }

  // 客户端已取消的请求不应再被 recompute。但它已被移出所有调度队列，直接丢弃事件会让它
  // 永远得不到释放（KV block、compressor slot 全部泄漏），因此改走 HandleStopRequest 完成清理。
  if (req->IsStoppedOrAborted()) {
    if (schedule_state_.req_to_batch_idx.find(req->req_id) == schedule_state_.req_to_batch_idx.end()) {
      KLLM_LOG_SCHEDULER << "req_id=" << req->req_id
                         << " is stopped/aborted and already gone from the schedule state, drop recompute event";
      return false;
    }
    KLLM_LOG_WARNING << "HandleRecomputeRequest: req_id=" << req->req_id
                     << " is stopped/aborted; routing the recompute to HandleStopRequest so it is fully released.";
    return HandleStopRequest(
        req, ret_status.OK() ? Status(RET_REQUEST_TERMINATED, "recompute on a stopped/aborted request") : ret_status,
        dp_idx);
  }

  // Recompute would free blocks an external async reader still uses; fail the
  // request instead so HandleStopRequest defers the release until the hold clears.
  if (req->release_hold) {
    KLLM_LOG_WARNING << "HandleRecomputeRequest: req_id=" << req->req_id
                     << " is under release hold, stop instead of recompute, status=" << ret_status.GetMessage();
    return HandleStopRequest(
        req, ret_status.OK() ? Status(RET_RUNTIME_FAILED, "recompute under release hold") : ret_status, dp_idx);
  }

  // Locate the whole schedule-state row containing this request's queues.
  const size_t schedule_state_row_index = LookupScheduleStateRowIndex(req->req_id, "HandleRecomputeRequest");
  DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];

  // Recompute request is now actually applied, remove it from in-plan ops.
  dp_state.in_plan_schedule_ops.recompute_req_ids.erase(req->req_id);

  // pd_v2 Decode-side: a kv_from_remote request cannot be re-prefilled locally
  // (it would overwrite peer-written KV with a divergent attention path). With
  // swap removed, the only safe preempt path is to release the local KV and
  // re-fetch from a peer Prefill via a full restart through AddInferRequest.
  //
  // pd_v2 Decode 还必须覆盖 kLocal (kv_from_remote=false) 请求：PD decode 下 KV block
  // 分配的唯一所有者是 GlobalCacheQueryHook。若走下面的非 PD 分支把请求直接 push 回
  // prefilling_reqs，它会绕过 hook、空 kv_cache_blocks 滞留在 prefilling_reqs（backend
  // 不是 PD 的分配者，且会被 per-dp step 配额挡住），导致永久 kWaiting / 引擎空转。
  // 因此 PD decode 下所有 recompute 都必须经 HandlePdV2DecodeRestart 重投 AddRequest，
  // 让 hook 链重新分配 block。非 PD 仍走下面的 backend 直接回灌（backend 即分配者，正确）。
  if (req->pd_v2.kv_from_remote || pd_v2_decode_mode_) {
    HandlePdV2DecodeRestart(req, dp_idx);
    return true;
  }

  req->ResetInflightTask();
  req->ResetPlanningTask();
  req->Restart();
  req->ResetPrefillingTokens();
  if (!global_cache_put_tracker_ || !global_cache_put_tracker_->DeferDestructionIfNeeded(req->req_id, dp_idx)) {
    dp_cache_managers_[dp_idx]->DestroyFinishedRequest(req->req_id);
  }
  req->kv_cache_blocks.clear();
  req->accepted_tokens.clear();
  req->generated_tokens.clear();
  req->draft_tokens.clear();
  req->forwarding_tokens.clear();

  // pd_v2 Decode reqs 都是 kv_from_remote, 走上面的 HandlePdV2DecodeRestart, 不会到这里;
  // 此处仅为防御性保持 in-flight 集合一致 (非 pd_v2 路径 defer_admission_on_block_full_=false,
  // kRequestExited 事件为 no-op)。
  if (schedule_hook_manager_) {
    schedule_hook_manager_->OnEvent(HookEvent(HookEventType::kRequestExited, req->req_id));
  }

  if (!HasReqInQueue(dp_state.prefilling_reqs, req->req_id)) {
    dp_state.prefilling_reqs.push_back(req);
  }

  KLLM_LOG_SCHEDULER << "After recompute req_id=" << req->req_id << ". dp_idx=" << dp_idx
                     << ", decoding_reqs=" << dp_state.decoding_reqs.size()
                     << ", prefilling_reqs=" << dp_state.prefilling_reqs.size();

  // Record recomputed reqs for workers
  dp_state.schedule_ops_for_nodes.recomputed_req_ids.push_back(req->req_id);
  return true;
}

size_t EventDrivenScheduleProcessor::LookupScheduleStateRowIndex(int64_t req_id, const char* caller) const {
  auto it = schedule_state_.req_to_batch_idx.find(req_id);
  if (it == schedule_state_.req_to_batch_idx.end()) {
    KLLM_THROW(FormatStr("%s: req_id=%ld not found in req_to_batch_idx_, state machine bug", caller, req_id));
  }
  return it->second;
}

void EventDrivenScheduleProcessor::HandlePdV2DecodeRestart(const std::shared_ptr<InferRequest>& req, size_t dp_idx) {
  const size_t schedule_state_row_index = LookupScheduleStateRowIndex(req->req_id, "HandlePdV2DecodeRestart");
  DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];

  // (a) Release the local KV blocks held by this Decode-side request and tell
  // workers to free their copy (recomputed_req_ids). The peer-written KV is
  // discarded entirely — we will re-fetch it from a peer Prefill after restart.
  if (!global_cache_put_tracker_ || !global_cache_put_tracker_->DeferDestructionIfNeeded(req->req_id, dp_idx)) {
    KLLM_LOG_SCHEDULER << "pd_v2 recompute restart: immediate release, req_id=" << req->req_id << ", dp_idx=" << dp_idx;
    dp_cache_managers_[dp_idx]->DestroyFinishedRequest(req->req_id);
  } else {
    KLLM_LOG_INFO << "pd_v2 recompute restart: deferred release (put pending), req_id=" << req->req_id
                  << ", dp_idx=" << dp_idx;
  }
  req->kv_cache_blocks.clear();
  req->swa_kv_cache_blocks.clear();
  req->swa_kv_cache_block_idx_offsets.clear();
  dp_state.schedule_ops_for_nodes.recomputed_req_ids.push_back(req->req_id);

  // pd_v2 Decode 抢占重启: 本地 KV 已释放, 先把该 req 从 in-flight 集合移除; 下面重新走
  // OnEventAddRequest → GlobalCacheQueryHook 准入时会重新计入 (insert 幂等), net 一致。
  if (schedule_hook_manager_) {
    schedule_hook_manager_->OnEvent(HookEvent(HookEventType::kRequestExited, req->req_id));
  }

  // (b) Reset scheduling / PD state to the pristine "pre-hook" state, but KEEP
  // output_tokens (already-generated tokens). OnEventAddRequest will run
  // ResetPrefillingTokens so prefilling_tokens_ = output_tokens (the
  // accumulated sequence) — the whole hook chain (GlobalCacheQueryHook +
  // PdV2DecodeHook) then operates on that accumulated sequence.
  req->ResetInflightTask();
  req->ResetPlanningTask();
  req->Restart();
  req->pd_v2.kv_from_remote = false;
  req->pd_v2.awaiting_prefill = false;
  req->pd_v2.pending_stop = false;
  req->infer_stage = InferStage::kContext;
  req->kv_cached_token_num = 0;
  req->fa_cached_token_num = 0;
  req->prefix_cache_len = 0;
  req->need_recreate_generator = true;
  req->pd_v2.restart_resubmit = true;
  {
    std::lock_guard<std::mutex> ol(req->output_mutex);
    req->draft_tokens.clear();
  }

  KLLM_LOG_SCHEDULER << "pd_v2 recompute restart: req_id=" << req->req_id << " dp_idx=" << dp_idx
                     << ", output_tokens=" << req->output_tokens.size() << ", re-injecting as AddRequest event";

  // (c) Re-execute from the very beginning of the schedule pipeline. We are
  // already on the EDS thread holding infer_request_mutex_, so we must NOT
  // call the public AddInferRequest here — it re-locks the same non-recursive
  // mutex and would deadlock. Instead re-register the global index directly
  // (already under the lock) and post an EventAddRequest; the loop's inline
  // drain (or the next iteration) runs OnEventAddRequest, which re-runs the
  // full hook chain (GlobalCacheQueryHook + PdV2DecodeHook) on the accumulated
  // sequence — exactly the AddInferRequest entry path the caller asked for.
  schedule_state_.req_id_to_req_ptr[req->req_id] = req;
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs.push_back(req);
  event_queue_.Put(SchedEvent(std::move(info)));
}

bool EventDrivenScheduleProcessor::ApplyBackendEventsToState(const std::vector<ScheduleBackendEvent>& backend_events) {
  if (backend_events.empty()) {
    return false;
  }
  bool has_resource_released = false;
  KLLM_LOG_SCHEDULER << "ApplyBackendEventsToState: " << backend_events.size() << " events";
  auto remove_from_state_and_batches = [this](size_t dp_idx, int64_t req_id) {
    const size_t schedule_state_row_index = LookupScheduleStateRowIndex(req_id, "remove_from_state_and_batches");
    DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];
    dp_state.preprocessing_reqs.erase(req_id);
    RemoveReqByIdFromQueue(dp_state.prefilling_reqs, req_id);
    RemoveReqByIdFromQueue(dp_state.decoding_reqs, req_id);

    // Remove from all planning batches.
    for (const auto& pb : planning_batches_) {
      if (pb == nullptr) {
        continue;
      }
      if (dp_idx < pb->dp_batches.size()) {
        pb->RemoveRunningReq(dp_idx, req_id);
      }
    }
    // NOTE: req_to_batch_idx_ is NOT cleared here. It is cleared by HandleStopRequest/HandleRecomputeRequest
    // after the delayed event is actually applied.
  };

  KLLM_LOG_DEBUG << "ApplyBackendEventsToState: " << backend_events.size() << " events";

  // 剔除与 recompute/stop 冲突的 kMoveToDecode 事件。
  // 同一请求在同一轮 Schedule 中可能同时产生 kMoveToDecode（prefill 完成）和
  // kRecomputeRequest（内存不足），若不剔除，recompute 放回 prefilling 后
  // kMoveToDecode 会将请求错误地移入 decoding，导致 cache manager 状态不一致。
  std::vector<ScheduleBackendEvent> filtered_events;
  {
    std::unordered_set<int64_t> invalidated_req_ids;
    for (const auto& ev : backend_events) {
      if ((ev.type == ScheduleBackendEventType::kRecomputeRequest ||
           ev.type == ScheduleBackendEventType::kStopRequest) &&
          ev.req_ptr) {
        invalidated_req_ids.insert(ev.req_ptr->req_id);
      }
    }
    for (const auto& ev : backend_events) {
      if (ev.type == ScheduleBackendEventType::kMoveToDecode && ev.req_ptr &&
          invalidated_req_ids.count(ev.req_ptr->req_id)) {
        KLLM_LOG_SCHEDULER << "Drop kMoveToDecode for req_id=" << ev.req_ptr->req_id
                           << " (conflicts with recompute/stop)";
        continue;
      }
      filtered_events.push_back(ev);
    }
  }

  for (const auto& ev : filtered_events) {
    const size_t dp_idx = ev.dp_idx;
    std::shared_ptr<InferRequest> req = ev.req_ptr;
    if (req == nullptr) {
      KLLM_LOG_ERROR << "Invalid backend event: null req_ptr, dp_idx=" << dp_idx;
      continue;
    }
    const int64_t req_id = req->req_id;

    if (ev.type == ScheduleBackendEventType::kMoveToDecode) {
      // Move request from prefilling queue to decoding queue in its assigned batch.
      const size_t schedule_state_row_index = LookupScheduleStateRowIndex(req_id, "kMoveToDecode");
      DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];
      RemoveReqByIdFromQueue(dp_state.prefilling_reqs, req_id);
      if (!HasReqInQueue(dp_state.decoding_reqs, req_id)) {
        dp_state.decoding_reqs.push_back(req);
      }
      continue;
    }

    // Stop/Recompute 的请求级操作
    // 立即从状态与 batch 中摘除，避免后续调度继续使用。
    KLLM_LOG_DEBUG << "ApplyBackendEvents: remove_from_state req_id=" << req_id
                   << " type=" << ScheduleBackendEventType2Str(ev.type) << " has_inflight=" << req->HasInflightTask()
                   << " dp_idx=" << dp_idx;
    remove_from_state_and_batches(dp_idx, req_id);

    // Stop/Recompute 的请求级操作延迟到无 in-flight task 时执行。
    if (req->HasInflightTask()) {
      KLLM_LOG_SCHEDULER << "Delaying " << (ev.type == ScheduleBackendEventType::kStopRequest ? "Stop" : "Recompute")
                         << " event for req_id=" << req_id << " dp_idx=" << dp_idx
                         << " (HasInflightTask=true, inflight_count=" << req->GetInflightCount() << ")";
      ScheduleBackendEvent delayed_ev;
      delayed_ev.type = ev.type;
      delayed_ev.dp_idx = dp_idx;
      delayed_ev.req_ptr = req;
      delayed_ev.status = ev.status;
      delayed_backend_events_.push_back(std::move(delayed_ev));
    } else if (ev.type == ScheduleBackendEventType::kStopRequest) {
      has_resource_released |= HandleStopRequest(req, ev.status, dp_idx);
    } else if (ev.type == ScheduleBackendEventType::kRecomputeRequest) {
      has_resource_released |= HandleRecomputeRequest(req, ev.status, dp_idx);
    }
  }
  if (has_resource_released && schedule_hook_manager_) {
    schedule_hook_manager_->OnEvent(HookEvent(HookEventType::kBlocksFreed));
  }
  return has_resource_released;
}

bool EventDrivenScheduleProcessor::ProcessDelayedBackendEvents() {
  if (delayed_backend_events_.empty()) {
    return false;
  }
  bool has_resource_released = false;
  KLLM_LOG_SCHEDULER << "ProcessDelayedBackendEvents: " << delayed_backend_events_.size() << " delayed events";
  for (size_t i = 0; i < delayed_backend_events_.size();) {
    ScheduleBackendEvent& ev = delayed_backend_events_[i];
    if (ev.req_ptr == nullptr) {
      KLLM_LOG_ERROR << "Invalid backend event: null req_ptr, dp_idx=" << ev.dp_idx;
      delayed_backend_events_.erase(delayed_backend_events_.begin() + static_cast<ptrdiff_t>(i));
      continue;
    }

    std::shared_ptr<InferRequest> req = ev.req_ptr;
    if (req->HasInflightTask()) {
      ++i;
      continue;
    }

    const size_t dp_idx = ev.dp_idx;
    if (ev.type == ScheduleBackendEventType::kStopRequest) {
      has_resource_released |= HandleStopRequest(req, ev.status, dp_idx);
    } else if (ev.type == ScheduleBackendEventType::kRecomputeRequest) {
      has_resource_released |= HandleRecomputeRequest(req, ev.status, dp_idx);
    }

    delayed_backend_events_.erase(delayed_backend_events_.begin() + static_cast<ptrdiff_t>(i));
  }
  if (has_resource_released && schedule_hook_manager_) {
    schedule_hook_manager_->OnEvent(HookEvent(HookEventType::kBlocksFreed));
  }
  return has_resource_released;
}

EventDrivenScheduleProcessor::EventDrivenScheduleProcessor(size_t dp_num, size_t pipeline_stage_count,
                                                           size_t max_pp_batch_num, bool enable_executor_build_ahead)
    : pipeline_stage_count_(pipeline_stage_count),
      max_pp_batch_num_(max_pp_batch_num),
      enable_executor_build_ahead_(enable_executor_build_ahead),
      dp_num_(dp_num) {
  KLLM_CHECK_WITH_INFO(pipeline_stage_count_ > 0, "pipeline_stage_count should be bigger than 0");
  KLLM_CHECK_WITH_INFO(max_pp_batch_num_ > 0, "max_pp_batch_num should be bigger than 0");
}

EventDrivenScheduleProcessor::~EventDrivenScheduleProcessor() { Stop(); }

void EventDrivenScheduleProcessor::Initialize(std::shared_ptr<BatchSchedulerInterface> batch_scheduler) {
  batch_scheduler_ = batch_scheduler;  // 满足基类 ScheduleProcessorInterface 的接口约定

  schedule_state_.schedule_states.clear();
  schedule_state_.schedule_states.resize(max_pp_batch_num_);
  for (size_t bid = 0; bid < max_pp_batch_num_; ++bid) {
    schedule_state_.schedule_states[bid].resize(dp_num_);
  }

  // Initialize reusable data structures once and reuse them afterwards.
  planning_batches_.assign(max_pp_batch_num_, nullptr);
  mock_request_owners_.resize(max_pp_batch_num_);
  mock_requests_.resize(max_pp_batch_num_);
  execution_slot_inflight_.assign(max_pp_batch_num_, false);
  slot_inflight_req_num_.assign(max_pp_batch_num_, 0);
  for (size_t batch_idx = 0; batch_idx < max_pp_batch_num_; ++batch_idx) {
    planning_batches_[batch_idx] = std::make_shared<PlanningBatch>();
    planning_batches_[batch_idx]->batch_idx = static_cast<int>(batch_idx);
    planning_batches_[batch_idx]->dp_batches.assign(dp_num_, DpBatch{});
  }
  schedule_context_.SetScheduleState(&schedule_state_);
  schedule_context_.SetDpCacheManagers(&dp_cache_managers_);

  schedule_hook_manager_->SetAsyncTaskFinishedCallback(
      [this](const EventAsyncTaskFinishedInfo& info) { EnqueueAsyncTaskFinished(info); });
  KLLM_LOG_INFO << "EventDrivenScheduleProcessor initialized, pipeline_stage_count=" << pipeline_stage_count_
                << ", max_pp_batch_num=" << max_pp_batch_num_;
}

Status EventDrivenScheduleProcessor::AddInferRequest(std::vector<std::shared_ptr<InferRequest>>& infer_request_group) {
  KLLM_CHECK(backend_ != nullptr);

  // Mirror BatchScheduler::AddInferRequest: the first request in the group
  // acts as the representative for length validation.
  std::shared_ptr<InferRequest>& infer_request = infer_request_group[0];

  Status finish_status = backend_->CheckRequestAdmission(infer_request);
  if (finish_status.OK()) {
    std::lock_guard<std::mutex> guard(infer_request_mutex_);
    if (cache_event_publisher_ && cache_event_publisher_->State() != CacheEventPublisher::Recovery::Serving) {
      finish_status = Status(RET_SERVICE_TERMINATED, "prefix cache is recovering");
    } else {
      for (const auto& req : infer_request_group) {
        if (req) schedule_state_.req_id_to_req_ptr[req->req_id] = req;
      }
    }
  }
  if (!finish_status.OK()) {
    KLLM_LOG_ERROR << "req_id: " << infer_request->req_id
                   << " request admission failed: " << finish_status.GetMessage();

    // Mark every member finished before any notification so that
    // beam-group Notify() observes a consistent finished state.
    std::unordered_set<const std::shared_ptr<Waiter>*> notified_request_keys;
    std::vector<std::shared_ptr<InferRequest>> notify_reqs;

    for (auto& req : infer_request_group) {
      req->finish_status = finish_status;
      StampOnce(req->finish_time_us);
      req->finished = true;

      // InferRequest::waiter is a reference to Request::waiter.
      // Its storage address identifies the underlying logical Request:
      // - beam members share one Request::waiter slot;
      // - ModelPerf requests have distinct slots, even though they point
      //   to the same batch_waiter.
      const auto* request_key = std::addressof(req->waiter);
      if (notified_request_keys.insert(request_key).second) {
        notify_reqs.push_back(req);
      }
    }

    // Notify only after all request state and notification targets are prepared.
    // Notify() may clear req_group and wake the owner of the Request. Calling
    // only group[0]->Notify() would leave a ModelPerf batch_waiter blocked forever.
    for (auto& req : notify_reqs) {
      req->Notify();
    }

    return finish_status;
  }

  KLLM_LOG_SCHEDULER << infer_request_group.size() << " requests, req_ids=" << RequestVector2Str(infer_request_group);

  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = infer_request_group;
  SchedEvent ev(std::move(info));
  event_queue_.Put(std::move(ev));
  return Status();
}

std::shared_ptr<ScheduleResult> EventDrivenScheduleProcessor::GetNextScheduleResult() {
  SchedEvent ev(std::make_shared<EventGetScheduleResultInfo>());
  event_queue_.Put(std::move(ev));
  auto ret = result_queue_.Get();
  return ret;
}

void EventDrivenScheduleProcessor::UpdateWithGenerationResult(const GenerationOutputGroup& generation_output) {
  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results = generation_output;
  // ModelDriver freezes the encoded payload while holding Lock(). Direct
  // processor callers (tests and simulators) still provide live request
  // fields, so capture only missing entries here.
  for (const auto& dp_reqs : info->gen_results.reqs) {
    for (const auto& req : dp_reqs) {
      if (req == nullptr || info->gen_results.serialized_results.count(req->req_id) != 0) {
        continue;
      }
      GenerationResult result;
      result.generated_tokens = req->generated_tokens;
      result.accepted_tokens = req->accepted_tokens;
      result.draft_tokens = req->draft_tokens;
      result.SerializeToVector(info->gen_results.serialized_results[req->req_id]);
    }
  }
  SchedEvent ev(std::move(info));
  event_queue_.Put(std::move(ev));
}

void EventDrivenScheduleProcessor::NotifyNextPPMultiBatch(size_t,
                                                          const std::shared_ptr<ScheduleOutput>& schedule_output) {
  if (schedule_output->enable_profile_metrics) {
    return;
  }
  // Align Batch ScheduleProcessor: M<=1 has no neighbor slot to wake.
  // Continuation at M=1 is admitted by not skipping HasInflightTask, not by Retire.
  if (max_pp_batch_num_ <= 1) {
    return;
  }
  std::lock_guard<std::mutex> guard(infer_request_mutex_);
  for (const auto& req : schedule_output->running_reqs) {
    if (req->HasInflightTask() && req->IsSplitPrefillStep()) {
      req->RetireChunkedReqs();
    }
  }
}

void EventDrivenScheduleProcessor::Lock() { infer_request_mutex_.lock(); }

void EventDrivenScheduleProcessor::Unlock() { infer_request_mutex_.unlock(); }

void EventDrivenScheduleProcessor::EnqueueAsyncTaskFinished(const EventAsyncTaskFinishedInfo& event_info) {
  if (event_info.task_results.empty()) {
    return;
  }
  auto info = std::make_shared<EventAsyncTaskFinishedInfo>();
  info->task_results = event_info.task_results;
  SchedEvent ev(std::move(info));
  event_queue_.Put(std::move(ev));
}

void EventDrivenScheduleProcessor::UpdateAfterAsyncTaskFinished(const EventAsyncTaskFinishedInfo& event_info) {
  if (event_info.task_results.empty()) {
    return;
  }
  KLLM_LOG_DEBUG << "UpdateAfterAsyncTaskFinished: task_results.size=" << event_info.task_results.size();
  ReqIdToNextStep next_steps = schedule_hook_manager_->UpdateAsyncResult(event_info.task_results, schedule_context_);
  KLLM_LOG_DEBUG << "UpdateAfterAsyncTaskFinished: next_steps.size=" << next_steps.size();

  // next_steps only provides req_id -> NextStep. We must locate req_ptr first, then route by attn_dp_group_id.
  for (const auto& ns_kv : next_steps) {
    const int64_t req_id = ns_kv.first;
    const NextStep& step = ns_kv.second;
    auto req_it = schedule_state_.req_id_to_req_ptr.find(req_id);
    if (req_it == schedule_state_.req_id_to_req_ptr.end() || req_it->second == nullptr) {
      KLLM_LOG_FATAL << "Async next_steps contains unknown req_id=" << req_id;
      continue;
    }
    const std::shared_ptr<InferRequest>& req_ptr = req_it->second;

    const size_t dp_idx = static_cast<size_t>(req_ptr->attn_dp_group_id);

    // Locate the whole schedule-state row containing this request's queues.
    const size_t schedule_state_row_index = LookupScheduleStateRowIndex(req_id, "UpdateAfterAsyncTaskFinished");
    DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];

    KLLM_LOG_DEBUG << "UpdateAfterAsyncTaskFinished: req_id=" << req_id << " action=" << static_cast<int>(step.action)
                   << " infer_stage=" << static_cast<int>(req_ptr->infer_stage) << " dp_idx=" << dp_idx
                   << " preprocessing=" << dp_state.preprocessing_reqs.size()
                   << " prefilling=" << dp_state.prefilling_reqs.size()
                   << " decoding=" << dp_state.decoding_reqs.size();
    switch (step.action) {
      case NextStepAction::kContinue: {
        // Move from preprocessing -> prefilling (or decoding for pd_v2).
        auto pre_it = dp_state.preprocessing_reqs.find(req_id);
        if (pre_it != dp_state.preprocessing_reqs.end()) {
          // Step-token backpressure is enforced at batch-formation time by the
          // backend's WorkloadBalancer (IsRequestAcceptable), so no admission
          // gate is needed here — route straight into the active queues.
          if (req_ptr->infer_stage == InferStage::kDecode) {
            dp_state.decoding_reqs.push_back(pre_it->second);
            dp_state.preprocessing_reqs.erase(pre_it);
            KLLM_LOG_DEBUG << "UpdateAfterAsyncTaskFinished: req_id=" << req_id << " moved preprocessing -> decoding";
          } else {
            dp_state.prefilling_reqs.push_back(pre_it->second);
            dp_state.preprocessing_reqs.erase(pre_it);
            KLLM_LOG_DEBUG << "UpdateAfterAsyncTaskFinished: req_id=" << req_id
                           << " moved preprocessing -> prefilling (infer_stage="
                           << static_cast<int>(req_ptr->infer_stage) << ")";
          }
        } else {
          KLLM_LOG_ERROR << "UpdateAfterAsyncTaskFinished: req_id=" << req_id
                         << " kContinue but NOT in preprocessing_reqs! ORPHANED."
                         << " dp_idx=" << dp_idx << " preprocessing=" << dp_state.preprocessing_reqs.size()
                         << " prefilling=" << dp_state.prefilling_reqs.size()
                         << " decoding=" << dp_state.decoding_reqs.size()
                         << " req_id_to_req_ptr=" << schedule_state_.req_id_to_req_ptr.size();
        }
        break;
      }
      case NextStepAction::kFailAndEnd: {
        KLLM_LOG_INFO << "UpdateAfterAsyncTaskFinished: req_id=" << req_id << " kFailAndEnd";
        HandleHookFailAndEnd(req_ptr, dp_idx, "hook async processing failed");
        break;
      }
      case NextStepAction::kWaitAsyncResult:
      default: {
        KLLM_LOG_DEBUG << "UpdateAfterAsyncTaskFinished: req_id=" << req_id << " kWaitAsyncResult, still waiting";
        break;
      }
    }
  }
}

void EventDrivenScheduleProcessor::Start() {
  KLLM_CHECK_WITH_INFO(backend_ != nullptr, "backend_ must be set before Start()");
  KLLM_CHECK_WITH_INFO(schedule_hook_manager_ != nullptr, "schedule_hook_manager_ must be set before Start()");
  KLLM_CHECK_WITH_INFO(!dp_cache_managers_.empty(), "cache managers must be set before Start()");

  terminated_ = false;
  sched_thread_ = std::thread(&EventDrivenScheduleProcessor::AsyncSchedulerLoop, this);
  KLLM_LOG_INFO << "EventDrivenScheduleProcessor started, dp_num=" << dp_num_
                << ", max_pp_batch_num=" << max_pp_batch_num_;
}

void EventDrivenScheduleProcessor::Stop() {
  terminated_ = true;
  if (backend_) {
    backend_->Stop();
  }
  event_queue_.Put(SchedEvent{});  // 唤醒可能阻塞的 Get
  if (sched_thread_.joinable()) {
    sched_thread_.join();
  }
  result_queue_.Put(nullptr);
  KLLM_LOG_INFO << "EventDrivenScheduleProcessor stopped";
}

void EventDrivenScheduleProcessor::AsyncSchedulerLoop() {
  KLLM_LOG_SCHEDULER << "started";
  // Publish this thread's id so GetLocalLoad() can detect re-entry from the
  // scheduler thread (which holds infer_request_mutex_ during DispatchEvent)
  // and avoid self-deadlocking on the non-recursive mutex.
  async_loop_tid_.store(std::this_thread::get_id(), std::memory_order_relaxed);
  // When a consumer (ModelDriver) is parked on result_queue_.Get() but the last
  // TryBuildAndLaunchScheduleResult could not launch (IsLaunchable()==false), the
  // launch is only re-attempted on the next incoming event (see the pending-retry
  // block below). If the gating condition clears WITHOUT enqueuing an event, the
  // loop would block on event_queue_.Get() forever while decoding_reqs stays
  // non-empty -> GPU idles, clients hang. Poll while a pull is pending so the
  // scheduler always makes forward progress.
  constexpr size_t kPendingSchedulePollMs = 50;
  while (!terminated_) {
    SchedEvent event;
    const bool put_has_pending_completions =
        global_cache_put_tracker_ != nullptr && global_cache_put_tracker_->HasPendingCompletions();
    {
      PROFILE_EVENT_SCOPE(sched_loop_wait, "Engine.AsyncSchedulerLoop.Wait");
      event = (pending_get_schedule_result_ || put_has_pending_completions) ? event_queue_.Get(kPendingSchedulePollMs)
                                                                            : event_queue_.Get();
    }
    if (terminated_) {
      break;
    }
    if (event.IsEmpty()) {
      // Empty event: Stop() wakeup、put-done 唤醒、或 poll timeout。
      // put 完成项必须在 scheduler 线程 Drain，避免与 UpdateRequestTokens 并发改 SWA LFU。
      if (!terminated_ && global_cache_put_tracker_ != nullptr) {
        std::lock_guard<std::mutex> guard(infer_request_mutex_);
        global_cache_put_tracker_->DrainPutCompletions();
      }
      // On timeout, re-run scheduling and re-attempt the gated launch so the
      // engine recovers as soon as IsLaunchable() turns true.
      if (!terminated_ && pending_get_schedule_result_) {
        std::lock_guard<std::mutex> guard(infer_request_mutex_);
        RunScheduleForBatches();
        if (IsBucketedSchedulingEnabled() && TryBuildAndLaunchScheduleResult(schedule_context_)) {
          RunScheduleForBatches();
        }
      }
      if (cache_event_publisher_) {
        std::lock_guard<std::mutex> guard(infer_request_mutex_);
        ProcessCacheEvents();
      }
      continue;
    }
    PROFILE_EVENT_SCOPE(sched_loop_iter, "Engine.AsyncSchedulerLoop.iter");
    {
      std::lock_guard<std::mutex> guard(infer_request_mutex_);
      if (global_cache_put_tracker_ != nullptr) {
        global_cache_put_tracker_->DrainPutCompletions();
      }
      DispatchEvent(event);

      while (true) {
        SchedEvent next = event_queue_.NonBlockingGet();
        if (next.IsEmpty()) {
          break;
        }
        DispatchEvent(next);
      }
      if (terminated_) {
        break;
      }

      RunScheduleForBatches();
      ProcessCacheEvents();
    }
    if (pending_get_schedule_result_) {
      PROFILE_EVENT_SCOPE(sched_pending_retry, "Engine.AsyncSchedulerLoop.PendingRetry");
      std::lock_guard<std::mutex> guard(infer_request_mutex_);
      if (IsBucketedSchedulingEnabled() && TryBuildAndLaunchScheduleResult(schedule_context_)) {
        // Prepare next schedule result in advance after current schedule result is launched
        RunScheduleForBatches();
      }
    }
  }
  KLLM_LOG_SCHEDULER << "thread terminated";
}

void EventDrivenScheduleProcessor::DispatchEvent(SchedEvent& event) {
  PROFILE_EVENT_SCOPE(dispatch_event, "Engine.DispatchEvent");
  KLLM_LOG_SCHEDULER << "EventType: " << SchedEventType2Str(event.GetType());
  switch (event.GetType()) {
    case SchedEventType::EventAddRequest: {
      auto info = std::dynamic_pointer_cast<EventAddRequestInfo>(event.event_info);
      if (info == nullptr) {
        KLLM_LOG_FATAL << "Event type/payload mismatch for EventAddRequest";
        return;
      }
      OnEventAddRequest(info);
      break;
    }
    case SchedEventType::EventUpdateAfterGeneration: {
      auto info = std::dynamic_pointer_cast<EventUpdateAfterGenerationInfo>(event.event_info);
      if (info == nullptr) {
        KLLM_LOG_FATAL << "Event type/payload mismatch for EventUpdateAfterGeneration";
        return;
      }
      OnEventUpdateAfterGeneration(info);
      break;
    }
    case SchedEventType::EventAsyncTaskFinished: {
      auto info = std::dynamic_pointer_cast<EventAsyncTaskFinishedInfo>(event.event_info);
      if (info == nullptr) {
        KLLM_LOG_FATAL << "Event type/payload mismatch for EventAsyncTaskFinished";
        return;
      }
      OnEventAsyncTaskFinished(info);
      break;
    }
    case SchedEventType::EventGetScheduleResult: {
      OnEventGetScheduleResult();
      break;
    }
    case SchedEventType::EventReleaseHoldCleared: {
      auto info = std::dynamic_pointer_cast<EventReleaseHoldClearedInfo>(event.event_info);
      if (info == nullptr) {
        KLLM_LOG_FATAL << "Event type/payload mismatch for EventReleaseHoldCleared";
        return;
      }
      OnEventReleaseHoldCleared(info);
      break;
    }
  }
}

void EventDrivenScheduleProcessor::OnEventGetScheduleResult() {
  PROFILE_EVENT_SCOPE(on_get_schedule_result, "Engine.OnEventGetScheduleResult");
  if (!IsBucketedSchedulingEnabled()) {
    pending_get_schedule_result_ = true;
  } else if (TryBuildAndLaunchScheduleResult(schedule_context_)) {
    pending_get_schedule_result_ = false;
  } else {
    pending_get_schedule_result_ = true;
  }
}

void EventDrivenScheduleProcessor::OnEventAddRequest(const std::shared_ptr<EventAddRequestInfo>& info) {
  if (!info || info->reqs.empty()) {
    return;
  }
  KLLM_LOG_SCHEDULER << " req num:" << info->reqs.size();

  for (auto& req : info->reqs) {
    // pd_v2 recompute restart re-injects an in-flight req to re-fetch KV from a
    // peer Prefill. We must keep its accumulated output_tokens so the restart
    // re-prefills [prompt + already-generated] and no progress is lost; only
    // fresh requests reset output_tokens back to the prompt.
    if (!req->pd_v2.restart_resubmit) {
      req->output_tokens = req->input_tokens;
    }
    req->ResetPrefillingTokens();
    req->pd_v2.restart_resubmit = false;
  }

  std::vector<std::shared_ptr<InferRequest>> requests = info->reqs;
  if (workload_balancer_ != nullptr) {
    workload_balancer_->AddInferRequests(requests, schedule_context_);
  }

  // The legacy distributor partitions requests by PP batch and stores each one
  // in schedule_states[assigned_pp_batch][dp_idx]. Without that strategy, all
  // requests share schedule_states[0][dp_idx]. In either case,
  // current_multi_batch_id selects a physical planning/execution slot and is a
  // separate index in the default EDS path.
  if (pp_batch_distributor_ != nullptr) {
    pp_batch_distributor_->DistributeRequests(requests, max_pp_batch_num_, dp_num_, schedule_state_.schedule_states,
                                              schedule_state_.req_to_batch_idx);
  } else {
    // Without distributor, all requests stay in the global queue at row 0.
    // Populate req_to_batch_idx so event handlers (kMoveToDecode, remove_from_state_and_batches, etc.)
    // can rely on it unconditionally.
    for (const auto& req : requests) {
      if (req != nullptr) {
        schedule_state_.req_to_batch_idx[req->req_id] = 0;
      }
    }
  }

  ReqIdToNextStep next_steps = schedule_hook_manager_->Process(requests, schedule_context_);
  for (auto& req : info->reqs) {
    const size_t dp_idx = static_cast<size_t>(req->attn_dp_group_id);
    // Select the row containing this request's preprocessing, prefill, or
    // decode queue. The default path recorded row 0 above; the legacy
    // distributor recorded the request's assigned PP-batch index.
    size_t schedule_state_row_index = 0;
    auto schedule_state_row_it = schedule_state_.req_to_batch_idx.find(req->req_id);
    if (schedule_state_row_it != schedule_state_.req_to_batch_idx.end()) {
      schedule_state_row_index = schedule_state_row_it->second;
    }
    DpScheduleState& dp_state = schedule_state_.schedule_states[schedule_state_row_index][dp_idx];
    auto ns = next_steps.find(req->req_id);
    // pd_v2: KV already staged from peer Prefill and hook set infer_stage =
    // kDecode. EDS skips prefill and routes straight to decoding_reqs.
    const bool pd_v2_skip_prefill = req->infer_stage == InferStage::kDecode &&
                                    (ns == next_steps.end() || ns->second.action == NextStepAction::kContinue);
    if (pd_v2_skip_prefill) {
      // pd_v2 decode-only: KV already staged from peer Prefill, so this req
      // skips prefill and routes straight into decoding_reqs.
      KLLM_LOG_SCHEDULER << "req_id: " << req->req_id
                         << " pd_v2 infer_stage=kDecode, routed straight to decoding_reqs. dp_idx=" << dp_idx;
      dp_state.decoding_reqs.push_back(req);
      continue;
    }
    if (ns == next_steps.end()) {
      KLLM_LOG_WARNING << "req_id: " << req->req_id << " has no next_step, default continue";
      // Request was already placed in prefilling_reqs by distributor.
      // If no distributor, manually add to prefilling.
      if (pp_batch_distributor_ == nullptr) {
        dp_state.prefilling_reqs.push_back(req);
      }
      continue;
    }
    if (ns->second.action == NextStepAction::kContinue) {
      KLLM_LOG_SCHEDULER << "req_id: " << req->req_id << " continue, added to prefilling_reqs. dp_idx=" << dp_idx
                         << ", " << req->ScheduleStateToStr()
                         << ", stop_tokens=" << Vector2Str(req->sampling_config.stop_token_ids);
      // If distributor already placed it, nothing to do. Otherwise add manually.
      if (pp_batch_distributor_ == nullptr) {
        dp_state.prefilling_reqs.push_back(req);
      }
    } else if (ns->second.action == NextStepAction::kWaitAsyncResult) {
      // Req parks in preprocessing_reqs until its async hook task completes,
      // then transitions to prefilling/decoding via UpdateAfterAsyncTaskFinished.
      KLLM_LOG_SCHEDULER << "req_id: " << req->req_id << " wait async result, moved to preprocessing_reqs";
      // If distributor placed request in prefilling, move it to preprocessing.
      if (pp_batch_distributor_ != nullptr) {
        RemoveReqByIdFromQueue(dp_state.prefilling_reqs, req->req_id);
      }
      dp_state.preprocessing_reqs[req->req_id] = req;
    } else if (ns->second.action == NextStepAction::kFailAndEnd) {
      // If distributor placed request in prefilling, HandleHookFailAndEnd will clean it up.
      HandleHookFailAndEnd(req, dp_idx, "hook processing failed on add request");
    }
  }
}

void EventDrivenScheduleProcessor::OnEventUpdateAfterGeneration(
    const std::shared_ptr<EventUpdateAfterGenerationInfo>& info) {
  PROFILE_EVENT_SCOPE(on_update_after_generation, "Engine.OnEventUpdateAfterGeneration");
  // In the default global-queue path multi_batch_id is the completed physical
  // execution slot; the legacy bucketed path also uses it as its request-bucket index.
  const size_t completed_multi_batch_id = info->gen_results.multi_batch_id;
  KLLM_CHECK(completed_multi_batch_id < max_pp_batch_num_);
  slot_inflight_req_num_[completed_multi_batch_id] = 0;
  if (!IsBucketedSchedulingEnabled()) {
    execution_slot_inflight_[completed_multi_batch_id] = false;
    if (execution_slot_inflight_[next_execution_slot_id_]) {
      next_execution_slot_id_ = completed_multi_batch_id;
    }
  }
  if (!IsBucketedSchedulingEnabled() && !IsBuildAheadEnabled()) {
    // Without build-ahead, do not speculate across the pipeline-stage dependency gap.
    // The returned generation result proves those logical steps elapsed.
    for (const auto& dp_reqs : info->gen_results.reqs) {
      for (const auto& req : dp_reqs) {
        if (req != nullptr) {
          schedule_step_ = std::max(schedule_step_, req->GetNextEligibleScheduleStep());
        }
      }
    }
  }
  for (const auto& dp_reqs : info->gen_results.reqs) {
    for (const auto& req : dp_reqs) {
      if (req == nullptr) {
        continue;
      }
      const auto result_it = info->gen_results.serialized_results.find(req->req_id);
      if (result_it == info->gen_results.serialized_results.end()) {
        req->generated_tokens.clear();
        req->accepted_tokens.clear();
        req->draft_tokens.clear();
        continue;
      }
      GenerationResult result;
      result.DeserializeFromVector(result_it->second);
      req->generated_tokens = std::move(result.generated_tokens);
      req->accepted_tokens = std::move(result.accepted_tokens);
      req->draft_tokens = std::move(result.draft_tokens);
    }
  }
  std::vector<ScheduleBackendEvent> backend_events;
  backend_->UpdateWithGenerationResult(completed_multi_batch_id, info->gen_results, schedule_context_, backend_events);

  ApplyBackendEventsToState(backend_events);

  // Some delayed events can be processed after inflight tasks are finished.
  ProcessDelayedBackendEvents();

  // Release one pipeline slot when a generation result comes back.
  if (pipeline_depth_ > 0) {
    --pipeline_depth_;
  }
  // Fold this step's wall time + token count into the per-step EWMA.
  RecordStepLatency();
}

void EventDrivenScheduleProcessor::OnEventAsyncTaskFinished(const std::shared_ptr<EventAsyncTaskFinishedInfo>& info) {
  if (!info || info->task_results.empty()) {
    return;
  }
  UpdateAfterAsyncTaskFinished(*info);
}

void EventDrivenScheduleProcessor::ProcessCacheEvents() {
  if (!cache_event_publisher_) return;

  auto& ring = cache_event_publisher_->Ring();
  for (size_t rank = 0; rank < dp_cache_managers_.size(); ++rank) {
    size_t running = 0;
    size_t waiting = 0;
    for (const auto& batch : schedule_state_.schedule_states) {
      const auto& state = batch[rank];
      running += state.decoding_reqs.size();
      waiting += state.preprocessing_reqs.size() + state.prefilling_reqs.size();
    }
    const auto& cache = dp_cache_managers_[rank];
    const size_t usable = cache->GetUsableBlockNumber();
    ring.SetLoad(rank, {usable + cache->GetUsedBlockNumber(), usable, running, waiting});
  }

  // The table includes admitted requests that have yet to be queued, as well
  // as stopped requests whose async tasks still hold cache blocks.
  if (cache_event_publisher_->State() != CacheEventPublisher::Recovery::Drain ||
      !schedule_state_.req_id_to_req_ptr.empty())
    return;

  bool empty = true;
  for (size_t rank = 0; rank < dp_cache_managers_.size(); ++rank) {
    if (!dp_cache_managers_[rank]->ClearCacheForEventRecovery()) {
      KLLM_LOG_ERROR << "Cache event recovery did not clear all blocks on rank " << rank;
      empty = false;
    }
  }
  cache_event_publisher_->FinishClear(empty);
}

void EventDrivenScheduleProcessor::ReportEventDrivenState() const {
  // Align with BatchScheduler::ReportTotalState for ops (scale-out) monitoring:
  // same 10s IntervalLogger + INFO one-liner field names. This mapping is
  // transitional; later replace with event-driven-native counters (e.g. closer
  // to GetLocalLoad, or decoding excluding reqs already in planning).
  //
  // Current field mapping (not fully disjoint vs batch scheduler):
  //   running_req_num  = launched requests whose generation result has not returned (same as BatchScheduler)
  //   decoding_req_num = DpScheduleState::decoding_reqs (all decode-stage reqs)
  //   waiting_req_num  = preprocessing_reqs + prefilling_reqs
  //   transfer_req_num = 0 (no transfer queue in event-driven)
  // Note: a req stays in decoding_reqs after AddRunningReq, so running and
  // decoding can overlap; do not sum them as unique request count.
  constexpr size_t kReportIntervalMs = 10000;
  static IntervalLogger interval_logger(kReportIntervalMs);
  if (!interval_logger.ShouldLog()) {
    return;
  }

  size_t total_waiting_reqs = 0;
  size_t total_decoding_reqs = 0;
  size_t total_inflight_reqs = 0;

  for (size_t multi_batch_id = 0; multi_batch_id < max_pp_batch_num_; ++multi_batch_id) {
    total_inflight_reqs += slot_inflight_req_num_[multi_batch_id];
    for (size_t dp_idx = 0; dp_idx < dp_num_; ++dp_idx) {
      const DpScheduleState& dp_state = schedule_state_.schedule_states[multi_batch_id][dp_idx];
      total_waiting_reqs += dp_state.preprocessing_reqs.size() + dp_state.prefilling_reqs.size();
      total_decoding_reqs += dp_state.decoding_reqs.size();
    }
  }

  size_t total_used_blocks_num = 0;
  size_t total_free_blocks_num = 0;
  for (const auto& cache_manager : dp_cache_managers_) {
    total_used_blocks_num += cache_manager->GetUsedBlockNumber();
    total_free_blocks_num += cache_manager->GetUsableBlockNumber();
  }

  const size_t total_block_num = total_used_blocks_num + total_free_blocks_num;
  const size_t block_utils = total_block_num == 0 ? 0 : total_used_blocks_num * 100 / total_block_num;
  KLLM_LOG_INFO << "running_req_num=" << total_inflight_reqs << ", decoding_req_num=" << total_decoding_reqs
                << ", waiting_req_num=" << total_waiting_reqs << ", transfer_req_num=0"
                << ", free_block_num=" << total_free_blocks_num << ", block_utils=" << block_utils << "% ("
                << total_used_blocks_num << "/" << total_block_num << ")";
}

void EventDrivenScheduleProcessor::RunBucketedSchedule() {
  bool has_resource_released = false;
  do {
    has_resource_released = false;
    const int64_t schedule_start_time_in_ms = ProfileTimer::GetCurrentTimeInMs();
    schedule_context_.SetScheduleStartTimeInMs(schedule_start_time_in_ms);

    // PreSchedule timeout/abort scan runs once, covering ALL batches.
    // Done outside the per-batch loop to avoid N×N redundant scans.
    std::vector<ScheduleBackendEvent> pre_schedule_events;
    {
      PROFILE_EVENT_SCOPE(pre_schedule, "Engine.RunScheduleForBatches.PreSchedule");
      backend_->PreSchedule(schedule_context_, planning_batches_, pre_schedule_events);
    }
    has_resource_released |= ApplyBackendEventsToState(pre_schedule_events);

    // Schedule each PP batch independently.
    for (size_t multi_batch_id = 0; multi_batch_id < max_pp_batch_num_; ++multi_batch_id) {
      schedule_context_.SetCurrentMultiBatchId(multi_batch_id);
      schedule_context_.SetScheduleStateRowIndex(multi_batch_id);

      std::vector<ScheduleBackendEvent> backend_events;
      {
        PROFILE_EVENT_SCOPE(schedule_backend, "Engine.RunScheduleForBatches.Schedule");
        backend_->Schedule(schedule_context_, planning_batches_, backend_events);
      }

      has_resource_released |= ApplyBackendEventsToState(backend_events);
    }
  } while (has_resource_released);
  // master 侧 ReportEventDrivenState 已覆盖原 ReportTotalState 的运维监控字段。
  ReportEventDrivenState();
}

bool EventDrivenScheduleProcessor::InjectMockRequest(size_t execution_slot) {
  if (mock_input_length_ == 0 || !pending_get_schedule_result_ || pipeline_depth_ >= max_pp_batch_num_ || terminated_ ||
      planning_batches_.at(execution_slot)->GetRunningReqNum() != 0) {
    return false;
  }
  auto& req = mock_requests_.at(execution_slot);
  if (req && schedule_state_.req_id_to_req_ptr.count(req->req_id) != 0) {
    return false;  // Already queued or in flight; never reuse a live request.
  }
  if (!req) {
    auto input = std::make_shared<KsanaPythonInput>();
    input->input_tokens.resize(mock_input_length_);
    for (size_t i = 0; i < mock_input_length_; ++i) {
      input->input_tokens[i] = static_cast<int>((i + 1) % 100);
    }
    input->sampling_config.max_new_tokens = 1;
    input->sampling_config.ignore_eos = true;
    auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
    auto& owner = mock_request_owners_.at(execution_slot);
    owner = std::make_shared<Request>(input, req_ctx);
    owner->waiter = std::make_shared<Waiter>(1);
    req = std::make_shared<InferRequest>(owner, 0);
    // Request itself borrows refit-embedding and request-target fields from input.
    req->AddOnDestroy([owner, input]() {});
    req->is_mock_req = true;
    req->block_token_num = mock_block_token_num_;
  }
  req->Restart();
  req->finished = false;
  req->aborted = false;
  req->finish_status = Status();
  req->timestamp_in_us = ProfileTimer::GetCurrentTimeInUs();
  req->ResetInflightTask();
  req->ResetPlanningTask();
  req->output_tokens = req->input_tokens;
  req->generated_tokens.clear();
  req->accepted_tokens.clear();
  req->draft_tokens.clear();
  req->forwarding_tokens.clear();
  req->kv_cache_blocks.clear();
  req->computed_token_num = 0;
  req->ResetPrefillingTokens();
  req->attn_dp_group_id = 0;
  schedule_state_.req_id_to_req_ptr[req->req_id] = req;
  const size_t row = schedule_context_.GetScheduleStateRowIndex();
  schedule_state_.req_to_batch_idx[req->req_id] = row;
  schedule_state_.schedule_states[row][0].prefilling_reqs.push_back(req);
  KLLM_LOG_DEBUG << "EP MockRequest queued: req_id=" << req->req_id << ", slot=" << execution_slot;
  return true;
}

void EventDrivenScheduleProcessor::RunScheduleForBatches() {
  PROFILE_EVENT_SCOPE(run_schedule_for_batches, "Engine.RunScheduleForBatches");
  if (IsBucketedSchedulingEnabled()) {
    RunBucketedSchedule();
    return;
  }
  // Grouping into a cell whose slot is still in flight is only safe at M=1,
  // where next_execution_slot_id_ cannot move. With more slots, a peer's
  // generation result steals the cursor (see OnEventUpdateAfterGeneration) and
  // the plan stays parked while its requests already hold a planning task, so
  // they can no longer join the slot that launches next.
  if (pipeline_depth_ >= max_pp_batch_num_ && max_pp_batch_num_ > 1) {
    return;
  }
  // pipeline_depth_ caps launched SOs, not CPU grouping. At M=1 the only slot
  // stays in flight while we Schedule() into the cell it Reset on launch;
  // FindAvailableExecutionSlot would throw there.
  if (pipeline_depth_ < max_pp_batch_num_ && execution_slot_inflight_[next_execution_slot_id_]) {
    next_execution_slot_id_ = FindAvailableExecutionSlot(next_execution_slot_id_);
  }

  schedule_context_.SetScheduleStartTimeInMs(ProfileTimer::GetCurrentTimeInMs());
  std::vector<ScheduleBackendEvent> pre_schedule_events;
  {
    PROFILE_EVENT_SCOPE(pre_schedule, "Engine.RunScheduleForBatches.PreSchedule");
    backend_->PreSchedule(schedule_context_, planning_batches_, pre_schedule_events);
  }
  ApplyBackendEventsToState(pre_schedule_events);
  ProcessDelayedBackendEvents();

  // Pass 0 satisfies the pending pull. Pass 1 fills the cell Reset by the launch
  // without launching again (pending is cleared after launch); at M=1 that cell
  // belongs to the in-flight slot, which is why depth alone no longer gates it.
  // Always Schedule() an existing unlaunched plan first, so newly eligible
  // requests can join it before the plan is frozen.
  for (size_t pass = 0; pass < 2 && (pipeline_depth_ < max_pp_batch_num_ || max_pp_batch_num_ == 1); ++pass) {
    PlanningBatch* planning_batch = planning_batches_[next_execution_slot_id_].get();

    bool batch_launched = false;
    const size_t max_steps_to_evaluate = IsBuildAheadEnabled() ? pipeline_stage_count_ : 1;
    for (size_t offset = 0; offset < max_steps_to_evaluate; ++offset) {
      const size_t candidate_schedule_step = schedule_step_ + offset;
      schedule_context_.SetCurrentMultiBatchId(next_execution_slot_id_);
      schedule_context_.SetScheduleStateRowIndex(0);
      schedule_context_.SetScheduleStep(candidate_schedule_step);

      bool has_resource_released = false;
      do {
        std::vector<ScheduleBackendEvent> backend_events;
        {
          PROFILE_EVENT_SCOPE(schedule_backend, "Engine.RunScheduleForBatches.Schedule");
          backend_->Schedule(schedule_context_, planning_batches_, backend_events);
        }
        has_resource_released = ApplyBackendEventsToState(backend_events);
        has_resource_released |= ProcessDelayedBackendEvents();
      } while (has_resource_released);

      if (planning_batch->GetRunningReqNum() == 0 && InjectMockRequest(next_execution_slot_id_)) {
        // The mock bypasses external request hooks but uses the same backend
        // planning/KV allocation path as an ordinary prefill.
        std::vector<ScheduleBackendEvent> backend_events;
        backend_->Schedule(schedule_context_, planning_batches_, backend_events);
        ApplyBackendEventsToState(backend_events);
      }
      if (planning_batch->GetRunningReqNum() == 0) {
        continue;
      }
      if (pending_get_schedule_result_ && TryBuildAndLaunchScheduleResult(schedule_context_)) {
        batch_launched = true;
        schedule_step_ = candidate_schedule_step + 1;
        if (pipeline_depth_ < max_pp_batch_num_) {
          next_execution_slot_id_ = FindAvailableExecutionSlot((next_execution_slot_id_ + 1) % max_pp_batch_num_);
        }
      }
      break;
    }

    if (!batch_launched) {
      break;
    }
  }

  if (planning_batches_[next_execution_slot_id_]->GetRunningReqNum() == 0) {
    schedule_context_.SetCurrentMultiBatchId(next_execution_slot_id_);
    schedule_context_.SetScheduleStateRowIndex(0);
    schedule_context_.SetScheduleStep(schedule_step_);
  }
  ReportEventDrivenState();
}

bool EventDrivenScheduleProcessor::TryBuildAndLaunchBucketedScheduleResult(ScheduleContext& ctx) {
  PROFILE_EVENT_SCOPE(try_build_and_launch, "Engine.TryBuildAndLaunchScheduleResult");

  bool any_launched = false;
  bool any_pending = false;  // IsLaunchable but blocked by pipeline depth.

  for (size_t multi_batch_id = 0; multi_batch_id < max_pp_batch_num_; ++multi_batch_id) {
    PlanningBatch* planning_batch = planning_batches_[multi_batch_id].get();

    if (!planning_batch->IsLaunchable()) {
      // Diagnostic (throttled to ~1/s): record WHY the launch is gated so a wedge
      // can be attributed to an empty batch (transient resource shortage) vs a
      // request stuck with an unfinished inflight task (a lost completion event).
      static int64_t last_gate_log_ms = 0;
      const int64_t now_ms = ProfileTimer::GetCurrentTimeInMs();
      if (now_ms - last_gate_log_ms >= 1000) {
        last_gate_log_ms = now_ms;
        size_t inflight_cnt = 0;
        std::string inflight_ids;
        for (const auto& dp_batch : planning_batch->dp_batches) {
          for (const auto& r : dp_batch.running_reqs) {
            if (r.second != nullptr && !r.second->IsStoppedOrAborted() && r.second->HasInflightTask()) {
              ++inflight_cnt;
              if (inflight_ids.size() < 256) {
                inflight_ids += std::to_string(r.first) + ",";
              }
            }
          }
        }
        KLLM_LOG_DEBUG << "TryBuildAndLaunchScheduleResult gated (not launchable): multi_batch_id=" << multi_batch_id
                       << " running_req_num=" << planning_batch->GetRunningReqNum() << " inflight_reqs=" << inflight_cnt
                       << " inflight_ids=[" << inflight_ids << "]";
      }
      continue;
    }

    if (pipeline_depth_ >= kMaxPipelineDepth) {
      any_pending = true;
      continue;
    }

    std::shared_ptr<ScheduleResult> result = std::make_shared<ScheduleResult>();
    result->schedule_output = std::make_shared<ScheduleOutput>();

    // Batch insert all dp_batches[*].running_reqs into schedule_output->running_reqs.
    result->schedule_output->finish_req_ids.resize(dp_num_);
    result->schedule_output->recompute_req_ids.resize(dp_num_);
    for (size_t dp_idx = 0; dp_idx < dp_num_; ++dp_idx) {
      for (auto it : planning_batch->dp_batches[dp_idx].running_reqs) {
        result->schedule_output->running_reqs.push_back(it.second);
      }
      auto& dp_state = schedule_state_.schedule_states[multi_batch_id][dp_idx];
      // Info for nodes — per-batch schedule ops.
      result->schedule_output->finish_req_ids[dp_idx] = dp_state.schedule_ops_for_nodes.stopped_req_ids;
      result->schedule_output->recompute_req_ids[dp_idx] = dp_state.schedule_ops_for_nodes.recomputed_req_ids;
      KLLM_LOG_SCHEDULER << "multi_batch_id=" << multi_batch_id << " dp_idx=" << dp_idx
                         << ", dp_state=" << dp_state.schedule_ops_for_nodes.ToString();
      dp_state.schedule_ops_for_nodes.Reset();
    }

    FillLiveReqIds(*result->schedule_output);

    result->schedule_output->schedule_id = schedule_id_++;
    result->schedule_output->enable_profile_metrics = planning_batch->enable_profile_metrics;
    result->schedule_output->model_perf_config = planning_batch->model_perf_config;

    result->generation_output_group.multi_batch_id = multi_batch_id;
    result->generation_output_group.reqs.resize(dp_num_);
    for (size_t dp_idx = 0; dp_idx < dp_num_; ++dp_idx) {
      for (const auto& r : planning_batch->dp_batches[dp_idx].running_reqs) {
        result->generation_output_group.reqs[dp_idx].push_back(r.second);
        r.second->LaunchPlanningTask();
        HoldReleaseIfNeeded(r.second);
      }
    }

    // 为本轮 batch 中的 prefill 请求注册 pending put 计数
    if (global_cache_put_tracker_ && !result->schedule_output->running_reqs.empty()) {
      global_cache_put_tracker_->OnBatchDispatched(result->schedule_output->running_reqs);
    }

    ProcessScheduleDataInternal(multi_batch_id, *result);
    KLLM_LOG_SCHEDULER << "Built ScheduleResult for multi_batch_id=" << multi_batch_id
                       << ", schedule_id=" << result->schedule_output->schedule_id
                       << ", num_reqs=" << result->schedule_output->running_reqs.size()
                       << ", step_token_num=" << planning_batch->running_step_token_num
                       << ", step_logits_num=" << planning_batch->running_step_logits_num
                       << ", pipeline_depth=" << pipeline_depth_;

    // pd_v2: record this step's launch timestamp + token count; folded into the
    // per-step EWMA when its generation result returns (OnEventUpdateAfterGeneration → RecordStepLatency).
    last_step_launch_ms_ = ProfileTimer::GetCurrentTimeInMs();
    last_step_token_num_ = static_cast<uint32_t>(planning_batch->running_step_token_num);

    result_queue_.Put(result);
    if (workload_balancer_ != nullptr) {
      workload_balancer_->RecordInflightBatch(*planning_batch, ctx);
    }

    ++pipeline_depth_;
    slot_inflight_req_num_[multi_batch_id] += result->schedule_output->running_reqs.size();
    planning_batch->Reset();
    any_launched = true;
  }

  // If any batch is launchable but blocked by pipeline depth, keep the flag so
  // AsyncSchedulerLoop will retry after a generation result comes back.
  // If at least one batch was launched, clear the flag.
  // If nothing was launchable at all, leave the flag unchanged — the caller
  // (OnEventGetScheduleResult) will set it to true for the next retry.
  if (any_pending) {
    pending_get_schedule_result_ = true;
  } else if (any_launched) {
    pending_get_schedule_result_ = false;
  }

  return any_launched;
}

bool EventDrivenScheduleProcessor::TryBuildAndLaunchScheduleResult(ScheduleContext& ctx) {
  PROFILE_EVENT_SCOPE(try_build_and_launch, "Engine.TryBuildAndLaunchScheduleResult");
  if (IsBucketedSchedulingEnabled()) {
    return TryBuildAndLaunchBucketedScheduleResult(ctx);
  }

  const size_t execution_slot_id = ctx.GetCurrentMultiBatchId();
  PlanningBatch* planning_batch = planning_batches_[execution_slot_id].get();
  const size_t max_inflight_depth = IsBuildAheadEnabled() ? 2 : 1;
  if (!planning_batch->IsLaunchable(max_inflight_depth)) {
    return false;
  }
  if (pipeline_depth_ >= max_pp_batch_num_) {
    pending_get_schedule_result_ = true;
    return false;
  }
  KLLM_CHECK(!execution_slot_inflight_[execution_slot_id]);

  auto result = std::make_shared<ScheduleResult>();
  result->schedule_output = std::make_shared<ScheduleOutput>();
  result->schedule_output->finish_req_ids.resize(dp_num_);
  result->schedule_output->recompute_req_ids.resize(dp_num_);
  for (size_t dp_idx = 0; dp_idx < dp_num_; ++dp_idx) {
    for (const auto& req_it : planning_batch->dp_batches[dp_idx].running_reqs) {
      result->schedule_output->running_reqs.push_back(req_it.second);
    }
    auto& dp_state = schedule_state_.schedule_states[0][dp_idx];
    result->schedule_output->finish_req_ids[dp_idx] = dp_state.schedule_ops_for_nodes.stopped_req_ids;
    result->schedule_output->recompute_req_ids[dp_idx] = dp_state.schedule_ops_for_nodes.recomputed_req_ids;
    dp_state.schedule_ops_for_nodes.Reset();
  }

  FillLiveReqIds(*result->schedule_output);

  result->schedule_output->schedule_id = schedule_id_++;
  result->schedule_output->enable_profile_metrics = planning_batch->enable_profile_metrics;
  result->schedule_output->model_perf_config = planning_batch->model_perf_config;
  result->generation_output_group.multi_batch_id = execution_slot_id;
  result->generation_output_group.reqs.resize(dp_num_);
  for (size_t dp_idx = 0; dp_idx < dp_num_; ++dp_idx) {
    for (const auto& req_it : planning_batch->dp_batches[dp_idx].running_reqs) {
      const auto& req = req_it.second;
      result->generation_output_group.reqs[dp_idx].push_back(req);
      const ScheduleTaskWorkload workload = req->GetPlanningTask().workload;
      const bool is_middle_prefill =
          workload.prefill_token_num > 0 &&
          workload.prefill_start_offset + workload.prefill_token_num < req->GetPrefillingTokens().size();
      req->SetNextEligibleScheduleStep(ctx.GetScheduleStep() + (is_middle_prefill ? 1 : pipeline_stage_count_));
      HoldReleaseIfNeeded(req);
    }
  }
  result->schedule_output->LaunchScheduleOutput(max_inflight_depth);

  if (global_cache_put_tracker_ && !result->schedule_output->running_reqs.empty()) {
    global_cache_put_tracker_->OnBatchDispatched(result->schedule_output->running_reqs);
  }

  ProcessScheduleDataInternal(execution_slot_id, *result);
  KLLM_LOG_SCHEDULER << "Built ScheduleResult for execution_slot_id=" << execution_slot_id
                     << ", logical_step=" << ctx.GetScheduleStep()
                     << ", schedule_id=" << result->schedule_output->schedule_id
                     << ", num_reqs=" << result->schedule_output->running_reqs.size()
                     << ", step_token_num=" << planning_batch->running_step_token_num
                     << ", step_logits_num=" << planning_batch->running_step_logits_num
                     << ", pipeline_depth=" << pipeline_depth_;

  last_step_launch_ms_ = ProfileTimer::GetCurrentTimeInMs();
  last_step_token_num_ = static_cast<uint32_t>(planning_batch->running_step_token_num);
  result_queue_.Put(result);
  if (workload_balancer_ != nullptr) {
    workload_balancer_->RecordInflightBatch(*planning_batch, ctx);
  }

  ++pipeline_depth_;
  execution_slot_inflight_[execution_slot_id] = true;
  slot_inflight_req_num_[execution_slot_id] += result->schedule_output->running_reqs.size();
  planning_batch->Reset();
  pending_get_schedule_result_ = false;
  return true;
}

size_t EventDrivenScheduleProcessor::FindAvailableExecutionSlot(size_t start_slot_id) const {
  for (size_t offset = 0; offset < max_pp_batch_num_; ++offset) {
    const size_t candidate_slot_id = (start_slot_id + offset) % max_pp_batch_num_;
    if (!execution_slot_inflight_[candidate_slot_id]) {
      return candidate_slot_id;
    }
  }
  KLLM_THROW("No available EDS execution slot");
}

Status EventDrivenScheduleProcessor::ProcessScheduleDataInternal(size_t multi_batch_id, ScheduleResult& result) {
  // TODO(robertyuan): deep copy running_reqs to avoid InferRequest changesin async scheduling
  result.running_reqs.clear();
  for (auto& req : result.schedule_output->running_reqs) {
    req->accepted_tokens.clear();
    req->generated_tokens.clear();
    result.running_reqs[req->req_id] = req;
  }
  return Status();
}

void EventDrivenScheduleProcessor::RecordStepLatency() {
  if (last_step_launch_ms_ == 0) {
    return;  // no step launched yet
  }
  const int64_t now_ms = ProfileTimer::GetCurrentTimeInMs();
  const int64_t elapsed_ms = now_ms - last_step_launch_ms_;
  const uint32_t latency_us = static_cast<uint32_t>(std::max<int64_t>(0, elapsed_ms) * 1000);

  // EWMA with alpha = 0.2; first sample (old == 0) seeds directly.
  constexpr double kAlpha = 0.2;
  const uint32_t old_tok = step_token_ewma_.load(std::memory_order_relaxed);
  const uint32_t old_lat = step_latency_us_ewma_.load(std::memory_order_relaxed);
  const uint32_t new_tok = old_tok == 0
                               ? last_step_token_num_
                               : static_cast<uint32_t>(kAlpha * last_step_token_num_ + (1.0 - kAlpha) * old_tok);
  const uint32_t new_lat =
      old_lat == 0 ? latency_us : static_cast<uint32_t>(kAlpha * latency_us + (1.0 - kAlpha) * old_lat);
  step_token_ewma_.store(new_tok, std::memory_order_relaxed);
  step_latency_us_ewma_.store(new_lat, std::memory_order_relaxed);
  step_latency_us_inst_.store(latency_us, std::memory_order_relaxed);
}

ScheduleLoadStat EventDrivenScheduleProcessor::GetLocalLoadUnlocked() {
  ScheduleLoadStat stat;
  // schedule_states is a 2D matrix [multi_batch_id][dp_idx] after the
  // pipeline-parallel multi-batch rework; aggregate load across both dims.
  for (const auto& batch_states : schedule_state_.schedule_states) {
    for (const auto& dp_state : batch_states) {
      stat.waiting_reqs += static_cast<uint32_t>(dp_state.prefilling_reqs.size());
      stat.running_reqs += static_cast<uint32_t>(dp_state.decoding_reqs.size());
      for (const auto& req : dp_state.prefilling_reqs) {
        if (req != nullptr) {
          stat.pending_prefill_tokens += static_cast<uint64_t>(req->GetPlanningSequenceLen());
        }
      }
    }
  }
  stat.step_token_num = step_token_ewma_.load(std::memory_order_relaxed);
  stat.step_latency_us = step_latency_us_ewma_.load(std::memory_order_relaxed);
  stat.step_latency_us_inst = step_latency_us_inst_.load(std::memory_order_relaxed);
  return stat;
}

ScheduleLoadStat EventDrivenScheduleProcessor::GetLocalLoad() {
  // Reentrancy guard: snapshot_fn (engine PeerHealth provider) calls this from
  // the prefill-completion path, which fires synchronously via req->Notify()
  // inside HandleStopRequest — i.e. on the AsyncSchedulerLoop thread while it
  // already holds infer_request_mutex_. Re-locking the non-recursive mutex
  // there self-deadlocks the engine (observed: prefill wedged under load, GPU
  // 0%). Off-thread callers (heartbeat BroadcastSnapshot, IPC OnBarrierDone)
  // do not hold the lock and take it normally.
  if (std::this_thread::get_id() == async_loop_tid_.load(std::memory_order_relaxed)) {
    return GetLocalLoadUnlocked();
  }
  std::lock_guard<std::mutex> lk(infer_request_mutex_);
  return GetLocalLoadUnlocked();
}

void EventDrivenScheduleProcessor::SetScheduleBackend(std::shared_ptr<ScheduleBackendInterface> backend) {
  KLLM_LOG_SCHEDULER << "Setting ScheduleBackend " << backend.get();
  backend_ = std::move(backend);
  if (backend_ != nullptr && workload_balancer_ != nullptr) {
    backend_->SetWorkloadBalancer(workload_balancer_);
  }
}

void EventDrivenScheduleProcessor::SetScheduleHookManager(std::shared_ptr<ScheduleHookManagerInterface> hook_manager) {
  KLLM_LOG_SCHEDULER << "ScheduleHookManager: " << hook_manager.get();
  schedule_hook_manager_ = std::move(hook_manager);
  KLLM_CHECK(schedule_hook_manager_ != nullptr);
  schedule_hook_manager_->SetAsyncTaskFinishedCallback(
      [this](const EventAsyncTaskFinishedInfo& info) { EnqueueAsyncTaskFinished(info); });
}

void EventDrivenScheduleProcessor::SetWorkloadBalancer(std::shared_ptr<WorkloadBalancerInterface> workload_balancer) {
  KLLM_LOG_SCHEDULER << "WorkloadBalancer: " << workload_balancer.get();
  workload_balancer_ = std::move(workload_balancer);
  if (backend_ != nullptr) {
    backend_->SetWorkloadBalancer(workload_balancer_);
  }
}

void EventDrivenScheduleProcessor::SetGlobalCachePutTracker(std::shared_ptr<GlobalCachePutTracker> tracker) {
  global_cache_put_tracker_ = std::move(tracker);
  if (global_cache_put_tracker_ != nullptr) {
    // put-done IPC 入队后唤醒 AsyncSchedulerLoop，尽快 Drain（空事件即可）。
    global_cache_put_tracker_->SetSchedulerWake([this]() { event_queue_.Put(SchedEvent{}); });
  }
  KLLM_LOG_SCHEDULER << "GlobalCachePutTracker set for EventDrivenScheduleProcessor";
}

void EventDrivenScheduleProcessor::SetPpBatchDistributor(std::shared_ptr<PpBatchDistributor> distributor) {
  pp_batch_distributor_ = std::move(distributor);
  KLLM_LOG_SCHEDULER << "PpBatchDistributor set for EventDrivenScheduleProcessor";
}

void EventDrivenScheduleProcessor::SetCacheManagers(
    std::vector<std::shared_ptr<CacheManagerInterface>> dp_cache_managers) {
  KLLM_LOG_SCHEDULER << "CacheManager number: " << dp_cache_managers.size();
  KLLM_CHECK(dp_cache_managers.size() == dp_num_);
  dp_cache_managers_ = std::move(dp_cache_managers);
}

}  // namespace ksana_llm
