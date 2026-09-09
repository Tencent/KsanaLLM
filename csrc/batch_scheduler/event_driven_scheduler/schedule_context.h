/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * 事件驱动调度器：Hook 与调度器共享的上下文。
 * ==============================================================================*/
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "batch_scheduler/event_driven_scheduler/event_driven_state.h"
#include "batch_scheduler/event_driven_scheduler/event_driven_types.h"
#include "cache_manager/cache_manager_interface.h"

namespace ksana_llm {

// Hook 异步任务完成时调用的回调类型（通常由调度器设为 UpdateAfterAsyncTaskFinished）
using AsyncTaskFinishedCallback = std::function<void(const EventAsyncTaskFinishedInfo&)>;

// 责任链 / Hook 与调度器共享的上下文，可扩展（如挂异步线程池等）
class ScheduleContext {
 public:
  void SetScheduleState(ScheduleState* schedule_state) { schedule_state_ = schedule_state; }

  // 本轮调度开始时间（毫秒时间戳），用于 PreSchedule 的 timeout 判定基准。
  void SetScheduleStartTimeInMs(int64_t schedule_start_time_in_ms) {
    schedule_start_time_in_ms_ = schedule_start_time_in_ms;
  }
  int64_t GetScheduleStartTimeInMs() const { return schedule_start_time_in_ms_; }

  // 一个 DP 对应一个 cache manager，索引即 dp_idx。
  void SetDpCacheManagers(const std::vector<std::shared_ptr<CacheManagerInterface>>* dp_cache_managers) {
    dp_cache_managers_ = dp_cache_managers;
  }

  // Selects the reusable execution slot being planned. Backends write the
  // result into planning_batches_[multi_batch_id], and the same ID is copied
  // into GenerationOutputGroup so completion releases that slot. The ID wraps
  // and may be reused after completion; it does not select a request queue in
  // default EDS.
  void SetCurrentMultiBatchId(size_t multi_batch_id) { current_multi_batch_id_ = multi_batch_id; }
  size_t GetCurrentMultiBatchId() const { return current_multi_batch_id_; }
  // Selects the first dimension in schedule_states[row][dp_idx] from which the
  // backend reads preprocessing_reqs, prefilling_reqs, and decoding_reqs.
  // This row is neither a request's index inside a batch nor the physical
  // execution slot selected by current_multi_batch_id_. Default EDS stores all
  // requests in row 0; only the legacy pp_multibatch_wb_strategy stores a
  // request in the row for its assigned PP batch.
  void SetScheduleStateRowIndex(size_t schedule_state_row_index) {
    schedule_state_row_index_ = schedule_state_row_index;
  }
  size_t GetScheduleStateRowIndex() const { return schedule_state_row_index_; }
  // Sets the logical sequence number of the candidate batch being evaluated.
  // Backends compare it with InferRequest::next_eligible_schedule_step to keep
  // a request out of the pipeline until its earlier PP work has advanced far
  // enough. This number never indexes a container and does not wrap when an
  // execution slot is reused. Build-ahead may evaluate schedule_step + offset
  // before earlier batches have completed.
  void SetScheduleStep(size_t schedule_step) { schedule_step_ = schedule_step; }
  size_t GetScheduleStep() const { return schedule_step_; }

  // ---- DpScheduleState access ----

  // Returns one DP's state from schedule_states[schedule_state_row_index][dp_idx].
  const DpScheduleState& GetDpScheduleState(size_t schedule_state_row_index, size_t dp_idx) const {
    assert(schedule_state_ != nullptr);
    return schedule_state_->schedule_states.at(schedule_state_row_index).at(dp_idx);
  }

  // Number of allocated rows in schedule_states[row][dp_idx]. Default EDS may
  // allocate several rows to match execution-slot capacity but stores requests
  // only in row 0, leaving the other rows empty.
  size_t GetScheduleStateRowCount() const {
    assert(schedule_state_ != nullptr);
    return schedule_state_->schedule_states.size();
  }

  // 输入 req_id 获取对应 InferRequestPtr。
  std::shared_ptr<InferRequest> GetReqById(int64_t req_id) const {
    if (schedule_state_ == nullptr) {
      return nullptr;
    }
    auto it = schedule_state_->req_id_to_req_ptr.find(req_id);
    if (it == schedule_state_->req_id_to_req_ptr.end()) {
      return nullptr;
    }
    return it->second;
  }

  // 输入 dp_idx 获取对应的 std::shared_ptr<CacheManagerInterface> 引用。
  const std::shared_ptr<CacheManagerInterface>& GetDpCacheManager(size_t dp_idx) const {
    KLLM_CHECK_WITH_INFO(dp_cache_managers_ != nullptr, "dp_cache_managers_ is nullptr");
    return dp_cache_managers_->at(dp_idx);
  }

  // Returns mutable planned operations from schedule_states[row][dp_idx].
  DpScheduleOpsInPlan& GetMutableInPlanScheduleOps(size_t schedule_state_row_index, size_t dp_idx) const {
    return schedule_state_->schedule_states[schedule_state_row_index][dp_idx].in_plan_schedule_ops;
  }

  // ---- Per-request schedule_states row lookup ----

  // Returns the row containing req_id's preprocessing, prefill, or decode
  // queue. The returned value is used only as schedule_states[row][dp_idx]; it
  // is not the request's position within that queue and is not an execution
  // slot. A missing entry is a state-machine bug and throws KLLM_THROW.
  size_t GetScheduleStateRowIndexForRequest(int64_t req_id) const {
    assert(schedule_state_ != nullptr);
    auto it = schedule_state_->req_to_batch_idx.find(req_id);
    if (it == schedule_state_->req_to_batch_idx.end()) {
      KLLM_THROW(FormatStr("req_id=%ld not found in req_to_batch_idx_, state machine bug", req_id));
    }
    return it->second;
  }

  void SetScheduleStateRowIndexForRequest(int64_t req_id, size_t schedule_state_row_index) {
    schedule_state_->req_to_batch_idx[req_id] = schedule_state_row_index;
  }

  void RemoveScheduleStateRowIndexForRequest(int64_t req_id) { schedule_state_->req_to_batch_idx.erase(req_id); }

 private:
  ScheduleState* schedule_state_ = nullptr;
  int64_t schedule_start_time_in_ms_ = 0;
  const std::vector<std::shared_ptr<CacheManagerInterface>>* dp_cache_managers_ = nullptr;
  // Index of the reusable slot in planning_batches_ used by this Schedule()
  // call. Range: [0, max_pp_batch_num). A completed slot can be selected again.
  size_t current_multi_batch_id_ = 0;
  // First index used for backend reads from schedule_states[row][dp_idx]. See
  // SetScheduleStateRowIndex for the distinction from current_multi_batch_id_.
  size_t schedule_state_row_index_ = 0;
  // Monotonic logical pipeline-injection sequence for this Schedule() call.
  // It gates a request against next_eligible_schedule_step; it is not a vector
  // index and is independent of the reusable current_multi_batch_id_ slot.
  size_t schedule_step_ = 0;
};

}  // namespace ksana_llm
