/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <deque>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "runtime/infer_request.h"
#include "runtime/request_state.h"
#include "runtime/schedule_output.h"

namespace ksana_llm {

struct BatchState {
  explicit BatchState(size_t multi_batch_id, const BatchSchedulerConfig& batch_scheduler_config,
                      std::shared_ptr<ScheduleOutputPool> schedule_output_pool)
      : multi_batch_id_(multi_batch_id), batch_scheduler_config_(batch_scheduler_config) {
    schedule_output = schedule_output_pool->GetFreeScheduleOutput();

    schedule_output->running_reqs.reserve(batch_scheduler_config_.max_batch_size);
  }

  void MergeWaitingReqs(std::vector<std::shared_ptr<InferRequest>>& waiting_reqs) {
    std::lock_guard<std::mutex> guard(queue_mutex);

    size_t in_processing_req_num = schedule_output->running_reqs.size();
    in_processing_req_num += waiting_queue.size();

    // Process requests from the head of waiting_reqs until we reach max_batch_size
    size_t processed_count = 0;
    while (processed_count < waiting_reqs.size() && in_processing_req_num < batch_scheduler_config_.max_batch_size) {
      auto& infer_request = waiting_reqs[processed_count];
      if (waiting_queue.size() < batch_scheduler_config_.max_waiting_queue_len) {
        waiting_queue.push_back(infer_request);
        in_processing_req_num++;
        processed_count++;
      } else {
        KLLM_LOG_ERROR << "waiting queue is full, req " << infer_request->req_id << " failed.";

        // Reject this request.
        infer_request->finish_status = Status(RET_EXCEED_CAPACITY, "waiting queue is full.");
        infer_request->finished = true;
        StampOnce(infer_request->finish_time_us);

        infer_request->Notify();
        processed_count++;
      }
    }
    KLLM_LOG_DEBUG << "multi_batch_id: " << multi_batch_id_ << " : Merged " << processed_count << " waiting requests";
    // Remove the processed requests from waiting_reqs
    if (processed_count > 0) {
      waiting_reqs.erase(waiting_reqs.begin(), waiting_reqs.begin() + processed_count);
    }
  }

  void ResetInfoBeforeSchedule() {
    schedule_time_in_ms = GetCurrentTimeInMs();
    step_sched_finish = false;
  }

  // Append every request id this batch state may still hold an executor resource for.
  // Ids may repeat; the consumer de-duplicates. Caller must hold queue_mutex.
  void CollectLiveReqIdsUnderLock(std::vector<int64_t>& live_req_ids) const {
    for (const std::shared_ptr<InferRequest>& req : schedule_output->running_reqs) {
      if (req != nullptr) {
        live_req_ids.push_back(req->req_id);
      }
    }
    for (const std::vector<std::shared_ptr<InferRequest>>* queue :
         {&waiting_queue, &mock_queue, &transfer_queue, &decoding_queue}) {
      for (const std::shared_ptr<InferRequest>& req : *queue) {
        if (req != nullptr) {
          live_req_ids.push_back(req->req_id);
        }
      }
    }
    for (const auto& entry : async_stoped_reqs) {
      live_req_ids.push_back(entry.first);
    }
    for (const auto& entry : async_recomputed_reqs) {
      live_req_ids.push_back(entry.first);
    }
    for (const auto& entry : pending_recompute_after_put) {
      live_req_ids.push_back(entry.first);
    }
  }

  std::string ToString(bool include_details = false) const {
    std::ostringstream oss;
    oss << " BatchState(multi_batch_id:" << multi_batch_id_ << ", waiting_queue_size:" << waiting_queue.size()
        << ", decoding_queue_size:" << decoding_queue.size();
    if (transfer_queue.size() > 0) {
      oss << ", transfer_queue_size:" << transfer_queue.size();
    }
    if (async_stoped_reqs.size() > 0) {
      oss << ", async_stop_req_size:" << async_stoped_reqs.size();
    }
    if (async_recomputed_reqs.size() > 0) {
      oss << ", async_recompute_req_size:" << async_recomputed_reqs.size();
    }
    oss << ", step_sched_finish:" << step_sched_finish << ") ";

    if (include_details) {
      oss << ", waiting_queue:[";
      for (const auto& req : waiting_queue) {
        oss << req->req_id << " ";
      }
      oss << "], decoding_queue:[";
      for (const auto& req : decoding_queue) {
        oss << req->req_id << " ";
      }
      oss << "]";
      if (transfer_queue.size() > 0) {
        oss << ", transfer_queue:[";
        for (const auto& req : transfer_queue) {
          oss << req->req_id << " ";
        }
        oss << "]";
      }
      if (async_recomputed_reqs.size() > 0) {
        oss << ", async_recomputed_reqs:[";
        for (const auto& req : async_recomputed_reqs) {
          oss << req.second->req_id << " ";
        }
        oss << "]";
      }
    }
    return oss.str();
  }

  friend std::ostream& operator<<(std::ostream& os, const BatchState& b) {
    os << b.ToString();
    return os;
  }

  size_t multi_batch_id_;

  // The config of batch scheduler.
  BatchSchedulerConfig batch_scheduler_config_;

  // The waiting queue, double end queue.
  std::vector<std::shared_ptr<InferRequest>> waiting_queue;

  // The mocked req queue， used to make sure attn has one req at least.
  std::vector<std::shared_ptr<InferRequest>> mock_queue;

  // The kv transfer queue, vector.
  std::vector<std::shared_ptr<InferRequest>> transfer_queue;

  // Running decoding requests
  std::vector<std::shared_ptr<InferRequest>> decoding_queue;

  struct StoppedReqInfo {
    std::shared_ptr<InferRequest> infer_request;
    Status ret_status;
    RequestState req_state;
  };
  std::unordered_map<int64_t, StoppedReqInfo> async_stoped_reqs;
  std::unordered_map<int64_t, std::shared_ptr<InferRequest>> async_recomputed_reqs;

  // Requests whose RecomputeRequest re-admission into waiting_queue was parked because
  // their prefix-cache cached_request destruction was itself deferred (pending an
  // in-flight async global-cache put) -- see ContinuousBatchingStrategy::SyncRecomputeRequest
  // and the pending_recompute_after_put drain in ContinuousBatchingStrategy::Schedule.
  // Re-admitting immediately would let ProcessWaitingQueue's first-prefill-step
  // GetRequestPrefixBlockNumber call find the still-kRunning stale cached_request and trip
  // its state guard. Moved into waiting_queue once GlobalCachePutTracker::IsDeferred(req_id)
  // reports the real destroy has run.
  std::unordered_map<int64_t, std::shared_ptr<InferRequest>> pending_recompute_after_put;

  // To guard queue.
  std::mutex queue_mutex;

  // The current timestamp for current schedule loop.
  uint64_t schedule_time_in_ms;

  // Whether current scheduler step have finished.
  bool step_sched_finish = false;

  // The current schedule output
  ScheduleOutput* schedule_output = nullptr;
};

}  // namespace ksana_llm
