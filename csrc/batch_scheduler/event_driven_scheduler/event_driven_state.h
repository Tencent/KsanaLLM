/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * 事件驱动调度器：核心状态与规划数据结构，与设计文档 3.1 ~ 3.5 节对应。
 * ==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "runtime/infer_request.h"
#include "runtime/schedule_output.h"

namespace ksana_llm {

// Split-fuse 续块：kContext 且已有 KV（对齐 Batch waiting 里 !kv.empty()）。
// decode 不当续块：IsRequestAcceptable 与 decode 共用，decode 必须占一次名额。
// 须在 AllocateRequestBlocks 之前求值，alloc 会填 kv_cache_blocks。
inline bool IsEdsSplitFuseSlotHolder(const InferRequest& req) {
  return req.infer_stage == InferStage::kContext && !req.kv_cache_blocks.empty();
}

// 当前 DP 分组内计划进行的调度操作，主要是正常forward之外的调度操作。
struct DpScheduleOpsInPlan {
  std::unordered_set<int64_t> stop_req_ids;
  std::unordered_set<int64_t> recompute_req_ids;
};

// 当前 DP 分组内需要通知后续node的调度操作，对齐ScheduleOutput中的内容。
struct DpScheduleOpsForNodes {
  std::vector<int64_t> stopped_req_ids;     // notify all nodes to stop requests
  std::vector<int64_t> recomputed_req_ids;  // notify all nodes to recompute requests

  void Reset() {
    stopped_req_ids.clear();
    recomputed_req_ids.clear();
  }

  std::string ToString() const {
    std::ostringstream oss;
    oss << "DpScheduleOpsForNodes: ";
    if (!stopped_req_ids.empty()) {
      oss << " stopped_req_ids=" << Vector2Str(stopped_req_ids);
    }
    if (!recomputed_req_ids.empty()) {
      oss << ", recomputed_req_ids=" << Vector2Str(recomputed_req_ids);
    }
    return oss.str();
  }
};

// 单个 DP 分组内的请求与运行情况（设计文档 3.1）
struct DpScheduleState {
  std::unordered_map<int64_t, std::shared_ptr<InferRequest>> preprocessing_reqs;
  std::vector<std::shared_ptr<InferRequest>> prefilling_reqs;
  std::vector<std::shared_ptr<InferRequest>> decoding_reqs;

  DpScheduleOpsInPlan in_plan_schedule_ops;
  DpScheduleOpsForNodes schedule_ops_for_nodes;
};

// 调度器全局状态（设计文档 3.2）
struct ScheduleState {
  // Request queues are addressed as schedule_states[row][dp_idx]. One cell
  // contains the preprocessing, prefill, and decode queues for a DP rank.
  // `row` is a storage partition: it is neither a request's index inside a
  // queue nor the physical execution slot used by planning_batches_.
  //
  // Default EDS stores every request in row 0 while physical execution slots
  // rotate independently. The legacy pp_multibatch_wb_strategy partitions
  // requests by PP batch, so a request assigned to PP batch N is stored in row
  // N in that mode.
  std::vector<std::vector<DpScheduleState>> schedule_states;

  // Global request index: req_id -> InferRequest.
  // Used to locate request pointer when only req_id is available (e.g. async hook next_steps).
  std::unordered_map<int64_t, std::shared_ptr<InferRequest>> req_id_to_req_ptr;

  // req_id -> row in schedule_states[row][dp_idx]. The value is 0 in default
  // EDS and the request's assigned PP-batch index when the legacy
  // pp_multibatch_wb_strategy is enabled. Once assigned, a live request must
  // not move to another row; event handlers use this map to find its queue.
  std::unordered_map<int64_t, size_t> req_to_batch_idx;
};

// 当前在一个 DP 内已规划的 Batch（设计文档 3.3）
struct DpBatch {
  // 本 DP batch 内已规划请求：req_id -> InferRequest。
  std::unordered_map<int64_t, std::shared_ptr<InferRequest>> running_reqs;
  // 本 step 累计 token 数。
  size_t running_step_token_num = 0;
  // 本 step 累计 logits 数。
  size_t running_step_logits_num = 0;
  // 请求加入 batch 时记录的贡献，供 RemoveRunningReq 原样回退。
  struct ReqContribution {
    size_t tokens = 0;
    size_t logits = 0;
    // 加入时是否占了一次 max_batch_size 名额。回退时 kv 已非空，不能重新判定。
    bool consumed_slot = false;
  };
  std::unordered_map<int64_t, ReqContribution> req_id_to_contribution;

  // Reset planning state for reuse.
  void Reset() {
    running_reqs.clear();
    running_step_token_num = 0;
    running_step_logits_num = 0;
    req_id_to_contribution.clear();
  }

  // Check whether a request is already in this batch.
  bool IsInBatch(int64_t req_id) const { return running_reqs.find(req_id) != running_reqs.end(); }

 private:
  // Add a request into running_reqs and mark it as planning task.
  // This helper is only called by PlanningBatch to keep two-level counters consistent.
  void AddRunningReq(const std::shared_ptr<InferRequest>& req, bool consume_slot) {
    KLLM_CHECK(req != nullptr);
    KLLM_CHECK(!IsInBatch(req->req_id));
    // Charge the tokens this step actually forwards.
    const size_t added_tokens = req->GetPlanningQueryLen();
    const size_t added_logits = req->GetPlanningSamplingTokenNum();
    running_step_token_num += added_tokens;
    running_step_logits_num += added_logits;
    req_id_to_contribution[req->req_id] = {added_tokens, added_logits, consume_slot};
    req->SetPlanningTask();
    running_reqs.emplace(req->req_id, req);
  }

  friend struct PlanningBatch;
};

// 当前已规划的一个 Batch，可能跨多 DP（设计文档 3.4）
struct PlanningBatch {
  int batch_idx = 0;
  // One entry per dp_idx. The vector is indexed directly by dp_idx.
  std::vector<DpBatch> dp_batches;
  size_t running_req_num = 0;
  size_t running_step_token_num = 0;
  size_t running_step_logits_num = 0;
  // 对齐 Batch step_batch_size：Schedule 开头计入 waiting 续块，之后每个新占名额的请求 +1。
  // 上限 max_batch_size。
  size_t slot_occupancy_num = 0;

  // 由 ModelPerfBackend::Schedule 置为 true；TryBuildAndLaunchScheduleResult 据此
  // 在 ScheduleOutput 中设置 enable_profile_metrics，通知 Executor 采集 ProfileMetrics。
  bool enable_profile_metrics = false;
  bool model_perf_capture_start = false;
  bool model_perf_capture_stop = false;

  // Reset planning state for reuse.
  void Reset() {
    running_req_num = 0;
    running_step_token_num = 0;
    running_step_logits_num = 0;
    slot_occupancy_num = 0;
    enable_profile_metrics = false;
    model_perf_capture_start = false;
    model_perf_capture_stop = false;
    for (auto& dp_batch : dp_batches) {
      dp_batch.Reset();
    }
  }

  // Add one running request into target dp batch and aggregate workload counters.
  // consume_slot：是否占用一次 max_batch_size 名额（对齐 Batch 在 !holds_batch_slot 时
  // Increase）。须由调用方在 AllocateRequestBlocks 之前传入；此处 kv 已被 alloc 填满，
  // 不能再判。默认 true：漏传只会少准入。
  void AddRunningReq(size_t dp_idx, const std::shared_ptr<InferRequest>& req, bool consume_slot = true) {
    KLLM_CHECK(dp_idx < dp_batches.size());
    KLLM_CHECK(req != nullptr);
    KLLM_CHECK(!dp_batches[dp_idx].IsInBatch(req->req_id));
    ++running_req_num;
    // Charge the tokens this step actually forwards.
    running_step_token_num += req->GetPlanningQueryLen();
    running_step_logits_num += req->GetPlanningSamplingTokenNum();
    if (consume_slot) {
      ++slot_occupancy_num;
    }
    dp_batches[dp_idx].AddRunningReq(req, consume_slot);
  }

  // Remove request from target dp batch if exists and update aggregated counters.
  bool RemoveRunningReq(size_t dp_idx, int64_t req_id) {
    KLLM_CHECK(dp_idx < dp_batches.size());
    auto& dp_batch = dp_batches[dp_idx];
    auto it = dp_batch.running_reqs.find(req_id);
    if (it == dp_batch.running_reqs.end()) {
      return false;
    }
    const auto& req = it->second;
    KLLM_CHECK(req != nullptr);
    KLLM_CHECK(running_req_num > 0);
    --running_req_num;
    // Recover the token / logits contribution recorded at AddRunningReq time.
    // We CANNOT recompute it from the InferRequest here because the planning
    // workload may already have been cleared on the request when this is
    // called (see the original comment that explicitly opted out of recovery).
    // Without this, every completed request leaks its tokens into
    // running_step_token_num forever: a short req with input_tokens=3603
    // followed by a 128K req fails IsRequestAcceptable because
    // 3603 + 128003 > max_step_token_num = 131072.
    auto contrib_it = dp_batch.req_id_to_contribution.find(req_id);
    if (contrib_it != dp_batch.req_id_to_contribution.end()) {
      const size_t tok = contrib_it->second.tokens;
      const size_t lgt = contrib_it->second.logits;
      KLLM_CHECK(dp_batch.running_step_token_num >= tok);
      KLLM_CHECK(dp_batch.running_step_logits_num >= lgt);
      KLLM_CHECK(running_step_token_num >= tok);
      KLLM_CHECK(running_step_logits_num >= lgt);
      dp_batch.running_step_token_num -= tok;
      dp_batch.running_step_logits_num -= lgt;
      running_step_token_num -= tok;
      running_step_logits_num -= lgt;
      // 与 token/logits 一样按加入时的记录回退。Schedule 开头计入的续块没有
      // contribution，不会被减掉。
      if (contrib_it->second.consumed_slot) {
        KLLM_CHECK(slot_occupancy_num > 0);
        --slot_occupancy_num;
      }
      dp_batch.req_id_to_contribution.erase(contrib_it);
    }
    // 从 batch 中移除时必须清理 planning_task_，否则该请求被放回队列后，
    // ProcessDecodingQueue/ProcessPrefillingQueue 会因 HasPlanningTask()=true 永久跳过它。
    req->ResetPlanningTask();
    dp_batch.running_reqs.erase(it);
    return true;
  }

  // Get total running request count across all dp batches.
  size_t GetRunningReqNum() const { return running_req_num; }

  // 快速可 launch 判定，不拷贝 running_reqs 到 ScheduleOutput；语义同 ScheduleOutput::IsLaunchable(max_depth)。
  // max_depth=1（慢路径）: 任一 req 有 inflight 即不可 launch；
  // max_depth=2（build-ahead）: 允许 inflight_count_<2 的 req 继续 launch。
  bool IsLaunchable(size_t max_depth = 1) const {
    if (running_req_num == 0) {
      return false;
    }
    for (const auto& dp_batch : dp_batches) {
      for (const auto& r : dp_batch.running_reqs) {
        const std::shared_ptr<InferRequest>& req = r.second;
        KLLM_CHECK(req != nullptr);
        // 同步跳过 aborted 请求：客户端取消后该 req 仍可能短暂留在 batch 中等待清理，
        // 不应阻塞整个 batch 的 launch。否则一旦该 req 还有 inflight_task_ 残留会卡住 IsLaunchable。
        if (req->IsStoppedOrAborted()) {
          continue;
        }
        if (!req->HasInflightCapacity(max_depth)) {
          return false;
        }
      }
    }
    return true;
  }
};

}  // namespace ksana_llm
