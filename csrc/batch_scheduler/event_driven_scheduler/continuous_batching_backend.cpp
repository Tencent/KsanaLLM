/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * 事件驱动调度器：参考 ContinuousBatchingStrategy 的 ProcessDecodingQueue / ProcessWaitingQueue
 * 实现 ContinuousBatchingBackend，仅处理 decoding_reqs 与 prefilling_reqs。
 * ==============================================================================*/

#include "batch_scheduler/event_driven_scheduler/continuous_batching_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "batch_scheduler/planning_workload_estimator.h"
#include "batch_scheduler/request_admission.h"
#include "batch_scheduler/request_finish_checker.h"
#include "cache_manager/prefix_cache_manager.h"
#include "configure/environment.h"
#include "configure/schedule_config_parser.h"
#include "profiler/reporter.h"
#include "runtime/fast_path_controller.h"
#include "runtime/schedule_output.h"
#include "runtime/speculative/common/spec_scheduling_info.h"
#include "runtime/speculative/common/speculative_resource_profile.h"
#include "utils/clear_cache_stats.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"

namespace ksana_llm {

namespace {

uint64_t BuildEventKey(ScheduleBackendEventType type, size_t dp_idx, int64_t req_id) {
  return (static_cast<uint64_t>(type) << 56) ^ (static_cast<uint64_t>(dp_idx) << 32) ^ static_cast<uint64_t>(req_id);
}

void EmitEventOnce(ScheduleBackendEventType type, size_t dp_idx, const std::shared_ptr<InferRequest>& req,
                   const Status& status, std::vector<ScheduleBackendEvent>& events,
                   std::unordered_set<uint64_t>& emitted_event_keys) {
  KLLM_CHECK(req != nullptr);
  KLLM_LOG_SCHEDULER << "EmitEventOnce: type=" << ScheduleBackendEventType2Str(type) << " dp_idx=" << dp_idx
                     << " req_id=" << req->req_id;
  const uint64_t event_key = BuildEventKey(type, dp_idx, req->req_id);
  if (!emitted_event_keys.insert(event_key).second) {
    return;
  }
  ScheduleBackendEvent event;
  event.type = type;
  event.dp_idx = dp_idx;
  event.req_ptr = req;
  event.status = status;
  events.push_back(std::move(event));
}

size_t GetMaxRequiredTokenNum(size_t token_num, const SpecSchedulingInfo& info) {
  KLLM_LOG_DEBUG << "GetMaxRequiredTokenNum: token_num=" << token_num
                 << " extra_token_capacity=" << info.extra_token_capacity;
  return token_num + info.extra_token_capacity;
}

bool IsDpBatchFull(const DpBatch& dp_batch, const BatchSchedulerConfig& config) {
  KLLM_CHECK(config.max_batch_size > 0);
  return dp_batch.running_reqs.size() >= static_cast<size_t>(config.max_batch_size);
}

bool DpBatchHasPrefill(const DpBatch& dp_batch) {
  for (const auto& item : dp_batch.running_reqs) {
    if (item.second->GetPlanningTask().workload.prefill_token_num > 0) {
      return true;
    }
  }
  return false;
}

// 已经拿着 compressor slot 的人数：未停的 decode（含在飞、没进格子的）和已有 KV 的续块。
// aborted / stopped 不计入：它们和本拍新 prefill 进同一份 ScheduleOutput，executor 先 Free 再 Alloc。
size_t CountLiveCompressorSlotHolders(const ScheduleContext& context, size_t dp_num) {
  size_t holding = 0;
  const size_t row_n = context.GetScheduleStateRowCount();
  for (size_t row = 0; row < row_n; ++row) {
    for (size_t dp = 0; dp < dp_num; ++dp) {
      const DpScheduleState& state = context.GetDpScheduleState(row, dp);
      for (const auto& req : state.decoding_reqs) {
        if (req == nullptr || req->aborted || req->IsStopped()) {
          continue;
        }
        ++holding;
      }
      for (const auto& req : state.prefilling_reqs) {
        if (req == nullptr || req->aborted || req->IsStopped() || !IsEdsSplitFuseSlotHolder(*req)) {
          continue;
        }
        ++holding;
      }
    }
  }
  return holding;
}

}  // namespace

ContinuousBatchingBackend::ContinuousBatchingBackend(const BatchSchedulerConfig& batch_scheduler_config,
                                                     const RuntimeConfig& runtime_config)
    : ScheduleBackendInterface(batch_scheduler_config),
      runtime_config_(runtime_config),
      scheduling_info_(GetAggregatedSchedulingInfo()) {
  KLLM_CHECK(batch_scheduler_config.max_pp_batch_num > 0);
}

SpecSchedulingInfo ContinuousBatchingBackend::GetAggregatedSchedulingInfo() const {
  SpecSchedulingInfo info;
  // Speculative resources from registered decoder profiles.
  auto spec_profile = SpeculativeRegistry::Get().Aggregate(batch_scheduler_config_);

  // Keep KV reservation on the registry's dedicated field; workload_multiplier also includes non-KV work such as
  // PTP placeholders and therefore cannot safely stand in for cache depth.
  info.extra_kv_tokens = spec_profile.extra_kv_tokens;
  info.extra_token_capacity = spec_profile.extra_token_capacity;
  info.workload_multiplier = static_cast<size_t>(spec_profile.workload_multiplier);

  // Compatibility guard: incompatible speculative decoders detected via config.
  // Runtime enforcement via CompositeSpeculativeDecoder::AreAllCompatible().
  if (batch_scheduler_config_.mtp_step_num > 0 && batch_scheduler_config_.ptp_step_num > 0) {
    KLLM_LOG_WARNING << "Incompatible speculative decoders detected; "
                     << "speculative resource requirements will be limited. "
                     << "This will be enforced by CompositeSpeculativeDecoder at runtime.";
    info.workload_multiplier = batch_scheduler_config_.mtp_step_num;
  }
  return info;
}

void ContinuousBatchingBackend::Schedule(const ScheduleContext& context,
                                         std::vector<std::shared_ptr<PlanningBatch>>& planning_batches,
                                         std::vector<ScheduleBackendEvent>& events) {
  events.clear();
  if (stopped_.load()) {
    return;
  }

  KLLM_CHECK(!planning_batches.empty());

  size_t multi_batch_id = context.GetCurrentMultiBatchId();
  KLLM_CHECK(multi_batch_id < planning_batches.size());
  PlanningBatch& planning_batch = *planning_batches[multi_batch_id];
  for (auto& dp_batch : planning_batch.dp_batches) {
    dp_batch.arm_prefill_size_join_guard = DpBatchHasPrefill(dp_batch);
  }

  std::unordered_set<uint64_t> emitted_event_keys;
  // pd_v2: scan preprocessing_reqs for client abort (defer stop when awaiting prefill).
  ScanAbortedPreprocessingReqs(context, planning_batch, events, emitted_event_keys);
  std::unordered_set<size_t> blocked_prefill_dps;
  ProcessDecodingQueue(context, planning_batch, blocked_prefill_dps, events, emitted_event_keys);
  // 窗口拦截使用独立集合，不与 ProcessDecodingQueue 的集合混用，避免依赖调用顺序。
  std::unordered_set<size_t> interval_blocked_dps;
  BlockPrefillInDecodeInterval(context, planning_batch, interval_blocked_dps);
  blocked_prefill_dps.insert(interval_blocked_dps.begin(), interval_blocked_dps.end());
  ProcessPrefillingQueue(context, planning_batch, blocked_prefill_dps, events, emitted_event_keys);
  ArmPrefillDecodeInterval(context, planning_batch, /*interval_held=*/!interval_blocked_dps.empty());
}

void ContinuousBatchingBackend::BlockPrefillInDecodeInterval(const ScheduleContext& context,
                                                             const PlanningBatch& planning_batch,
                                                             std::unordered_set<size_t>& interval_blocked_dps) {
  const size_t interval = batch_scheduler_config_.prefill_decode_interval;
  if (interval == 0 || !last_prefill_schedule_step_.has_value()) {
    return;
  }
  const size_t step = context.GetScheduleStep();
  const size_t last_prefill_step = *last_prefill_schedule_step_;
  // 不在窗口内（尚未 admit 过 prefill，或已经走完 interval 个 decode step）时 prefill 正常调度。
  if (step <= last_prefill_step || step - last_prefill_step > interval) {
    return;
  }
  // 此时 running_reqs 只含本轮已规划的 decode（prefill 尚未加入），即本 step 实际执行的 decode batch。
  // 只有 decode 真的会执行时才拦截 prefill：否则 step 无法推进，窗口永远不会结束。
  bool blocked = false;
  for (size_t dp_idx = 0; dp_idx < planning_batch.dp_batches.size(); ++dp_idx) {
    const size_t decode_num = planning_batch.dp_batches[dp_idx].running_reqs.size();
    if (decode_num == 0 || decode_num < batch_scheduler_config_.prefill_decode_interval_min_bs) {
      continue;
    }
    interval_blocked_dps.insert(dp_idx);
    blocked = true;
  }
  if (!blocked) {
    // decode 数不足 min_bs 或没有 decode 时窗口作废，下一次 prefill 立即放行。
    last_prefill_schedule_step_.reset();
    return;
  }
  KLLM_LOG_SCHEDULER << "Hold prefill in decode interval, step=" << step << ", last_prefill_step=" << last_prefill_step
                     << ", interval=" << interval;
}

void ContinuousBatchingBackend::ArmPrefillDecodeInterval(const ScheduleContext& context,
                                                         const PlanningBatch& planning_batch, bool interval_held) {
  if (batch_scheduler_config_.prefill_decode_interval == 0) {
    return;
  }
  // 窗口是全局的：只要本 step 有任一 DP 被拦截 prefill，就不能因为另一个 DP 的 prefill 重新武装窗口，
  // 否则未被拦截的 DP 会每 step 刷新窗口，被拦截 DP 的 prefill 将无限期推迟。
  if (interval_held) {
    return;
  }
  for (const auto& dp_batch : planning_batch.dp_batches) {
    if (DpBatchHasPrefill(dp_batch)) {
      last_prefill_schedule_step_ = context.GetScheduleStep();
      return;
    }
  }
}

void ContinuousBatchingBackend::UpdateWithGenerationResult(size_t multi_batch_id,
                                                           const GenerationOutputGroup& generation_output,
                                                           const ScheduleContext& context,
                                                           std::vector<ScheduleBackendEvent>& events) {
  events.clear();
  if (stopped_.load()) {
    return;
  }

  std::unordered_set<uint64_t> emitted_event_keys;
  for (size_t dp_idx = 0; dp_idx < generation_output.reqs.size(); ++dp_idx) {
    std::shared_ptr<CacheManagerInterface> cache_manager = context.GetDpCacheManager(dp_idx);
    for (const auto& req : generation_output.reqs[dp_idx]) {
      // req should never be nullptr here; otherwise the state machine is broken.
      KLLM_CHECK(req != nullptr);
      req->FinishGenerationResult();
      if (req->IsStopped() || req->finished) {
        req->generated_tokens.clear();
        req->accepted_tokens.clear();
        req->draft_tokens.clear();
        if (req->HasInflightTask()) {
          req->ResetInflightTask();
        }
        continue;
      }

      KLLM_LOG_SCHEDULER << "Processing generation result for req_id=" << req->req_id << " dp_idx=" << dp_idx
                         << ", generated_tokens=" << Vector2Str(req->generated_tokens);

      const bool already_eos = req->IsEosGenerated();
      const bool inflight_update_ok = req->UpdateAfterInflightTaskFinished();
      if (!inflight_update_ok) {
        req->flexible_cached_copy_tasks.clear();
        continue;
      }
      // Reset before abort handling so delayed stop processing can proceed.
      req->ResetInflightTask();
      req->flexible_cached_copy_tasks.clear();

      // Request may become stopped after UpdateAfterInflightTaskFinished(); emit stop event immediately.
      if (req->IsStopped()) {
        continue;
      }

      if (!req->finish_status.OK()) {
        req->finished = true;
        StampOnce(req->finish_time_us);
        EmitEventOnce(ScheduleBackendEventType::kStopRequest, dp_idx, req, req->finish_status, events,
                      emitted_event_keys);
        continue;
      }

      // If client aborted (e.g. disconnected mid-stream), emit a stop event so HandleStopRequest releases
      // KV blocks and calls req->Notify(), which signals abort_waiter and wakes the dying_request thread
      // parked in ~StreamingIterator().
      if (req->aborted) {
        KLLM_LOG_WARNING << "client aborted in UpdateWithGenerationResult, emit stop: req_id=" << req->req_id
                         << " dp_idx=" << dp_idx;
        req->finish_status = Status(RET_REQUEST_TERMINATED, "req aborted in running.");
        EmitEventOnce(ScheduleBackendEventType::kStopRequest, dp_idx, req, req->finish_status, events,
                      emitted_event_keys);
        REPORT_COUNTER("forward_req_aborted_num", static_cast<size_t>(1));
        continue;
      }

      if (already_eos) {
        continue;
      }

      bool block_merged = false;
      const bool defer_merged_block_recycle = req->HasInflightTask();
      // The KDA state is published on prefill step boundaries only, so the recorded hit length has
      // to end on a block boundary. Per-block validity is tracked by
      // PrefixCachedBlock::has_linear_attn_snapshot, which is what the hit side matches on,
      // so the granularity here is the block size (not split_fuse_token_num).
      const size_t shareable_tokens =
          LinearAttnShareableTokens(req->kv_cached_token_num, runtime_config_.attn_backend_config.block_token_num,
                                    runtime_config_.linear_attn_snapshot_enabled);
      const Status update_status = cache_manager->UpdateRequestTokens(
          req->req_id, req->forwarding_tokens, shareable_tokens, req->kv_cache_blocks, block_merged,
          req->swa_kv_cache_blocks, req->swa_kv_cache_block_idx_offsets, defer_merged_block_recycle);
      if (!update_status.OK()) {
        KLLM_LOG_SCHEDULER << "UpdateRequestTokens failed for req_id=" << req->req_id << ", dp_idx=" << dp_idx
                           << ", status=" << update_status.GetMessage()
                           << ", forwarding_tokens.size=" << req->forwarding_tokens.size()
                           << ", kv_cached_token_num=" << req->kv_cached_token_num
                           << ", kv_cache_blocks.size=" << req->kv_cache_blocks.size()
                           << " => emitting kRecomputeRequest";
        EmitEventOnce(ScheduleBackendEventType::kRecomputeRequest, dp_idx, req, update_status, events,
                      emitted_event_keys);
        continue;
      }

      // 内部清理请求（仅 /clear_cache 路由设置 clear 标记，正常流量无法设置）。
      if (req->clear_prefix_cache) {
        size_t freed_fa = 0;
        size_t freed_swa = 0;
        size_t skipped_active_swa = 0;
        auto* prefix_cache_manager_ptr = dynamic_cast<PrefixCacheManager*>(cache_manager.get());
        if (prefix_cache_manager_ptr != nullptr) {
          prefix_cache_manager_ptr->ClearAllCachedBlocks(freed_fa, freed_swa, skipped_active_swa);
          KLLM_LOG_WARNING << "clear cache: freed FA blocks=" << freed_fa << ", swept SWA blocks=" << freed_swa
                           << ", skipped active SWA blocks=" << skipped_active_swa << ", req_id=" << req->req_id
                           << ", dp_idx=" << dp_idx;
          REPORT_COUNTER("clear_cache_freed_fa_blocks", freed_fa);
          REPORT_COUNTER("clear_cache_freed_swa_blocks", freed_swa);
          REPORT_COUNTER("clear_cache_skipped_active_swa_blocks", skipped_active_swa);
          // Publish the numbers for /clear_cache (ServingOp::get_last_clear_cache_stats).
          {
            auto& stats = GetClearCacheStats();
            stats.freed_swa_blocks.store(freed_swa, std::memory_order_relaxed);
            stats.freed_fa_blocks.store(freed_fa, std::memory_order_relaxed);
            stats.skipped_active_swa_blocks.store(skipped_active_swa, std::memory_order_relaxed);
            stats.sequence.fetch_add(1, std::memory_order_release);
          }
          // Hand the numbers back to the HTTP layer through req_ctx (see KsanaPythonOutput).
          if (req->req_ctx != nullptr) {
            (*req->req_ctx)["clear_cache_freed_fa_blocks"] = std::to_string(freed_fa);
            (*req->req_ctx)["clear_cache_freed_swa_blocks"] = std::to_string(freed_swa);
            (*req->req_ctx)["clear_cache_skipped_active_swa_blocks"] = std::to_string(skipped_active_swa);
          }
        }
      }

      if (IsRequestFinished(req, batch_scheduler_config_)) {
        req->finished = true;
        StampOnce(req->finish_time_us);
        EmitEventOnce(ScheduleBackendEventType::kStopRequest, dp_idx, req, req->finish_status, events,
                      emitted_event_keys);
        continue;
      }

      // Intermediate split-fuse chunks stay in kContext and do not produce a
      // generated token. NotifyStep would stamp TTFT at the first chunk.
      if (!req->is_mock_req && req->infer_stage != InferStage::kContext) {
        req->NotifyStep();
      }
    }
  }
}

void ContinuousBatchingBackend::Stop() { stopped_.store(true); }

void ContinuousBatchingBackend::ProcessDecodingQueue(const ScheduleContext& context, PlanningBatch& planning_batch,
                                                     std::unordered_set<size_t>& blocked_prefill_dps,
                                                     std::vector<ScheduleBackendEvent>& events,
                                                     std::unordered_set<uint64_t>& emitted_event_keys) {
  blocked_prefill_dps.clear();
  // NOTE:
  // - For decoding stage, allocation failure is handled in a dp-level manner.
  // - If *all* allocatable requests in a dp fail to allocate blocks and no running requests in the dp, it indicates OOM
  //   pressure. The scheduler should trigger a recompute event to release memory.
  // - Keep split_fuse enabled: reclaim KV via recompute, and skip Prefill on blocked DPs
  //   (same role as BatchScheduler step_sched_finish) instead of disabling fuse.
  const std::vector<WorkloadQuota> dp_scheduling_order =
      workload_balancer_->GetDpSchedulingOrderAndQuota(planning_batch, context, InferStage::kDecode);

  // 同一 dp_idx 可能有多轮 quota，需要跨 quota 聚合 has_schedulable_req / has_scheduled_req / candidate。
  // round-1 small_quota 拒绝后不能立刻触发 recompute，round-2 large_quota 才是预期 fallback。
  struct DecodeDpAggregate {
    // 有可调度候选：请求已经通过前置过滤，准备尝试调度。
    bool has_schedulable_req = false;
    // 有成功调度请求：至少一个请求已经成功分配 block，并加入 running batch。
    bool has_scheduled_req = false;
    std::shared_ptr<InferRequest> decoding_recompute_candidate;
    Status last_failed_status;
  };
  std::unordered_map<size_t, DecodeDpAggregate> agg_by_dp;
  // dp_first_seen_order: 保序去重的 dp_idx 索引，与 agg_by_dp 配套使用。
  // 同一 dp_idx 在 dp_scheduling_order 中会出现多次（round-1 small_quota +
  // round-2 large_quota），这里仅在首次遇到某 dp_idx 时记录一次，记录的是它
  // 被调度到的先后顺序。后处理阶段（recompute 触发）按此顺序遍历，而非直接
  // 遍历 agg_by_dp——unordered_map 遍历顺序不确定，借此保证遍历/触发顺序稳定可复现。
  std::vector<size_t> dp_first_seen_order;
  dp_first_seen_order.reserve(dp_scheduling_order.size());

  for (const WorkloadQuota& quota : dp_scheduling_order) {
    const size_t dp_idx = quota.dp_idx;
    KLLM_CHECK(dp_idx < planning_batch.dp_batches.size());
    const DpScheduleState& dp_state = context.GetDpScheduleState(context.GetScheduleStateRowIndex(), dp_idx);
    auto& dp_batch = planning_batch.dp_batches[dp_idx];
    auto& cache_manager = context.GetDpCacheManager(dp_idx);

    KLLM_LOG_SCHEDULER << "ProcessDecodingQueue: dp_idx=" << dp_idx
                       << ", decoding_reqs=" << dp_state.decoding_reqs.size()
                       << ", running_reqs=" << dp_batch.running_reqs.size()
                       << ", step_token_limit=" << quota.step_token_limit;

    auto agg_it = agg_by_dp.find(dp_idx);
    if (agg_it == agg_by_dp.end()) {
      agg_it = agg_by_dp.emplace(dp_idx, DecodeDpAggregate{}).first;
      dp_first_seen_order.push_back(dp_idx);
    }
    DecodeDpAggregate& agg = agg_it->second;

    for (const auto& req : dp_state.decoding_reqs) {
      KLLM_CHECK(req != nullptr);

      // Catch reqs aborted while sitting in the decoding queue — must emit
      // kStopRequest so HandleStopRequest releases blocks and notifies
      // abort_waiter (otherwise the dying_request thread parked in
      // ~StreamingIterator() blocks forever).
      if (req->aborted) {
        KLLM_LOG_WARNING << "client aborted in decoding queue, emit stop: req_id=" << req->req_id
                         << " dp_idx=" << dp_idx;
        EmitEventOnce(ScheduleBackendEventType::kStopRequest, dp_idx, req,
                      Status(RET_REQUEST_TERMINATED, "client aborted"), events, emitted_event_keys);
        continue;
      }
      // stop 路径若未及时从 decoding_reqs 剔除，跳过入批，避免硬断言打崩进程
      if (req->IsStopped()) {
        KLLM_LOG_WARNING << "stopped req still in decoding queue, skip: req_id=" << req->req_id << " dp_idx=" << dp_idx;
        continue;
      }

      if (IsDpBatchFull(dp_batch, batch_scheduler_config_)) {
        KLLM_LOG_SCHEDULER << "Skip adding decoding req because batch is full. dp_idx=" << dp_idx
                           << ", running_reqs=" << dp_batch.running_reqs.size()
                           << ", max_batch_size=" << batch_scheduler_config_.max_batch_size;
        break;
      }

      if (dp_batch.IsInBatch(req->req_id)) {
        continue;
      }
      if (req->HasPlanningTask()) {
        continue;
      }
      if (req->GetNextEligibleScheduleStep() > context.GetScheduleStep()) {
        continue;
      }
      if (req->pd_v2.awaiting_prefill) {
        continue;
      }
      if (req->release_hold) {
        continue;
      }
      // M=1 may plan inflight decode; launch still waits for its result.
      if (batch_scheduler_config_.max_pp_batch_num > 1 && req->HasInflightTask()) {
        // A second inflight step is valid only while the first step still has
        // no materialized result and the fast-path handoff can bridge their
        // token dependency.
        const bool predecessor_result_is_pending = req->HasPendingGenerationResult();
        const bool predecessor_token_is_materialized = !req->generated_tokens.empty();
        const bool token_handoff_is_disabled = !FastPathController::GetInstance().IsEnabledAtStartup();
        const bool inflight_capacity_is_exhausted = !req->HasInflightCapacity(InferRequest::kMaxInflightDepth);
        const bool cannot_build_ahead = predecessor_result_is_pending || predecessor_token_is_materialized ||
                                        token_handoff_is_disabled || inflight_capacity_is_exhausted;
        if (cannot_build_ahead) {
          continue;
        }
        // Do not build-ahead a step that depends on a soon-to-finish inflight
        // step. When that step hits max_new_tokens / max_token_len, head may
        // wait forever for a handoff token that is never published (PP>1
        // deadlock under long decode, e.g. sharegpt max_tokens=4096).
        const size_t generated_num = req->output_tokens.size() > req->input_tokens.size()
                                         ? req->output_tokens.size() - req->input_tokens.size()
                                         : 0;
        const bool has_generation_limit = req->sampling_config.max_new_tokens > 0;
        const bool would_reach_generation_limit =
            generated_num + req->GetInflightCount() >= static_cast<size_t>(req->sampling_config.max_new_tokens);
        if (has_generation_limit && would_reach_generation_limit) {
          continue;
        }
        const bool would_reach_sequence_limit =
            req->output_tokens.size() + req->GetInflightCount() >= batch_scheduler_config_.max_token_len;
        if (would_reach_sequence_limit) {
          continue;
        }
      }

      EstimateRequestPlanningWorkload(req, scheduling_info_.workload_multiplier);

      agg.has_schedulable_req = true;
      // pd_v2: 允许 kv_from_remote 也就是正在进行decode的请求成为抢占候选。Decode 侧请求都会带 kv_from_remote=true，
      if (agg.decoding_recompute_candidate == nullptr) {
        agg.decoding_recompute_candidate = req;
      }

      // admission 用本步 query token 数，不能用整段序列长度（decode 累计会误拒）。
      const size_t max_required_token_num = GetMaxRequiredTokenNum(req->GetPlanningSequenceLen(), scheduling_info_);
      const size_t step_query_token_num = GetMaxRequiredTokenNum(req->GetPlanningQueryLen(), scheduling_info_);
      // decode 一步只算 per-step query (sampling + draft ≈ 3 token), 全局与 per-dp 检查同单位,
      // 故两个参数都传 step_query_token_num。
      const bool request_acceptable = workload_balancer_->IsRequestAcceptable(
          req, planning_batch, quota, step_query_token_num, step_query_token_num);
      if (!request_acceptable) {
        KLLM_LOG_SCHEDULER << "Skip decoding req_id=" << req->req_id << ", dp_idx=" << dp_idx
                           << ": IsRequestAcceptable=false, running_req_num=" << planning_batch.GetRunningReqNum()
                           << ", max_batch_size=" << batch_scheduler_config_.max_batch_size
                           << ", max_required_token_num=" << max_required_token_num
                           << ", step_query_token_num=" << step_query_token_num
                           << ", planning_seq_len=" << req->GetPlanningSequenceLen()
                           << ", dp_running_step_token=" << planning_batch.dp_batches[dp_idx].running_step_token_num
                           << ", batch_running_step_token=" << planning_batch.running_step_token_num
                           << ", sampling_token_num=" << req->sampling_token_num;
        continue;
      }

      KLLM_LOG_SCHEDULER << "req_id=" << req->req_id << ", max_required_token_num=" << max_required_token_num
                         << ", step_query_token_num=" << step_query_token_num;
      const size_t req_step_block_num = cache_manager->GetRequestStepBlockNumber(req->req_id, max_required_token_num);
      Status status = cache_manager->AllocateRequestBlocks(
          req->req_id, req_step_block_num, req->kv_cache_blocks, req->swa_kv_cache_blocks,
          req->swa_kv_cache_block_idx_offsets, req->mamba_kv_cache_block_id);
      // -1 on failure: a failed allocation must not keep the previous step's boundary block.
      req->nextn_boundary_src_block = -1;
      if (status.OK()) {
        req->nextn_boundary_src_block = cache_manager->GetNextnBoundarySrcBlock(req->req_id);
        agg.has_scheduled_req = true;
        planning_batch.AddRunningReq(dp_idx, req);
        // T4: first entry into the running batch = scheduled (decode compute start on the pd_v2
        // Decode node). Revives waiting_ms = scheduled - arrive in the access log.
        StampOnce(req->scheduled_time_us);
        KLLM_LOG_SCHEDULER << "Allocated " << req_step_block_num << " blocks for req_id=" << req->req_id
                           << ", add to batch, " << req->ScheduleStateToStr();
      } else {
        agg.last_failed_status = status;
      }
    }
  }

  // 同一 dp 的所有 quota 都处理完后再触发 recompute/swapout，避免跳过 round-2 fallback。
  // 优先 recompute 已持有 KV block 的 prefilling 请求，否则选择一个 decoding 请求。
  // Do not disable split_fuse: keep chunking and skip Prefill on unresolved Decode DPs.
  for (size_t dp_idx : dp_first_seen_order) {
    const DecodeDpAggregate& agg = agg_by_dp.at(dp_idx);
    if (!agg.has_schedulable_req || agg.has_scheduled_req) {
      continue;
    }
    // Decode candidates existed but none were scheduled: block Prefill on this DP for
    // the rest of this Schedule() (Apply may free KV later; next PP / retry can proceed).
    blocked_prefill_dps.insert(dp_idx);
    const size_t schedule_state_row_index = context.GetScheduleStateRowIndex();
    const DpScheduleState& dp_state = context.GetDpScheduleState(schedule_state_row_index, dp_idx);
    DpScheduleOpsInPlan& in_plan_ops = context.GetMutableInPlanScheduleOps(schedule_state_row_index, dp_idx);
    auto& dp_batch = planning_batch.dp_batches[dp_idx];
    if (dp_batch.running_reqs.size() != 0 || !in_plan_ops.stop_req_ids.empty() ||
        !in_plan_ops.recompute_req_ids.empty()) {
      continue;
    }
    std::shared_ptr<InferRequest> recompute_candidate = nullptr;
    for (const auto& prefill_req : dp_state.prefilling_reqs) {
      // 同步排除 aborted 请求：避免把已被客户端取消的请求误选为 recompute 候选。
      if (prefill_req == nullptr || prefill_req->IsStoppedOrAborted()) {
        continue;
      }
      if (prefill_req->release_hold) {
        continue;
      }
      // pd_v2 state-machine invariant check: a req with pd_v2_awaiting_prefill
      // = true has kv_cache_blocks wired into peer Prefill's RDMA target list.
      // It MUST sit in preprocessing_reqs (the hook chain returned
      // kWaitAsyncResult, which routes there) and be invisible to backend
      // victim scans. If we see one here, the state machine drifted somewhere
      // — log loudly so we can locate the bug. We deliberately do NOT skip
      // it: silent skip would mask the bug; letting recompute proceed will
      // surface as visible KV corruption in tests, which is the correct
      // failure mode for a state-machine violation.
      if (prefill_req->pd_v2.awaiting_prefill) {
        KLLM_LOG_ERROR << "State machine violation: pd_v2 state-C req_id=" << prefill_req->req_id
                       << " (pd_v2_awaiting_prefill=true) found in prefilling_reqs, "
                       << "expected preprocessing_reqs. RDMA may be in flight.";
      }
      if (!prefill_req->kv_cache_blocks.empty()) {
        recompute_candidate = prefill_req;
        KLLM_LOG_INFO << "Recompute prefilling request for blocked Decode. req_id=" << prefill_req->req_id
                      << ", dp_idx=" << dp_idx << ", kv_cache_blocks=" << prefill_req->kv_cache_blocks.size();
        break;
      }
    }
    if (recompute_candidate == nullptr && (dp_state.decoding_reqs.size() > 1)) {
      recompute_candidate = agg.decoding_recompute_candidate;
    }
    if (recompute_candidate == nullptr) {
      KLLM_LOG_SCHEDULER << "Decode blocked with no recompute victim; skip Prefill on this DP. dp_idx=" << dp_idx
                         << ", multi_batch_id=" << context.GetCurrentMultiBatchId();
      continue;
    }
    // The kv_from_remote branch is handled downstream in HandleRecomputeRequest.
    EmitEventOnce(ScheduleBackendEventType::kRecomputeRequest, dp_idx, recompute_candidate, agg.last_failed_status,
                  events, emitted_event_keys);
    in_plan_ops.recompute_req_ids.insert(recompute_candidate->req_id);
  }
}

void ContinuousBatchingBackend::ProcessPrefillingQueue(const ScheduleContext& context, PlanningBatch& planning_batch,
                                                       const std::unordered_set<size_t>& blocked_prefill_dps,
                                                       std::vector<ScheduleBackendEvent>& events,
                                                       std::unordered_set<uint64_t>& emitted_event_keys) {
  const std::vector<WorkloadQuota> dp_scheduling_order =
      workload_balancer_->GetDpSchedulingOrderAndQuota(planning_batch, context, InferStage::kContext);

  // 同一 dp_idx 可能有多轮 quota，需要跨 quota 聚合 has_schedulable_req / has_scheduled_req，
  // 避免 round-1 small_quota 拒绝后直接 recompute，跳过 round-2 large_quota fallback。
  struct PrefillDpAggregate {
    // 有可调度候选：请求已经通过前置过滤，准备尝试调度。
    bool has_schedulable_req = false;
    // 有成功调度请求：至少一个请求已经成功分配 block，并加入 running batch。
    bool has_scheduled_req = false;
    Status last_failed_status;
  };
  std::unordered_map<size_t, PrefillDpAggregate> agg_by_dp;
  std::optional<size_t> live_slot_holders;
  // 与 CompressorSlotResource::Init 的容量一致。
  const size_t slot_capacity = static_cast<size_t>(batch_scheduler_config_.max_batch_size) *
                               static_cast<size_t>(batch_scheduler_config_.max_pp_batch_num);
  // dp_first_seen_order: 保序去重的 dp_idx 索引，与 agg_by_dp 配套使用。
  // 同一 dp_idx 在 dp_scheduling_order 中会出现多次（round-1 small_quota +
  // round-2 large_quota），这里仅在首次遇到某 dp_idx 时记录一次，记录的是它
  // 被调度到的先后顺序。后处理阶段（recompute 触发）按此顺序遍历，而非直接
  // 遍历 agg_by_dp——unordered_map 遍历顺序不确定，借此保证遍历/触发顺序稳定可复现。
  std::vector<size_t> dp_first_seen_order;
  dp_first_seen_order.reserve(dp_scheduling_order.size());

  for (const WorkloadQuota& quota : dp_scheduling_order) {
    const size_t dp_idx = quota.dp_idx;
    KLLM_CHECK(dp_idx < planning_batch.dp_batches.size());
    // Mirror BatchScheduler step_sched_finish: do not admit Prefill on DPs whose
    // Decode could not schedule any candidate this step.
    if (blocked_prefill_dps.count(dp_idx) != 0) {
      KLLM_LOG_SCHEDULER << "Skip Prefill on Decode-blocked DP. dp_idx=" << dp_idx
                         << ", multi_batch_id=" << context.GetCurrentMultiBatchId();
      continue;
    }
    const DpScheduleState& dp_state = context.GetDpScheduleState(context.GetScheduleStateRowIndex(), dp_idx);

    auto& dp_batch = planning_batch.dp_batches[dp_idx];
    auto& cache_manager = context.GetDpCacheManager(dp_idx);

    KLLM_LOG_SCHEDULER << "ProcessPrefillingQueue: dp_idx=" << dp_idx
                       << ", prefilling_reqs=" << dp_state.prefilling_reqs.size()
                       << ", running_reqs=" << dp_batch.running_reqs.size()
                       << ", step_token_limit=" << quota.step_token_limit;

    auto agg_it = agg_by_dp.find(dp_idx);
    if (agg_it == agg_by_dp.end()) {
      agg_it = agg_by_dp.emplace(dp_idx, PrefillDpAggregate{}).first;
      dp_first_seen_order.push_back(dp_idx);
    }
    PrefillDpAggregate& agg = agg_it->second;

    for (const auto& req : dp_state.prefilling_reqs) {
      if (IsDpBatchFull(dp_batch, batch_scheduler_config_)) {
        KLLM_LOG_SCHEDULER << "Skip adding prefilling req because batch is full. dp_idx=" << dp_idx
                           << ", running_reqs=" << dp_batch.running_reqs.size()
                           << ", max_batch_size=" << batch_scheduler_config_.max_batch_size;
        break;
      }

      // aborted 优先 emit stop；已 stop 则跳过。勿用 IsStoppedOrAborted 短路，否则 abort 分支不可达。
      if (req == nullptr) {
        continue;
      }
      if (req->aborted) {
        KLLM_LOG_WARNING << "client aborted in prefilling queue, emit stop: req_id=" << req->req_id
                         << " dp_idx=" << dp_idx;
        EmitEventOnce(ScheduleBackendEventType::kStopRequest, dp_idx, req,
                      Status(RET_REQUEST_TERMINATED, "client aborted"), events, emitted_event_keys);
        continue;
      }
      if (req->IsStopped()) {
        continue;
      }
      if (dp_batch.IsInBatch(req->req_id)) {
        continue;
      }
      if (req->HasPlanningTask()) {
        continue;
      }
      if (req->GetNextEligibleScheduleStep() > context.GetScheduleStep()) {
        continue;
      }
      if (req->pd_v2.awaiting_prefill) {
        continue;
      }
      // 不依赖上面的 IsInBatch / eligible step：hold 期间 block 仍可能被外部读取，不能再排进本 batch。
      if (req->release_hold) {
        continue;
      }
      // M>1 still skips inflight prefills so a continuation cannot dual-launch
      // via IsLaunchable(2). M=1 must still see the queue-head inflight prefill
      // so its next chunk can be grouped while the current SO is in flight.
      if (batch_scheduler_config_.max_pp_batch_num > 1 && req->HasInflightTask()) {
        continue;
      }

      EstimateRequestPlanningWorkload(req, scheduling_info_.workload_multiplier);
      agg.has_schedulable_req = true;

      bool is_first_prefill_step = true;
      bool is_last_prefill_step = true;
      size_t shared_block_num = 0;
      size_t shared_token_num = 0;
      size_t req_step_block_num = 0;
      size_t seq_token_num = req->GetPlanningSequenceLen();
      ScheduleTaskWorkload planning_workload = req->GetPlanningWorkload();
      // 跳过条件：hook 已经分配过 block (kv_cache_blocks 非空)。这条路径覆盖
      // pd_v2 / V1 + global cache async 等场景：GlobalCacheQueryHook 已完成
      // GetRequestPrefixBlockNumber + AllocateRequestBlocks，state 已推到 kRunning，
      // 此处再调 GetRequestPrefixBlockNumber 会撞状态守卫 (要求 kWaiting / is_remote_loading)。
      // 直接复用 hook 写入的 workload。
      const bool prepared_by_hook = !req->kv_cache_blocks.empty();
      if (prepared_by_hook) {
        is_first_prefill_step = (planning_workload.prefill_start_offset == 0);
        shared_token_num = planning_workload.prefill_start_offset;
      } else if (planning_workload.prefill_start_offset == 0) {
        Status status =
            cache_manager->GetRequestPrefixBlockNumber(req->req_id, req->GetPrefillingTokens(), seq_token_num,
                                                       shared_block_num, req_step_block_num, shared_token_num);
        if (!status.OK()) {
          KLLM_LOG_SCHEDULER << "Skip prefilling req_id=" << req->req_id
                             << ": GetRequestPrefixBlockNumber failed: " << status.GetMessage();
          continue;
        }
      } else {
        is_first_prefill_step = false;
        shared_token_num = planning_workload.prefill_start_offset;
      }

      // Same launch shape as prefix cache off. See ContinuousBatchingStrategy.
      size_t req_step_token_num = seq_token_num - shared_token_num;
      if (batch_scheduler_config_.split_fuse_token_num > 0 &&
          req_step_token_num > batch_scheduler_config_.split_fuse_token_num) {
        // not the last prefill step, adjust planning workload
        KLLM_LOG_SCHEDULER << "req_id=" << req->req_id
                           << ". Not the last prefill step, req_step_token_num:" << req_step_token_num
                           << ", split_fuse_token_num:" << batch_scheduler_config_.split_fuse_token_num
                           << ", adjust current planning workload " << planning_workload.ToString();
        is_last_prefill_step = false;
        planning_workload.prefill_token_num -= (req_step_token_num - batch_scheduler_config_.split_fuse_token_num);
        req_step_token_num = batch_scheduler_config_.split_fuse_token_num;
        req->SetPlanningWorkload(planning_workload);
        seq_token_num = req->GetPlanningSequenceLen();
      }

      // KDA 快照只在块末发布：把本步截到 64 块边界，尾巴留给下一步，
      // 这样每一步的步末都落在块边界上（都有 state 快照），radix 才能按 64 token 复用。
      if (runtime_config_.linear_attn_snapshot_enabled) {
        const size_t snapshot_block = runtime_config_.attn_backend_config.block_token_num;
        const size_t snapshot_boundary = (seq_token_num / snapshot_block) * snapshot_block;
        // Leave a tail shorter than one block alone: cutting it would leave a <64-token "middle chunk"
        // that NextN fill rejects (it needs a following prompt token), and that tail cannot fill a block
        // anyway, so it gains no snapshot.
        if (snapshot_boundary > shared_token_num && snapshot_boundary < seq_token_num) {
          is_last_prefill_step = false;
          planning_workload.prefill_token_num -= seq_token_num - snapshot_boundary;
          req_step_token_num = snapshot_boundary - shared_token_num;
          req->SetPlanningWorkload(planning_workload);
          seq_token_num = req->GetPlanningSequenceLen();
        }
      }

      // 首个 prefill step 命中 prefix cache 时，MLA attention kernel 需要按完整
      // prefix + new 序列预留 prefix_kv_buffer，故全局 max_step 检查使用整条 seq。
      //
      // 但 split-fuse 的续块中 prefill_start_offset 表示本请求已经本地计算完成的
      // chunk，而不是 prefix-cache 命中。把这段历史再计入本 step 的全局 token
      // 数会使第二块起必然超过 max_step_token_num，并把正常的准入拒绝误触发为
      // recompute（随后关闭 split fuse，长请求永久无法被调度）。续块实际发给
      // executor 的只有当前 req_step_token_num，故这里也只按当前块检查。
      const bool is_split_fuse_continuation =
          !is_first_prefill_step && batch_scheduler_config_.split_fuse_token_num > 0;
      // per-dp quota 检查用 req_step_token_num (本步实际新算的 token): 它与 dp_batch
      // .running_step_token_num 累加的 per-step query 同单位, 也不会让 prefix 命中的请求被
      // per-dp 份额误拒 (见 IsRequestAcceptable 的 dp 空豁免)。
      // 首步全局 max_step 检查也按 uncached query (req_step_token_num) 计费，避免 prefix
      // cache 命中时整条 seq 反复撞 max_step_token_num 被拒 (影响 IsRequestAcceptable)。
      const size_t req_total_token_num =
          (is_first_prefill_step || is_split_fuse_continuation) ? req_step_token_num : seq_token_num;
      const bool request_acceptable =
          workload_balancer_->IsRequestAcceptable(req, planning_batch, quota, req_total_token_num, req_step_token_num);
      if (!request_acceptable) {
        KLLM_LOG_SCHEDULER << "Skip prefilling req_id=" << req->req_id
                           << ": IsRequestAcceptable=false, running_req_num=" << planning_batch.GetRunningReqNum()
                           << ", req_step_token_num=" << req_step_token_num;
        continue;
      }

      // 与准入同一时点：此处 kv 仍是 alloc 前状态。alloc 之后取会把新 prefill 判成续块。
      const bool consume_slot = !IsEdsSplitFuseSlotHolder(*req);
      if (consume_slot) {
        if (!live_slot_holders.has_value()) {
          live_slot_holders = CountLiveCompressorSlotHolders(context, planning_batch.dp_batches.size());
        }
        if (*live_slot_holders >= slot_capacity) {
          KLLM_LOG_SCHEDULER << "Skip prefilling req_id=" << req->req_id << ", dp_idx=" << dp_idx
                             << ": compressor slots held=" << *live_slot_holders << ", slot_capacity=" << slot_capacity;
          continue;
        }
      }

      const size_t dp_max_logits_num =
          batch_scheduler_config_.max_batch_size * batch_scheduler_config_.max_decode_tokens_per_req;
      SanitizeUserDraftTokens(*req, batch_scheduler_config_, dp_max_logits_num);

      // Account for user-provided draft tokens (e.g., ASR custom) not counted in
      // seq_token_num. Keep model-backed lookahead in the dedicated argument so
      // input and draft chunks are rounded independently, matching the V1 scheduler
      // and cache-manager allocation contract.
      KLLM_LOG_SCHEDULER << "req_id=" << req->req_id << ". seq_token_num:" << seq_token_num
                         << ", shared_token_num:" << shared_token_num
                         << ", draft_tokens:" << req->draft_tokens.spec.size()
                         << ", extra_kv_tokens:" << scheduling_info_.extra_kv_tokens;
      req_step_block_num = cache_manager->GetRequestStepBlockNumber(
          req->req_id, seq_token_num + req->draft_tokens.spec.size(), scheduling_info_.extra_kv_tokens);

      const size_t launch_block_threshold =
          static_cast<size_t>(std::ceil(dp_batch.running_reqs.size() * batch_scheduler_config_.launch_block_threshold));
      const size_t total_free_block_num = cache_manager->GetRequestUsableBlockNumber(req->req_id);
      if (req_step_block_num + launch_block_threshold > total_free_block_num) {
        KLLM_LOG_SCHEDULER << "Skip prefilling req_id=" << req->req_id
                           << ": block threshold check failed, req_step_block_num=" << req_step_block_num
                           << ", launch_block_threshold=" << launch_block_threshold
                           << ", total_free_block_num=" << total_free_block_num;
        continue;
      }

      // -1 on failure: a failed allocation must not keep the previous step's boundary block.
      req->nextn_boundary_src_block = -1;
      Status status;
      if (req->encoder_replay_split_prefill) {
        status = cache_manager->ExtendSwaForEncoderReplay(
            req->req_id, shared_token_num, seq_token_num + req->draft_tokens.spec.size(),
            scheduling_info_.extra_kv_tokens, req->swa_kv_cache_blocks, req->swa_kv_cache_block_idx_offsets);
      }
      if (status.OK()) {
        status = cache_manager->AllocateRequestBlocks(req->req_id, req_step_block_num, req->kv_cache_blocks,
                                                      req->swa_kv_cache_blocks, req->swa_kv_cache_block_idx_offsets,
                                                      req->mamba_kv_cache_block_id);
      }
      if (!status.OK()) {
        KLLM_LOG_SCHEDULER << "Failed to allocate blocks for req_id=" << req->req_id
                           << ", required_block_num=" << req_step_block_num
                           << ", total_free_block_num=" << total_free_block_num;
        agg.last_failed_status = status;
        continue;
      }
      req->nextn_boundary_src_block = cache_manager->GetNextnBoundarySrcBlock(req->req_id);
      agg.has_scheduled_req = true;

      // hook 已在准入时写过 persist / fa_cached；此处只覆盖本路径自己 Allocate 的请求。
      if (!prepared_by_hook) {
        req->ApplySwaEncoderReplayAfterAllocate(cache_manager, shared_block_num, is_first_prefill_step);
      }

      // Prefix/flexible 命中硬上限 seq-1，shared_token_num 恒小于 seq_token_num，不再走 FullHit 回退。
      if (shared_token_num > 0) {
        size_t planning_prefill_token_num =
            planning_workload.prefill_token_num + planning_workload.prefill_start_offset;
        planning_workload.prefill_start_offset = shared_token_num;
        planning_workload.prefill_token_num = planning_prefill_token_num - shared_token_num;
        req->SetPlanningWorkload(planning_workload);

        ScheduleTaskWorkload remaining_workload = req->GetRemainingWorkload();
        size_t prefill_token_num = remaining_workload.prefill_token_num + remaining_workload.prefill_start_offset;
        remaining_workload.prefill_start_offset = shared_token_num;
        remaining_workload.prefill_token_num = prefill_token_num - shared_token_num;
        req->SetRemainingWorkload(remaining_workload);
      }

      // Only the first prefill step's shared_token_num is a real prefix-cache hit.
      if (is_first_prefill_step && shared_token_num > 0) {
        // Single source of truth: the Request member (works even when req_ctx is null, e.g.
        // pd_v2 Prefill). KsanaPythonOutput / StreamingIterator read it back.
        req->prefix_cache_hit_tokens = static_cast<int>(shared_token_num);
      }

      req->SetCacheHitStatus(shared_token_num, planning_workload.prefill_start_offset == 0);
      if (runtime_config_.enable_decoder_swa_bounded_replay) {
        planning_workload = req->GetPlanningWorkload();
        planning_workload.sampling_token_num =
            is_last_prefill_step ? std::max(size_t{1}, req->logits_custom_length) : 0;
        req->sampling_token_num = planning_workload.sampling_token_num;
        req->SetPlanningWorkload(planning_workload);
      }
      // pd_v2 split-fuse: whether this forward is the final prefill chunk.
      req->is_last_prefill_step = is_last_prefill_step;
      planning_batch.AddRunningReq(dp_idx, req);
      if (consume_slot) {
        ++*live_slot_holders;
      }
      // T4 (aggregate/prefill path): first entry into the running batch = scheduled.
      StampOnce(req->scheduled_time_us);
      KLLM_LOG_SCHEDULER << "req_id=" << req->req_id << ", shared_token_num=" << shared_token_num << ", "
                         << req->ScheduleStateToStr() << ", is_last_prefill_step=" << is_last_prefill_step;
      if (is_last_prefill_step) {
        // After last prefill step is planned, move request to decoding queue for next step planning.
        EmitEventOnce(ScheduleBackendEventType::kMoveToDecode, dp_idx, req, Status(RET_SUCCESS), events,
                      emitted_event_keys);
      }

      // The flexible cache handling could be placed prior to the split_fuse break. Try moving it after testing.
      cache_manager->UpdateFlexibleCache(req->req_id, req->GetPrefillingTokens(), shared_token_num,
                                         req->flexible_cached_copy_tasks, req->flexible_cache_len);

      req->SetCacheHitStatus(shared_token_num, is_first_prefill_step);
    }
  }

  // 同一 dp 的所有 quota 都处理完后再触发 recompute，避免跳过 round-2 large_quota fallback。
  // 若该 dp 有可调度 prefill 请求但分配全部失败，且没有运行中的请求，则保留 KV 最多的
  // Prefill（survivor），优先 recompute 其他持有 KV 的 Prefill；若仅 survivor 有 KV，则
  // self-recompute survivor 破局（仍不关 fuse），避免 free=0 时永久 wait。
  for (size_t dp_idx : dp_first_seen_order) {
    const PrefillDpAggregate& agg = agg_by_dp.at(dp_idx);
    if (!agg.has_schedulable_req || agg.has_scheduled_req) {
      continue;
    }
    const size_t schedule_state_row_index = context.GetScheduleStateRowIndex();
    const DpScheduleState& dp_state = context.GetDpScheduleState(schedule_state_row_index, dp_idx);
    DpScheduleOpsInPlan& in_plan_ops = context.GetMutableInPlanScheduleOps(schedule_state_row_index, dp_idx);
    auto& dp_batch = planning_batch.dp_batches[dp_idx];
    if (dp_batch.running_reqs.size() != 0 || !dp_state.decoding_reqs.empty() || !in_plan_ops.stop_req_ids.empty() ||
        !in_plan_ops.recompute_req_ids.empty()) {
      continue;
    }
    // Prefer keeping the Prefill with the most KV progress (survivor), and only
    // recompute another holder. Recomputing the first non-empty request in queue
    // order causes round-robin churn among partial Prefills under split-fuse.
    std::shared_ptr<InferRequest> survivor = nullptr;
    size_t survivor_blocks = 0;
    for (const auto& prefill_req : dp_state.prefilling_reqs) {
      // 同步排除 aborted 请求：避免把已被取消的请求选为 survivor。
      // release_hold 的请求资源仍被外部异步读取，不可被 recompute（含 self-recompute），也不参与选择。
      if (prefill_req == nullptr || prefill_req->IsStoppedOrAborted() || prefill_req->kv_cache_blocks.empty() ||
          prefill_req->release_hold) {
        continue;
      }
      const size_t blocks = prefill_req->kv_cache_blocks.size();
      if (survivor == nullptr || blocks > survivor_blocks ||
          (blocks == survivor_blocks && prefill_req->req_id < survivor->req_id)) {
        survivor = prefill_req;
        survivor_blocks = blocks;
      }
    }
    if (survivor == nullptr) {
      continue;
    }

    std::shared_ptr<InferRequest> recompute_candidate = nullptr;
    for (const auto& prefill_req : dp_state.prefilling_reqs) {
      // 同步排除 aborted 请求：避免把已被取消的请求选为 recompute 候选。
      if (prefill_req == nullptr || prefill_req->IsStoppedOrAborted() || prefill_req->kv_cache_blocks.empty() ||
          prefill_req->release_hold) {
        continue;
      }
      if (prefill_req->req_id == survivor->req_id) {
        continue;
      }
      recompute_candidate = prefill_req;
      break;
    }
    const bool self_recompute = (recompute_candidate == nullptr);
    if (self_recompute) {
      // Last resort: free the only KV holder so the step can make progress.
      recompute_candidate = survivor;
    }

    // Recompute only. Swapout is not supported for chunk-prefilled requests.
    KLLM_LOG_INFO << "Recompute prefilling request for blocked Prefill. req_id=" << recompute_candidate->req_id
                  << ", survivor_req_id=" << survivor->req_id
                  << ", self_recompute=" << (self_recompute ? "true" : "false")
                  << ", recompute_blocks=" << recompute_candidate->kv_cache_blocks.size()
                  << ", survivor_blocks=" << survivor_blocks << ", dp_idx=" << dp_idx
                  << ", multi_batch_id=" << context.GetCurrentMultiBatchId();
    EmitEventOnce(ScheduleBackendEventType::kRecomputeRequest, dp_idx, recompute_candidate, agg.last_failed_status,
                  events, emitted_event_keys);
    in_plan_ops.recompute_req_ids.insert(recompute_candidate->req_id);
  }
}

void ContinuousBatchingBackend::ScanAbortedPreprocessingReqs(const ScheduleContext& context,
                                                             const PlanningBatch& planning_batch,
                                                             std::vector<ScheduleBackendEvent>& events,
                                                             std::unordered_set<uint64_t>& emitted_event_keys) {
  for (size_t dp_idx = 0; dp_idx < planning_batch.dp_batches.size(); ++dp_idx) {
    const size_t schedule_state_row_index = context.GetScheduleStateRowIndex();
    const DpScheduleState& dp_state = context.GetDpScheduleState(schedule_state_row_index, dp_idx);
    DpScheduleOpsInPlan& in_plan_ops = context.GetMutableInPlanScheduleOps(schedule_state_row_index, dp_idx);
    for (const auto& req_kv : dp_state.preprocessing_reqs) {
      const std::shared_ptr<InferRequest>& req = req_kv.second;
      if (req == nullptr || req->IsStopped() || !req->aborted) {
        continue;
      }
      // pd_v2 WAITING_KVCACHE: RDMA may be in flight into this req's blocks.
      // Defer Stop until PdV2DecodeHook sees OnPrefillComplete.
      if (req->pd_v2.awaiting_prefill) {
        if (!req->pd_v2.pending_stop) {
          req->pd_v2.pending_stop = true;
          req->finish_status = Status(RET_REQUEST_TERMINATED, "client aborted while awaiting pd_v2 prefill");
          KLLM_LOG_WARNING << "client aborted while awaiting prefill, defer stop: req_id=" << req->req_id
                           << " dp_idx=" << dp_idx;
        }
        continue;
      }
      // 全局 cache Query/H2D 进行中：勿立刻 Stop/Free，等查询完成后再由 hook FailAndEnd 释放。
      if (req->awaiting_global_cache_query) {
        KLLM_LOG_WARNING << "client aborted while awaiting global cache query, defer stop: req_id=" << req->req_id
                         << " dp_idx=" << dp_idx;
        continue;
      }
      if (in_plan_ops.stop_req_ids.count(req->req_id) > 0) {
        continue;
      }
      KLLM_LOG_WARNING << "client aborted in preprocessing queue, emit stop: req_id=" << req->req_id
                       << " dp_idx=" << dp_idx;
      EmitEventOnce(ScheduleBackendEventType::kStopRequest, dp_idx, req,
                    Status(RET_REQUEST_TERMINATED, "client aborted"), events, emitted_event_keys);
      in_plan_ops.stop_req_ids.insert(req->req_id);
    }
  }
}

}  // namespace ksana_llm
