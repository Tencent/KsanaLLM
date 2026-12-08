/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * 事件驱动调度器：参考 ContinuousBatchingStrategy 的 ProcessDecodingQueue / ProcessPrefillingQueue
 * 实现的 ScheduleBackendInterface，仅处理 decoding_reqs 与 prefilling_reqs，调度结果暂存于 DpBatch.running_reqs，
 * 当某 batch idx 下所有 DpBatch 的 running_reqs 均 Launchable 时再写入 schedule_output->running_reqs。
 * ==============================================================================*/
#pragma once

#include <atomic>
#include <optional>
#include <unordered_set>

#include "batch_scheduler/event_driven_scheduler/event_driven_state.h"
#include "batch_scheduler/event_driven_scheduler/schedule_backend_interface.h"
#include "runtime/speculative/common/spec_scheduling_info.h"

namespace ksana_llm {

class ContinuousBatchingBackend : public ScheduleBackendInterface {
 public:
  explicit ContinuousBatchingBackend(const BatchSchedulerConfig& batch_scheduler_config,
                                     const RuntimeConfig& runtime_config);
  ~ContinuousBatchingBackend() override = default;
  void Schedule(const ScheduleContext& context, std::vector<std::shared_ptr<PlanningBatch>>& planning_batches,
                std::vector<ScheduleBackendEvent>& events) override;
  void UpdateWithGenerationResult(size_t multi_batch_id, const GenerationOutputGroup& generation_output,
                                  const ScheduleContext& context, std::vector<ScheduleBackendEvent>& events) override;
  void Stop() override;

 private:
  // Collects DPs whose Decode candidates could not be scheduled this step (batch
  // step_sched_finish style). Prefill for those DPs is skipped in the same Schedule().
  void ProcessDecodingQueue(const ScheduleContext& context, PlanningBatch& planning_batch,
                            std::unordered_set<size_t>& blocked_prefill_dps, std::vector<ScheduleBackendEvent>& events,
                            std::unordered_set<uint64_t>& emitted_event_keys);
  void ProcessPrefillingQueue(const ScheduleContext& context, PlanningBatch& planning_batch,
                              const std::unordered_set<size_t>& blocked_prefill_dps,
                              std::vector<ScheduleBackendEvent>& events,
                              std::unordered_set<uint64_t>& emitted_event_keys);

  // prefill_decode_interval：admit 过 prefill 的 step 之后，接下来 interval 个 step 只调度 decode。
  // 窗口以 ScheduleContext::GetScheduleStep() 计数；同一 step 可能多次进入 Schedule()，不按调用次数计。
  // interval_blocked_dps 为本函数独立产出的拦截集合（不读取 ProcessDecodingQueue 的集合）。
  void BlockPrefillInDecodeInterval(const ScheduleContext& context, const PlanningBatch& planning_batch,
                                    std::unordered_set<size_t>& interval_blocked_dps);
  // 只有 interval_held == false（本 step 没有任何 DP 被窗口拦截）时才重新武装窗口。
  void ArmPrefillDecodeInterval(const ScheduleContext& context, const PlanningBatch& planning_batch,
                                bool interval_held);

  // pd_v2 下，preprocessing_reqs 可能包含正在等待对端 PrefillComplete 的请求。
  // 这类请求被客户端取消时，只标记 pending_stop，不立即发 kStopRequest，避免 RDMA 尚未完成时释放 KV。
  // PdV2DecodeHook 收到 OnPrefillComplete 后再统一 FailAndEnd。
  // 同样，awaiting_global_cache_query 时 defer stop，等 GlobalCacheQueryHook 查询完成后再 FailAndEnd。
  void ScanAbortedPreprocessingReqs(const ScheduleContext& context, const PlanningBatch& planning_batch,
                                    std::vector<ScheduleBackendEvent>& events,
                                    std::unordered_set<uint64_t>& emitted_event_keys);

  // Aggregate speculative scheduling info from all sources.
  // In Step 1, constructs from BatchSchedulerConfig + RuntimeConfig.
  SpecSchedulingInfo GetAggregatedSchedulingInfo() const;

 private:
  RuntimeConfig runtime_config_;
  const SpecSchedulingInfo scheduling_info_;
  std::atomic<bool> stopped_{false};
  // 最近一次 admit 了 prefill 的 schedule step；为空表示当前不处于 prefill_decode_interval 窗口内。
  std::optional<size_t> last_prefill_schedule_step_;
};

}  // namespace ksana_llm
