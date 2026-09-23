### A. 问题分析与方案总述【必填】
- 问题分析（相对工作区 r1 实现，**不要把 r1 代码当本轮已完成**）：
  1. `RunScheduleForBatches`（`:1170`/`:1176`/`:1194`）已是 `M=1` depth 满仍 `Schedule()`、`M>1` depth 满提前 return、`FindAvailableExecutionSlot` 仅 `depth < M`。这三处仍符合新口径，本轮**保持行为**，禁止整段删回 kujoucai 的 `depth >= M` 无条件 return。
  2. 续块空拍的缺口在 `ContinuousBatchingBackend::ProcessPrefillingQueue` `:567`：`if (req->HasInflightTask() || req->pd_v2.awaiting_prefill) continue;`。kujoucai 加上后队头在途 prefill 被抠掉，lookahead 扫到后面的人。`M=1` 必须拆开：只对 `HasInflightTask` 按 `max_pp_batch_num` 分档；`pd_v2.awaiting_prefill` 仍无条件跳过。backend 构造已 `CHECK(batch_scheduler_config.max_pp_batch_num > 0)`（`:72`），不必给 `ScheduleContext` 加字段。
  3. TTFT 缺口在同文件 `UpdateWithGenerationResult` `:236` 无条件 `NotifyStep()`。中间块 `UpdateAfterInflightTaskFinished` 走 `IsSplitPrefillStep` 后 `infer_stage` 仍是 `kContext`（`infer_request.cpp:355-358`）。Batch 已在 `continuous_batching.cpp:572` 用 `infer_stage != kContext` 跳过。EDS 对齐这一行；不靠 Retire 的 `inflight_update_skip_count_`。
  4. 发射门：`TryBuildAndLaunchScheduleResult` `:1368` `IsLaunchable(max_inflight_depth)`（BA 开时 `max_depth=2`）再 `:1371` `pipeline_depth_ >= M`。`M=1` 预组续块后格子里仍 inflight：关 BA 时 `IsLaunchable(1)` 为假；开 BA 时 `IsLaunchable(2)` 为真，必须由 `depth >= M` 挡住第二份 SO。launch 后 `pending==false`，pass 1 不会再 `TryBuild`（`:1220`/`:1230`）。`OnEventGetScheduleResult` 非分桶只置 `pending=true`（`:900`），真正发射发生在之后那轮 `RunScheduleForBatches`。
  5. `NotifyNextPPMultiBatch` `M<=1` early return（`:659`）对齐 Batch `schedule_processor.cpp:67`（单格无邻可醒），**保留行为**。`M>1` 仍 Retire。不要为了 TTFT 去改 Retire。r1 注释「Retire 会让续块占 lookahead」已作废，只改注释。
- 方案总体思路：processor 分档组批留下；本轮改 backend 两处——prefill inflight 硬跳过限 `M>1`，回包 `NotifyStep` 跳过 `kContext`。不改队列顺序、不引入 `lookahead_batch_`、不改 decode 准入。测试把 r1 E3「门口人进、续块不进」翻过来，并补中间块 TTFT。

### B. 代码定位【必填】
- `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp` — `ProcessPrefillingQueue` `:567-569`。现码：

```cpp
if (req->HasInflightTask() || req->pd_v2.awaiting_prefill) {
  continue;
}
```

  改为：`pd_v2.awaiting_prefill` 仍无条件 `continue`；仅当 `batch_scheduler_config_.max_pp_batch_num > 1 && req->HasInflightTask()` 才 `continue`。禁止全局删除 inflight 判断。禁止动 `ProcessDecodingQueue` `:334-367` 的 BA 条件放行。`:561` `HasPlanningTask` 跳过保持原样（`LaunchPlanningTask` 后 planning 已空，lookahead 续块能进）。
- 同文件 `UpdateWithGenerationResult` `:236`：在 `IsRequestFinished` 的 `continue` 之后改为 `if (req->infer_stage != InferStage::kContext) { req->NotifyStep(); }`（与 `continuous_batching.cpp:572-574` 同构，可抄那两行注释）。中间块不盖 `first_token_time_us`；末块 prefill `UpdateAfter` 已切 `kDecode`，仍会盖章。
- `csrc/batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.cpp` — `RunScheduleForBatches` / `TryBuildAndLaunchScheduleResult` / `NotifyNextPPMultiBatch`：**不改控制流**。只改 `:656-658` 注释：写成「`M<=1` 无邻格可醒；续块准入靠 `M=1` 不跳过 `HasInflightTask`，不靠 Retire」。
- `csrc/batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.h` — `:206-210`：`pipeline_depth_` 注释保持「已发射未回流 SO 数，上限 `M`；`M=1` 不挡往 Reset 格再 `Schedule()`」。`kMaxPipelineDepth=2` 只给分桶 `TryBuildAndLaunchBucketedScheduleResult` `:1279` 用，本单不改分桶；把该常量挪到分桶语义旁或单独一行注释，避免看起来像默认路径上限（FIX-3 顺手）。
- `csrc/batch_scheduler/event_driven_scheduler/event_driven_schedule_processor_test.cpp` — 改 `LookaheadPrefillAdmitsDoorWaiterNotInflightContinuation`（E3）、新增 E5，见 §E。FakeBackend 无 inflight 跳过，队头语义必须用真实 `ContinuousBatchingBackend`。
- 不改：`model_driver.cpp`、`schedule_processor.cpp`（Batch）、`ProcessDecodingQueue`、executor / FastPath / `P`/`M` 推导、分桶 `RunBucketedSchedule`、`planning_workload_estimator.h`（除非 E3 断言失败再另议）。

### C. 调用链影响【必填】
- `ProcessPrefillingQueue` — 仅 `ContinuousBatchingBackend::Schedule` 调用。`M=1` 且队头 `HasInflightTask`：`EstimateRequestPlanningWorkload`（`planning_workload_estimator.h:15-22`）对 split-prefill 估 0 generated，再 `SetPlanningWorkload(GetRemainingWorkload())`；`AddRunningReq` 内 `SetPlanningTask()` 从 remaining 再扣本块。首块 launch 时 `SetPlanningTask` 已扣过，remaining 是续块。`M>1` 仍 skip，续块只在 `NotifyNextPPMultiBatch` Retire 后进邻格。
- `UpdateWithGenerationResult` — `EventDrivenScheduleProcessor::OnEventUpdateAfterGeneration` `:1052`。先填 `generated_tokens` 再进 backend。中间块 `UpdateAfter` return true 且 `infer_stage==kContext` 后不再 `NotifyStep`；decode / 末块 prefill 仍 Notify。`IsRequestFinished` 在 remaining prefill>0 时为假（`request_finish_checker.h:23`），中间块不会提前 finish。
- `RunScheduleForBatches` — `AsyncSchedulerLoop` `:845` 与 pending poll `:819`。`M=1` pass 1 组队头续块后 `pending==false` 不 `TryBuild`；回包 `--pipeline_depth_` 后下一次 `EventGetScheduleResult` 再发射。
- `TryBuildAndLaunchScheduleResult` — 发射门顺序不改。开 BA 且 `M=1` 时续块格子 `IsLaunchable(2)==true`，靠 `:1371` 拒发。
- `NotifyNextPPMultiBatch` — `ModelDriver::HandleSchedule` `:572`。`M<=1` 仍 return；既有 `NotifyRetiresSplitPrefillWithoutWaitingForSampling`（`M=2`）预期不变。
- 不改调用方：`ProcessDecodingQueue`、Batch `ScheduleProcessor::NotifyNextPPMultiBatch`。

### E. 测试要点【必填】
| # | 测试点（通过/不通过） | 类型 | 说明 |
|---|------|------|------|
| E1 | 保留 `M1LookaheadSchedulesFollowupWithoutSecondLaunch`：launch 后再 `Schedule()`，`schedule_calls` 增加、无第二份 SO、`pipeline_depth_==1` | unit | processor 分档组批仍在 |
| E2 | 保留 `NotifyKeepsSplitPrefillInflightWhenMaxPpIsOne`；`NotifyRetiresSplitPrefillWithoutWaitingForSampling`（`M=2`）仍 Retire | unit | 单格不 Retire |
| E3 | **改** `LookaheadPrefillAdmitsDoorWaiterNotInflightContinuation`：夹具保持真实 backend + FakeWB `scheduling_order={{0,4096}}` + `PipelineDepth()=1` + A 队头 inflight 中间 prefill（`MakeReq(1,6)` + `prefill_token_num=2` + `SetPlanningTask`/`LaunchPlanningTask`）+ B 在后。**翻转断言**：`IsInBatch(A)`、`!IsInBatch(B)`、`A->scheduled_time_us != 0`、`PopResult()==nullptr`。改测试名去掉 DoorWaiter 优先语义。B 被挡的原因：`NoopCacheManager::GetRequestUsableBlockNumber` 返回 0，A 进格后 `launch_block_threshold` 挡住 B——不要为了「B 不进」去改 FakeWB。若 A 因 `SetPlanningTask` CHECK 进不了，先查 remaining，不要改 estimator 范围除非断言失败。 | unit | 队头在途续块可进 lookahead |
| E4 | 保留 `TryBuildWaitsForGenerationBeforeSecondLaunch` | unit | 发射门仍是 `M` / inflight |
| E5 | **新增**：直接调 `ContinuousBatchingBackend::UpdateWithGenerationResult`（用 `proc_->schedule_context_` 带 `NoopCacheManager`）。构造对齐 `UpdateRunningRequestsSkipsNotifyStepOnSplitPrefillChunk`：`MakeReq` token=6，`prefill_token_num=2`，`SetPlanningTask`+`LaunchPlanningTask`，`IsSplitPrefillStep()`，`first_token_time_us==0`。`GenerationOutputGroup.reqs[0]={req}`。回包后 `infer_stage==kContext` 且 `first_token_time_us==0`。同测再造一条 remaining prefill=0 的 decode/末块（对齐 `UpdateRunningRequestsStampsTtftOnDecodeStep`：`generated_tokens={11}`），回包后 `first_token_time_us != 0`。不要走 FakeBackend 的空 `UpdateWithGenerationResult`。 | unit | 中间 8k 不盖 TTFT |
| R1 | `RunScheduleNoEvents` 仍 `schedule_calls==1` | unit | 空队列不无故第二遍 |
| R2 | `PpOneReschedulesExistingPlanBeforeLaunch` 预期不变 | unit | 发射前 join |
| R3 | `EmptyPollingDoesNotDriftLogicalClock` / `BuildAheadCrossesLogicalIdleWithoutBucketingRequests` 预期不变 | unit | 多 PP+BA |
| R4 | 保留 `MultiPpDoesNotGroupIntoInflightSlotAtMaxDepth` | unit | `M>1` depth 满不往在途格组 |
| R5 | **新增**：E3 同夹具但 `ResetProcessor(2)`（或 `cfg.max_pp_batch_num=2` 的真实 backend）且 `PipelineDepth()` 未打满：planning **不含 A、含 B**（`M>1` 仍硬跳过 inflight）。 | unit | 禁止全局删 inflight skip |

### G. 风险待办【必填】
- `M=1` 且 **开 BA**：`IsLaunchable(2)` 在续块仍 inflight 时为真。pass 1 因 `pending==false` 通常不 `TryBuild`；`EventGetScheduleResult` 再置 pending 后只能靠 `pipeline_depth_ >= M` 拒发。禁止拆该发射门。本单不加「格子含 prefill inflight 时强制 `max_depth=1`」，除非 E1/E4 在 `EnablePpOneBuildAhead` 夹具下失败。
- 回包后同轮 `RunScheduleForBatches` 会 join。此时 A 已 `ResetInflightTask`，预算若有空，队里下一个人可能挤进已 stamp 的格。原 EDS 如此，本单不另加门。
- `AddRunningReq`→`SetPlanningTask` 要求 `remaining.prefill_token_num >= planning.prefill_token_num`。E3 的 A 若 CHECK，说明 remaining 没在首块 launch 时扣干净，先修夹具不要改 estimator。
- 分桶路径 `kMaxPipelineDepth` 与默认路径 `M` 门独立；本单不改分桶。
- 现场空拍/TTFT 分位数仍 `[待定]`；单测不钉数值。

### Env 执行环境提示【必填】
- 编码环境语法/类型自检：**能**（改 cpp/h + gtest）。本机 Darwin 无 nvcc / 无可用 `build/` 则 **不能**声称已编译或已跑 gtest（F4）。
- 单测不需 GPU。TTFT/空拍的 access log 对照不是 `ai-verify` 门禁。
- 增量单测目标：`event_driven_schedule_processor_test`（E1–E5 + R1–R5）。
- 是否预判需要集成测试：**否**。多 PP+BA 由 R2/R3/R4/R5 守。
