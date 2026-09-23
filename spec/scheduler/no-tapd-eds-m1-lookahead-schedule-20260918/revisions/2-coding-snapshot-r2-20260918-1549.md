## Summary Card【必读】
- 改动范围（implementation_scope）：`1-change-plan.md §B` 全部 5 点 + go_only 评审 FIX-1 回修。`RunScheduleForBatches` 的 depth 门由「一刀 return」改为「仅 `M>1` 时 return」，`FindAvailableExecutionSlot` 仅在 `depth < M` 时调用，两遍循环条件改为 `pipeline_depth_ < M || M == 1`。`NotifyNextPPMultiBatch` 在 `M<=1` 提前 return。`pipeline_depth_` 注释改为「已发射 SO 数，`M=1` 不挡组批」。FakeBackend 增 `followup_req`；白盒 E1–E4 + 多 PP 回归用例。未改 `TryBuildAndLaunchScheduleResult` 发射门、`OnEventUpdateAfterGeneration` 游标逻辑、`ProcessPrefillingQueue` inflight 跳过、executor BA、`P`/`M` 推导。
- 调用链摘要（call_chain_summary）：`AsyncSchedulerLoop` → `RunScheduleForBatches`：**仅 `M=1`** 在 depth 满时仍 `Schedule()` 进 launch 后 Reset 的同一格；`pending && TryBuild` 成功才发射，`depth >= M` 拒发。`M>1` 在 depth 满时与改动前一样直接 return（连 `PreSchedule` 都不进），避免计划停进在途 slot 后被 `OnEventUpdateAfterGeneration:1017` 的游标改写抛下。`ModelDriver::HandleSchedule` → `NotifyNextPPMultiBatch`：`M<=1` 不 `RetireChunkedReqs`，当前 8k 保持 inflight，门口无 inflight 的 prefill 占用 lookahead 槽。
- 兼容风险（compat_risks）：无新配置、无 ABI。行为变化**限于** EDS 默认路径 `M=1`：GPU 在途时会多一次 `Schedule()`/`StampOnce`，仍最多 1 份在途 SO。`M>1` 两处守卫逐条还原为改动前条件，时序等价。回退即还原下列三文件。
- 测试前置（test_prep）：gtest `event_driven_schedule_processor_test`，不需 GPU。本机 Darwin 无 nvcc / CMake `build/`，**未编译未跑测**。
- 需回源（needs_reread）：`1-change-plan.md §B`（施工清单）、`§E` E1–E4 + R1–R3、`§G`（回包后 join 续块可进已 stamp 格，本单不做）。

## Verification Handoff【必填】
- 本地自检能力：**无编译条件，未验证**。Darwin，无 nvcc / 可用 `build/`；`loguru.hpp` 由 CMake 配置时拉取，本地不存在。未编译、未跑 gtest（F4）。容器侧必须自己重新编译后再跑单测。
- 增量单测范围（unit_test_targets）：
  - `event_driven_schedule_processor_test`
- 覆盖缺口对照（change-plan §E 逐条）：
  - E1 `M=1` 组批与 GPU 重叠且不发第二份 SO → **已覆盖**（`M1LookaheadSchedulesFollowupWithoutSecondLaunch`）
  - E2 `M=1` Notify 不 Retire；`M=2` 仍 Retire → **已覆盖**（`NotifyKeepsSplitPrefillInflightWhenMaxPpIsOne` + 既有 `NotifyRetiresSplitPrefillWithoutWaitingForSampling`）
  - E3 真实 backend：门口人进 lookahead、inflight 续块不进，且 `scheduled_time_us != 0` → **已覆盖**（`LookaheadPrefillAdmitsDoorWaiterNotInflightContinuation`）
  - E4 发射门仍是 `M`，回包后才发第二份 SO → **已覆盖**（`TryBuildWaitsForGenerationBeforeSecondLaunch`）
  - R1 `RunScheduleNoEvents` 仍 `schedule_calls==1` → **已覆盖**（未改该用例预期）
  - R2 `PpOneReschedulesExistingPlanBeforeLaunch` → **已覆盖**（未改该用例预期）
  - R3 `EmptyPollingDoesNotDriftLogicalClock` / `BuildAheadCrossesLogicalIdleWithoutBucketingRequests` → **已覆盖**（未改该用例预期）
  - 【评审新增，非 §E 原条目】`M>1` depth 打满时不得往在途 slot 组批 → **已覆盖**（`MultiPpDoesNotGroupIntoInflightSlotAtMaxDepth`）
- 是否需要集成测试：**否**。waiting 分位数对照需 GPU 压测，不是 verify 门禁。verify `integration: not_run`。
- 已知不确定项：
  - **工作区未提交。** `produced_by_commit` 是 HEAD `7e46c851ea39ff2e2410c9ce577d22cc50e94095`。容器必须带工作区 diff，否则测到旧行为。**可能导致测试失败**（测到修复前：depth 满不 Schedule）。
  - 脏文件：`event_driven_schedule_processor.cpp`、`event_driven_schedule_processor.h`、`event_driven_schedule_processor_test.cpp`。
  - E3 走 `ContinuousBatchingBackend` + 测试用 `NoopCacheManager`。若 prefix/alloc 路径在该夹具下 CHECKs，**可能导致测试失败**。
  - 回包后 join 可能把刚结束的续块补进已 stamp 的格（`1-change-plan.md §G`）。本单接受。**不导致本次 unit 失败**。
  - 空跑仍靠 `!plan_created || pending` 在 pass 0 后 break；R1/R3 守回归。**若失败则是第二遍空 Schedule 次数变了**。
  - `MultiPpDoesNotGroupIntoInflightSlotAtMaxDepth` 用 `ResetProcessor(2, 2)` 让 BA 关闭（`M == P+1` 不成立），从而 `TryBuild` 走 `max_inflight_depth=1`。若该夹具下两次 `TryBuild` 的 `IsLaunchable(1)` 判定与预期不符，**可能导致测试失败**。

## 修复历史
- revision 2：针对 `4-reviews/20260918-1054-go_only.md` 的 **FIX-1 [P1]**（尚无 `3-verify-report.md`，归因来自 go_only 静态评审而非 verify）做回修。问题：revision 1 把 depth 门从 `RunScheduleForBatches` 整体移除，导致 `M>1` 在 depth 打满时也会把 lookahead 计划组进**在途** slot；而 `OnEventUpdateAfterGeneration:1017` 在别的 slot 先回包时会把 `next_execution_slot_id_` 抢走，该计划就此停在原格，其请求又因 `HasPlanningTask()` 被 `ProcessPrefillingQueue:561` 跳过，反而比改动前晚一拍发射，与 `0-clarification.md §B`「多 PP 不回退」冲突。修复：入口守卫改为 `pipeline_depth_ >= max_pp_batch_num_ && max_pp_batch_num_ > 1` 才 return，循环条件改为 `pass < 2 && (pipeline_depth_ < max_pp_batch_num_ || max_pp_batch_num_ == 1)`，两者在 `M>1` 时与改动前逐条等价，`M=1` 保持 revision 1 的新行为；新增回归用例 `MultiPpDoesNotGroupIntoInflightSlotAtMaxDepth`。未改 `:1017` 游标逻辑（属设计变更，超出 §B）。同报告 FIX-2 / FIX-3（均 P2）仍 open，未在本 revision 处理。
