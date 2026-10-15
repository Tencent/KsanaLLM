> revision 1 · 产自 /ai-go（coding 环境，darwin，无 CUDA）· 基线 `5365511839716eee2d4371f63b7be397c5e14818`，改动尚在工作区未提交

## Summary Card【必读】
- 改动范围（implementation_scope）：change-plan §B 共 11 个改动点全部完成，另有 1 处 go 阶段补充（见下）。13 个文件：
  - Phase A：`runtime/infer_request.h`（`InferRequest` 新增 `release_hold` / `release_hold_cleared` / `release_deferred` / `release_deferred_dp_idx`）；`event_driven_types.h`（`EventReleaseHoldCleared` + `EventReleaseHoldClearedInfo`）；`event_driven_schedule_processor.{h,cpp}`（`SetReleaseHoldPredicate`、`ClearReleaseHold`、`OnEventReleaseHoldCleared`、`ReleaseStoppedRequest`、`HoldReleaseIfNeeded`，`HandleStopRequest` hold 分支，`DispatchEvent` 新分支，两条发射路径调用 HoldReleaseIfNeeded）；`continuous_batching_backend.cpp`（recompute 候选跳过 `release_hold`）。
  - Phase B：`pd_v2_prefill_completion.{h,cpp}`（`Deps::on_kv_settled_fn`、`KvSettleEntry` + `SharedState::kv_settle`、`AdvanceKvSettleOn{LocalBarrier,Worker}Unlocked`、`SweepKvSettleTimeouts`，`Admit` / `OnBarrierDone` / `OnWorkerKvDone` / `OnRequestFinished` / `SweepTimeouts` 接入，修正错误注释）；`pd_v2_prefill_endpoint.{h,cpp}`（`Deps::on_kv_settled_fn` 透传）；`inference_engine.cpp`（`RegisterPdV2PrefillEndpoint` 接 `ClearReleaseHold` 并注入 predicate `!req.pd_v2.decode_topology.empty()`）。
  - 测试：`event_driven_schedule_processor_test.cpp` +17 例（fixture `EventDrivenScheduleProcessorReleaseHold`，测试注入按 req_id 判定的 predicate，不依赖 pd_v2）、`continuous_batching_test.cpp` +3 例、`pd_v2_prefill_completion_test.cpp` +5 例、`pd_v2_prefill_endpoint_test.cpp` +1 例。
  - **go 补充（plan §B 已标注，用户已确认保留）**：`continuous_batching_backend.cpp` 除 plan 列出的 decoding 扫描外，还在 prefilling 队列的 3 个 recompute 相关循环（Decode 被 block 时的 prefill 候选；Prefill 被 block 时的 survivor 与候选）排除 `release_hold`。原因：最后一个 chunk 发射后到生成结果回来前，请求仍在 `prefilling_reqs`，会被选为 recompute 受害者，`HandleRecomputeRequest` 会直接 `DestroyFinishedRequest`。
  - **go 补充 2（用户已确认）**：`HandleRecomputeRequest` 入口，`release_hold` 的请求不做 recompute，改为以失败状态（原 status 为 OK 时用 `RET_RUNTIME_FAILED`）调用 `HandleStopRequest`，由 hold 分支推迟释放。原因：`UpdateWithGenerationResult` 中 `UpdateRequestTokens` 失败（`continuous_batching_backend.cpp:228`）直接发 `kRecomputeRequest`，不经候选扫描。
- 调用链摘要（call_chain_summary）：
  - 置位：`TryBuildAndLaunch[Bucketed]ScheduleResult` → `HoldReleaseIfNeeded`（predicate 非空 && `is_last_prefill_step` && `kContext` && 未 cleared && predicate 接受；pd_v2 的 predicate 为 `decode_topology` 非空）。
  - 拦截：`ApplyBackendEventsToState` / `ProcessDelayedBackendEvents` → `HandleStopRequest`：终态 + `Notify` 照常；`release_hold` 时置 `release_deferred` 后 return（不 Destroy、不推 `stopped_req_ids`、不发 `kRequestExited`、不删 map）。
  - 信号：TENT barrier → IPC `SetPdV2BarrierDoneCallback` → `PdV2PrefillEndpoint::OnBarrierDone` → `PdV2PrefillCompletion::OnBarrierDone`（锁内推进 `kv_settle`，锁外回调）；PP worker → `SetPdV2KvDoneCallback` → `OnWorkerKvDone`；超时 → `SweepTimeouts` → `SweepKvSettleTimeouts`（ERROR 日志）。回调 → weak_ptr EDS → `ClearReleaseHold` → `event_queue_`。
  - 释放：调度线程 `DispatchEvent` → `OnEventReleaseHoldCleared` → 置 `release_hold_cleared`、清 `release_hold` → 若 `release_deferred` 则 `ReleaseStoppedRequest`（Destroy / `stopped_req_ids` / `kRequestExited` / map 删除）→ `kBlocksFreed`。
- 兼容风险（compat_risks）：无数据格式变更。开关只在 `RegisterPdV2PrefillEndpoint` 打开，非 pd_v2、Decode、V1 PD、PP worker 行为不变。Phase A 与 B 必须同 MR（只开 hold 没信号源会让 block 永久 hold）。回滚 = revert 或删 `SetReleaseHoldPredicate(...)` 一行。
- 测试前置（test_prep）：GPU 容器内 cmake 构建；首轮关注三个增量单测目标的编译 + 新增用例。
- 需回源（needs_reread）：`1-change-plan.md` §B（含 go 补充条目）、§E、§G；`0-context-snapshot.md` §D 约束清单。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：**无编译条件，未验证**。darwin 主机无 CUDA；尝试 `clang++ -fsyntax-only` 单文件检查因缺 `msgpack.hpp` 等第三方头失败。仅做了 `git clang-format`（改动行已格式化、无剩余 diff）和静态阅读。容器侧必须自行完整编译。
- 增量单测范围（unit_test_targets）：
  - `event_driven_schedule_processor_test`
  - `pd_v2_prefill_completion_test`
  - `pd_v2_prefill_endpoint_test`
  - `continuous_batching_test`（仅新增的 3 个 `ContinuousBatchingBackendKvPressureTest` 用例相关）
  - 回归：`event_driven_scheduler_test`、`pd_v2_multi_scheduler_test`、`schedule_hook_manager_test`
- 覆盖缺口对照（change-plan §E）：
  1. StopBeforeSettle → `EventDrivenScheduleProcessorReleaseHold.StopBeforeClearDefersRelease` ✅
  2. SettleBeforeStop → `ClearBeforeStopReleasesImmediately` ✅
  3. DisabledByDefault → `DisabledByDefault` ✅
  4. SkipsNonPdV2AndNonFinalChunk → `HoldOnlyFinalPrefillChunkAcceptedByPredicate` ✅（直接调 `HoldReleaseIfNeeded` 覆盖条件矩阵：predicate 拒绝 / 非末 chunk / kDecode / 接受）
  5. SettledBeforeLaunchNoHold → `ClearedBeforeLaunchNeverHolds` ✅
  6. UnknownReqIsNoop → `ClearUnknownReqIsNoop` ✅
  7. 重复 settle 只释放一次 → `RepeatedClearReleasesOnce` ✅
  8. 现有 HandleStop / HookFail / Recompute 用例 → 现有用例回归 ✅；另加 `HeldRequestIgnoredByOtherPaths`（hold 期间重复 Stop / HookFail / Recompute 不释放）
  9-13. → `PdV2PrefillKvSettleTest.{KvSettleFiresAfterAllLocalReports, KvSettleWaitsForWorkerNodes, KvSettleSurvivesAliveEraseOnFailure, KvSettleTimeoutReleases, KvSettleNotTrackedOnWorkerOrWithoutCallback}` ✅
  14. → `PdV2PrefillEndpointTest.OnKvSettledFnForwardedToCompletion` ✅
  15. 集成 → 未覆盖（需容器 + PD 双端 + 非 RDMA 慢传输，人工）
  - 补充用例（go 追加）：
    - `EventDrivenScheduleProcessorReleaseHold.BucketedLaunchHolds`：bucketed 发射路径同样置 hold。
    - `ExecutorFinishIdsWaitForClear`：hold 期间后续 ScheduleResult 的 `finish_req_ids` 不含该请求（executor 不 Free），clear 后下一轮才出现。
    - `DelayedStopThenQueuedClearReleases`：真实信号路径，inflight 时 Stop 被延迟 → `ProcessDelayedBackendEvents` 应用 → 公开 `ClearReleaseHold` 入队 → 调度线程消费后才释放。
    - `ClearsReleaseOnlyTheirOwnRequest` / `BatchedClearFiresBlocksFreedOnce`：多请求乱序 clear 互不影响；批量 clear 只发一次 `kBlocksFreed`。
    - `FailedStopAlsoDefersRelease`：abort / 失败的 Stop 同样推迟释放。
    - `RecomputeOnHeldRequestStopsAndDefersRelease` / `RecomputeWithOkStatusOnHeldRequestFails`：hold 中的请求收到 recompute（`UpdateRequestTokens` 失败直接发出，不经候选扫描）时转为失败 Stop，释放仍推迟到 clear。
    - `BackendSkipsHeldDecodeRequest`：decoding 扫描跳过 hold 请求，解除后可再调度。
    - `ContinuousBatchingBackendKvPressureTest.{DecodeBlockedSkipsHeldPrefillVictim, PrefillBlockedSkipsHeldVictim, PrefillBlockedNeverSelfRecomputesHeldSoleHolder}`（`continuous_batching_test`）：覆盖 go 补充的 3 处 recompute 跳过；每例与已有的 `DecodeBlockedSkipsPrefillKeepsSplitFuse` / `PrefillRecomputeNonSurvivor` / `PrefillSelfRecomputeSoleSurvivor` 同构，只多了 `release_hold=true`，对照即可证明跳过生效。
  - 剩余缺口：engine 接线（`RegisterPdV2PrefillEndpoint` 中的 lambda）无单测，靠评审与集成测试；completion → EDS 跨模块链路由 completion 侧回调测试 + EDS 侧 `ClearReleaseHold` 入队测试分段覆盖。
- 是否需要集成测试：是，`pending_integration_decision`（需人工触发：切非 RDMA 传输 + 压测；需人工判定：Decode 输出无乱码、Prefill 日志出现 "release hold, defer release" 与对应 "release deferred"、压测后 `free_kv_blocks` 回到初始值）。
- 已知不确定项（供容器侧失败归因参考）：
  - 可能导致编译失败：`event_driven_schedule_processor_test.cpp` 新 fixture 用 `Waiter(int, std::function<void()>)` 构造并给 `req->waiter`（`InferRequest::waiter` 是 `Request::waiter` 的引用）赋值；predicate 捕获 fixture 的 `this`，`proc_` 先于 fixture 析构。
  - 可能导致测试失败：`Launch()` 依赖 `Planning()[0]->AddRunningReq` + `TryBuild()` 在非 bucketed 路径下能成功发射（与现有 `TryBuildLaunches` 用例同构）；`PdV2PrefillHoldStopBeforeSettle` 断言 `*notified==true`，依赖 MakeReq 的 `req_group` 为空时 `InferRequest::Notify` 直接走到 `waiter->Notify()`。
  - 可能导致测试失败：`KvSettleTimeoutReleases` 依赖 200ms sweep 周期，400ms 窗口内应触发 1 次；机器很慢时可能抖动。

## 设计取舍（供 review）
- 应用户要求，EDS / InferRequest 内不出现 pd_v2：机制命名为通用 release hold，pd_v2 判定通过 `SetReleaseHoldPredicate` 由 engine 注入（见 plan §B 顶部命名修订）。pd_v2 判定本身是一行 lambda，不单独单测。
- `HandleStopRequest` 的非 hold 路径保持原代码不动（满足 context-snapshot §D「执行顺序与改动前一致」），`ReleaseStoppedRequest` 与它有约 15 行重复；未抽公共函数，因为 `Notify` 夹在 Destroy 与 `stopped_req_ids` 之间，抽取会改变顺序或需拆成两个辅助函数。
- engine 接线复用了已有的 `weak_eds`（plan 写的是新建 `weak_eds_hold`，语义相同）。
- completion 的 settle 推进在 `OnBarrierDone` / `OnWorkerKvDone` 开头单独加锁一次，然后锁外回调，再走原有 alive 逻辑；与 alive 的早退分支完全解耦，代价是多一次加锁。

## 新发现的风险（未在本单处理）
- endpoint `SubmitAsync` 失败或请求从未进入 EDS 时，`kv_settle` 条目要等 `kv_done_timeout` 才清，会打一条误导性的 ERROR "releasing KV blocks..."，事件对 EDS 是 no-op。
