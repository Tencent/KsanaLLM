> revision 2（`/ai-design --redo`，complexity L→XL）：方案与 r1 一致（用户已认可）；修正非 bucketed 路径的置位点描述；§B 增加 XL 施工顺序与检查点。r1 归档于 `revisions/1-change-plan-r1-20261008-1729.md`。

### A. 问题分析与方案总述【必填】

- 问题分析（基于基线 `5365511839716eee2d4371f63b7be397c5e14818` 的代码调研）：
  - **释放点只有一个，且不等 KV 发送**。Prefill 侧 pd_v2 请求只走 EDS（`InferenceEngine::BootstrapPdV2Connector` → `RegisterPdV2PrefillEndpoint` 接收的是 `EventDrivenScheduleProcessor`）。请求出完首 token 后，`ApplyBackendEventsToState` / `ProcessDelayedBackendEvents` 只等 `HasInflightTask()==false`（forward 这一步结束）就调用 `HandleStopRequest`（`event_driven_schedule_processor.cpp:48-181`）。它一次性做完以下几件事：`DestroyFinishedRequest`（:160-166）、`kv_cache_blocks.clear()`、`req->Notify()`、`stopped_req_ids.push_back`（:171）、`kRequestExited`、从 `req_id_to_req_ptr` / `req_to_batch_idx` 删除。
  - **释放影响的不只是 FA block**。`stopped_req_ids` 会经 `TryBuildAndLaunch*ScheduleResult`（:1296 / :1385）变成 `finish_req_ids` 下发给所有节点。executor 收到后在 `InflightResourceManager::ProcessScheduleOutput`（`inflight_resource.cpp:96`）里 `Free` 掉 compressor slot 等请求级资源，而 dispatcher 的 c128 / c4 / c4-indexer 写入正是以这些 slot 为源地址（`pd_v2_kv_dispatcher.cpp:436-501`）。所以必须**连同 `stopped_req_ids` 下发一起推迟**，只推迟 `DestroyFinishedRequest` 不够。
  - **PP 下只有 entry 节点在调度**。EDS 只在 `!IsDistributedWorker()` 时创建（`inference_engine.cpp:487-492`），worker 节点的 block 释放也依赖 entry 下发的 `finish_req_ids`。因此放行条件是「entry 本地 barrier 收齐，且所有 PP worker 节点的 KV-done 都到达」，与 `PdV2PrefillCompletion` 的 `barrier_done` 口径一致（`MaybeMarkNodeDone` + `OnWorkerKvDone`）。
  - **`PdV2PrefillCompletion::alive` 不能当释放信号源**。以下三处都会在 barrier 真正到达之前删掉 alive 条目，之后迟到的 barrier 会落进 "not in alive" 分支被丢弃，所以挂在 alive 上的释放信号可能永远等不到：
    - `OnRequestFinished` 失败分支强制设 `barrier_done=true` 并调用 `TryCompleteUnlocked`（`pd_v2_prefill_completion.cpp:350-357`）；
    - `SweepTimeouts` 强制完成（:229-233）；
    - `OnBarrierDone` 的 entry 分支在 alive 不存在时直接返回（:99-103）。
  - `pd_v2_prefill_completion.h:38-41` 的注释「barrier gate 在 forward 末层即上报，必早于 tokens_ready」不成立：barrier 要等 TENT 轮询到 COMPLETED 才上报。
- 方案总体思路：
  1. **请求状态（InferRequest）**：在 `PdV2RequestContext` 上新增 Prefill 侧状态，照搬 Decode 侧 `awaiting_prefill` / `pending_stop` 的写法。
     - `kv_send_inflight`：在 EDS **发射**最后一个 prefill chunk 时（`LaunchPlanningTask` 所在的两个循环里）置位。发射之后 dispatcher 才可能提交 RDMA，所以不存在 Stop 抢在置位之前的窗口。
     - `kv_send_settled`：粘性标记，表示 settle 信号已到。用来防止 settle 先于发射到达时（例如 overall 超时）误加一个永远放不掉的 hold。
     - `release_pending` + `release_dp_idx`：Stop 到达时如果仍在 inflight，就记下来稍后释放。
  2. **调度器（EDS）**：`HandleStopRequest` 拆成「终态部分」（Stop / finished / finish_status / metrics / Notify，照常立即执行）和「释放部分」（`ReleaseStoppedRequest`）。hold 生效时只执行终态部分并设 `release_pending`。新增事件 `EventPdV2KvSendDone`：在调度线程上清掉 `kv_send_inflight`，如果 `release_pending` 已置位，就执行 `ReleaseStoppedRequest`。只有 `SetPdV2PrefillKvHold(true)` 时才启用 hold，由 engine 在 Prefill 角色接线时打开，非 pd_v2 和 Decode 都不受影响。
  3. **信号源（PdV2PrefillCompletion）**：新增独立于 `alive` 的 `kv_settle` 表，只在 entry 上启用（需要 `on_kv_settled_fn`）。`Admit` 时登记；`OnBarrierDone` 累加本地上报，`OnWorkerKvDone` 按 node_rank 去重累加；本地收齐且所有节点到齐后删除条目，并**在锁外**调用 `on_kv_settled_fn(req_id)` 一次。`OnRequestFinished` 为它启动 kv-done 计时，`SweepTimeouts` 超时后也放行（打 ERROR 日志，防止 block 永久泄漏）。
  4. **接线（engine）**：`RegisterPdV2PrefillEndpoint` 把 `on_kv_settled_fn` 接到 `EventDrivenScheduleProcessor::NotifyPdV2KvSendDone`（用 weak_ptr，只投递事件），并调用 `SetPdV2PrefillKvHold(true)`。
  - 取舍：
    - 不在调度器里另建跟踪表（如 `GlobalCachePutTracker` 那样），这是 clarify 已对齐的约束。
    - 不在 IPC 线程直接释放：cache manager 只能在调度线程上改，`GlobalCachePutTracker` 的线程模型注释也是这么要求的。
    - 不复用 `alive` 生命周期，原因见上面的问题分析。
    - 超时后放行而不是永久 hold：超时意味着 barrier 丢失或传输超过 `kv_done_timeout`，此时请求已经以 kFailed 收尾，Prefill 源 block 被复用只会污染已失败请求在 Decode 侧的目标（这是 clarify 范围外的 Decode 侧问题）。永久 hold 则会耗尽 block 池。

### B. 代码定位【必填】

> **[go 阶段命名修订，用户要求 2026-10-08]** EDS / InferRequest 不出现 pd_v2 字样，机制改为通用的 release hold，下文旧名按此对照：
> - `PdV2RequestContext::{kv_send_inflight, kv_send_settled, release_pending, release_dp_idx}` → `InferRequest::{release_hold, release_hold_cleared, release_deferred, release_deferred_dp_idx}`（移出 `pd_v2` 子结构）
> - `EventPdV2KvSendDone` / `EventPdV2KvSendDoneInfo` → `EventReleaseHoldCleared` / `EventReleaseHoldClearedInfo`
> - `SetPdV2PrefillKvHold(bool)` → `SetReleaseHoldPredicate(std::function<bool(const InferRequest&)>)`，空 predicate 即关闭
> - `NotifyPdV2KvSendDone` → `ClearReleaseHold`；`MarkPdV2KvSendInflight` → `HoldReleaseIfNeeded`；`OnEventPdV2KvSendDone` → `OnEventReleaseHoldCleared`
> - `HoldReleaseIfNeeded` 只保留通用条件（predicate 非空 && `is_last_prefill_step` && `kContext` && 未 cleared && predicate 接受）；"是否 pd_v2 请求"（`!decode_topology.empty()`）移到 `RegisterPdV2PrefillEndpoint` 注入的 predicate 里
> - pd_v2 层（`PdV2PrefillCompletion` / `PdV2PrefillEndpoint` 的 `on_kv_settled_fn`、`kv_settle`）不变

施工顺序与检查点（XL，7 个模块，单 MR 内分步提交）：

1. Phase A 数据结构（`infer_request.h`、`event_driven_types.h`）→ 检查点：头文件无新依赖，`SchedEventType2Str` 覆盖新枚举。
2. Phase A 调度器（`event_driven_schedule_processor.{h,cpp}`、`continuous_batching_backend.cpp`）+ §E 第 1-8 条单测 → 检查点：不调用 `SetPdV2PrefillKvHold` 时现有用例零改动通过。
3. Phase B 信号源（`pd_v2_prefill_completion.{h,cpp}`）+ §E 第 9-13 条 → 检查点：`on_kv_settled_fn` 为空时 alive 行为与改前一致。
4. Phase B 透传与接线（`pd_v2_prefill_endpoint.{h,cpp}`、`inference_engine.cpp`）+ §E 第 14 条 → 检查点：`SetPdV2PrefillKvHold(true)` 与 `on_kv_settled_fn` 赋值在同一函数内相邻出现。

**Phase A：请求状态 + 调度器 hold（不依赖 Phase B，可单独编译和单测）**

- `csrc/runtime/infer_request.h` — `PdV2RequestContext` 新增 Prefill 侧字段，注释写清含义、置位点和清零点 — 涉及：
  ```cpp
  bool kv_send_inflight = false;   // Prefill: 最后一个 chunk 已发射，本地 KV 是 RDMA 源，settle 前不得释放
  bool kv_send_settled = false;    // Prefill: settle 信号已到（粘性），之后不再加 hold
  bool release_pending = false;    // Prefill: Stop 已生效但释放被推迟
  size_t release_dp_idx = 0;
  ```
- `csrc/batch_scheduler/event_driven_scheduler/event_driven_types.h` — `SchedEventType` 新增 `EventPdV2KvSendDone`，`SchedEventType2Str` 补对应 case；新增 payload：
  ```cpp
  struct EventPdV2KvSendDoneInfo : public SchedEventInfoBase {
    std::vector<int64_t> req_ids;
    SchedEventType GetType() const override { return SchedEventType::EventPdV2KvSendDone; }
  };
  ```
- `csrc/batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.h` — 新增：
  - public：`void SetPdV2PrefillKvHold(bool enabled) { pd_v2_prefill_kv_hold_ = enabled; }`
  - public：`void NotifyPdV2KvSendDone(int64_t req_id);`（线程安全，只 `event_queue_.Put`）
  - private：`void OnEventPdV2KvSendDone(const std::shared_ptr<EventPdV2KvSendDoneInfo>& info);`
  - private：`void ReleaseStoppedRequest(const std::shared_ptr<InferRequest>& req, size_t dp_idx);`
  - private：`void MarkPdV2KvSendInflight(const std::shared_ptr<InferRequest>& req);`
  - 成员：`bool pd_v2_prefill_kv_hold_ = false;`
- `csrc/batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.cpp`：
  - `HandleStopRequest`（:48）：终态部分（:55-158，Stop / finished / finish_status / StampOnce / metrics）不动。在 :160 前加分支：
    ```cpp
    if (req->pd_v2.kv_send_inflight) {
      req->pd_v2.release_pending = true;
      req->pd_v2.release_dp_idx = dp_idx;
      req->Notify();
      KLLM_LOG_SCHEDULER << "HandleStopRequest: pd_v2 prefill KV send in flight, defer release req_id=" << req->req_id;
      return;
    }
    ```
    非 hold 路径保持原顺序：Destroy / clear → `Notify()` → `ReleaseStoppedRequest` 的剩余部分。实现上可以把 :160-180 中除 `Notify` 以外的部分抽成 `ReleaseStoppedRequest`，并让原路径的执行顺序保持等价（`Notify` 与释放的先后对非 hold 路径不能改变）。
  - `ReleaseStoppedRequest`：按 `LookupScheduleStateRowIndex(req_id)` 定位 `dp_state`，依次执行：`DeferDestructionIfNeeded` / `DestroyFinishedRequest` → `kv_cache_blocks.clear()` → `stopped_req_ids.push_back` → `kRequestExited` → 从 `req_id_to_req_ptr` / `req_to_batch_idx` 删除。函数开头先把 `req_id` 存到局部变量，因为删除 map 后 `req` 引用可能失效（与 `HandleHookFailAndEnd` :202 的写法一致）。
  - `MarkPdV2KvSendInflight`：条件是 `pd_v2_prefill_kv_hold_ && !req->pd_v2.decode_topology.empty() && req->is_last_prefill_step && req->infer_stage == InferStage::kContext && !req->pd_v2.kv_send_settled`，满足则置 `kv_send_inflight = true`。在 `TryBuildAndLaunchBucketedScheduleResult` 的 `LaunchPlanningTask` 循环（:1310-1313）和 `TryBuildAndLaunchScheduleResult` 写 `generation_output_group.reqs` 的循环（:1395-1405；该路径不调 `LaunchPlanningTask`，发射点是随后的 `LaunchScheduleOutput` :1406）里，对每个 req 调用一次。两处都在 `result_queue_.Put` 之前，早于 executor 执行与 dispatcher 提交。
  - `DispatchEvent`（:859）新增 `EventPdV2KvSendDone` 分支。
  - `OnEventPdV2KvSendDone`：对每个 req_id 查 `req_id_to_req_ptr`，查不到就打 DEBUG 日志后跳过（已释放、从未 hold，或非本节点的请求）。查到则置 `kv_send_settled = true`、`kv_send_inflight = false`；如果 `release_pending`，就清掉它并调用 `ReleaseStoppedRequest(req, release_dp_idx)`。只要释放过任何一个请求，最后发一次 `HookEvent(kBlocksFreed)`。
- `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp` — 抢占候选防御：在 decoding 扫描 `if (req->pd_v2.awaiting_prefill) continue;`（:354）旁边加 `if (req->pd_v2.kv_send_inflight) continue;`，防止对 KV 正在发送的请求做 recompute（recompute 同样会调用 `DestroyFinishedRequest`，见 :279）。
  - [go 补充，用户已确认 2026-10-08] 同一防御补到 prefilling 队列的两处 recompute 候选扫描：最后一个 chunk 发射后、生成结果回来前，请求仍在 `prefilling_reqs` 里。① Decode 被 block 时的 prefill 候选循环（`ProcessDecodingQueue` 尾部，`IsStoppedOrAborted` 判断之后）；② Prefill 被 block 时的 survivor 选择与 recompute 候选两个循环（`ProcessPrefillingQueue` 尾部），排除后也不会被 self-recompute。
  - [go 补充 2，用户已确认 2026-10-08] `EventDrivenScheduleProcessor::HandleRecomputeRequest` 入口（`IsStoppedOrAborted` 判断之后）：`release_hold` 的请求改为以失败状态调用 `HandleStopRequest`，释放由 hold 分支推迟。覆盖 `UpdateRequestTokens` 失败直接发 `kRecomputeRequest`、不经候选扫描的路径。

**Phase B：信号源 + 接线（依赖 Phase A 的 `NotifyPdV2KvSendDone`）**

- `csrc/endpoints/pd_v2/pd_v2_prefill_completion.h`：
  - `Deps` 新增 `std::function<void(uint64_t req_id)> on_kv_settled_fn = {};`，注释写明只在 entry 上生效、会在任意内部线程调用、实现方不能阻塞。
  - `SharedState` 新增 `std::unordered_map<uint64_t, KvSettleEntry> kv_settle;`。`KvSettleEntry` 包含：`expected_local` / `received_local` / `expected_nodes` / `std::set<uint32_t> reported_nodes` / `admit_time` / `deadline_started` / `deadline_time`。
  - 改正 :38-41 的释放时机注释：Request 的释放仍取两个 gate 中较晚的那个；KV block 的释放由 `kv_settle` 经 `on_kv_settled_fn` 交给调度器。
- `csrc/endpoints/pd_v2/pd_v2_prefill_completion.cpp`：
  - `Admit`（:42）：如果 `deps_.is_entry && deps_.on_kv_settled_fn`，就以 `expected_node_reports` / `expected_local_barrier_reports` 登记 `kv_settle[req_id]`（0 视为 1，与 alive 口径一致）。
  - `OnBarrierDone`（:69）：entry 上**在查 alive 之前**更新 `kv_settle`：`++received_local`；本地收齐后 `reported_nodes.insert(0)`；所有节点到齐后删除条目并记下需要回调。锁外调用 `on_kv_settled_fn`。alive 的原有逻辑不变。
  - `OnWorkerKvDone`（:137）：同样在查 alive 之前更新 `kv_settle`。node_rank 越界或重复都忽略，规则与 alive 一致。
  - `OnRequestFinished`（:329）：如果存在 `kv_settle[req_id]` 且尚未启动计时，就启动 kv-done 计时（`deadline_time = now`）。
  - `SweepTimeouts`（:175）：额外扫描 `kv_settle`。超时判定与 alive 相同：已启动计时的用 `kv_done_timeout`，否则用 `overall_timeout`。超时的条目删除后在锁外回调，并打 ERROR 日志，带上 local / node 收齐情况和 "releasing KV blocks while transfer may still be in flight"。
- `csrc/endpoints/pd_v2/pd_v2_prefill_endpoint.h` / `.cpp` — `Deps` 新增 `std::function<void(uint64_t)> on_kv_settled_fn`，在构造函数（:47-53）里透传到 `completion_deps`。
- `csrc/engine/inference_engine.cpp` — `RegisterPdV2PrefillEndpoint`（:1258）：
  ```cpp
  std::weak_ptr<EventDrivenScheduleProcessor> weak_eds_hold = schedule_processor;
  endpoint_deps.on_kv_settled_fn = [weak_eds_hold](uint64_t req_id) {
    if (auto eds = weak_eds_hold.lock()) eds->NotifyPdV2KvSendDone(static_cast<int64_t>(req_id));
  };
  schedule_processor->SetPdV2PrefillKvHold(true);
  ```
  `SyncPdV2PrefillWorker`（:1210-1256，worker 节点，`is_entry=false`）**不改**：worker 不调度，它的 block 由 entry 的 `finish_req_ids` 统一释放。

### C. 调用链影响【必填】

- `EventDrivenScheduleProcessor::HandleStopRequest` — 调用方：`ApplyBackendEventsToState`（`event_driven_schedule_processor.cpp:473`）、`ProcessDelayedBackendEvents`（:508）；单测 `event_driven_schedule_processor_test.cpp:325` 的 `HandleStop`。只有 `kv_send_inflight=true` 时行为才变，而这个标记只会在 `pd_v2_prefill_kv_hold_` 开启时被置位。
- `IsStopped()` 在 hold 期间为 true，以下路径会照常跳过这个请求，不会重复处理：重复的 Stop（:55）、`HandleHookFailAndEnd`（:190）、`HandleRecomputeRequest`（:247 `IsStoppedOrAborted`）、`ContinuousBatchingBackend` 的 decoding 扫描（:333）。
- `stopped_req_ids` / `finish_req_ids` — 消费方：`ExecutorRuntime::UpdateCachedRequests`（`executor_runtime.cpp:160`）、`InflightResourceManager::ProcessScheduleOutput`（`inflight_resource.cpp:96`）、`model_runner_build_ahead.cpp:202`、`ModelDriver`（`model_driver.cpp:420`）、`sampler.cpp:73`。延迟下发后，这些资源在 executor 上多保留一段时间，语义仍然等价于「请求已结束」。
- `PdV2PrefillCompletion::Deps` / `PdV2PrefillEndpoint::Deps` 新增字段带默认值。现有构造方 `SyncPdV2PrefillWorker`（`inference_engine.cpp:1226`）、`pd_v2_prefill_completion_test.cpp`、`pd_v2_prefill_endpoint_test.cpp`、`pd_v2_multi_scheduler_test_helper.cpp` 不需要修改；不设置这个字段时行为不变。
- `pd_v2_multi_scheduler_test_helper.cpp`：prefill 侧 EDS 没有调用 `SetPdV2PrefillKvHold`（:777 只对 decode 调了 `SetPdV2DecodeMode`），所以 hold 不会生效，模拟链路不受影响。
- `GetLocalLoad` / snapshot `free_kv_blocks`（`inference_engine.cpp:1305-1311`）：hold 期间 block 仍算作已占用，向 Decode 报告的空闲 block 会如实偏少，这是预期行为。

### E. 测试要点【必填】

单元测试，`event_driven_schedule_processor_test`（white-box，复用 `cache_->destroyed`）：
1. `PdV2PrefillHoldStopBeforeSettle`：开启 hold，请求是 pd_v2 最后一个 chunk 且 `kv_send_inflight=true`，调用 `HandleStop`。断言：`destroyed` 为空；`finished=true`；`Notify` 已触发；`stopped_req_ids` 不含该 id；`req_id_to_req_ptr` 仍含该 id。再分发 `EventPdV2KvSendDone{id}`，断言：`destroyed=={id}`；`stopped_req_ids` 含该 id；map 中已删除；`kBlocksFreed` 和 `kRequestExited` 各触发 1 次。
2. `PdV2PrefillHoldSettleBeforeStop`：先分发 settle 事件，再 `HandleStop`。断言 `HandleStop` 之后 `destroyed=={id}`，立即释放。
3. `PdV2PrefillHoldDisabledByDefault`：不调用 `SetPdV2PrefillKvHold`，同一个请求走 launch → stop，`destroyed` 立即包含该 id。
4. `PdV2PrefillHoldSkipsNonPdV2AndNonFinalChunk`：对 `decode_topology.empty()` 的请求，以及 `is_last_prefill_step=false` 的请求，发射后 `kv_send_inflight` 都是 false。
5. `PdV2PrefillHoldSettledBeforeLaunchNoHold`：先投递 settle（请求还在队列中），再发射。断言 `kv_send_inflight=false`，Stop 后立即释放。
6. `PdV2KvSendDoneUnknownReqIsNoop`：对未知 req_id 投递事件，不崩溃，`destroyed` 为空。
7. 重复投递 settle 事件只释放一次：`destroyed.size()==1`，没有重复删除导致的 throw。
8. 现有 `HandleStopRequest*`、`HandleHookFailAndEnd*`、`HandleRecompute*` 用例全部通过。

单元测试，`pd_v2_prefill_completion_test`：
9. `KvSettleFiresAfterAllLocalReports`：entry、expected_local=2、pp=1。第 1 次 `OnBarrierDone` 后回调 0 次，第 2 次后回调正好 1 次，参数是该 req_id。
10. `KvSettleWaitsForWorkerNodes`：pp=2。本地收齐后回调 0 次；`OnWorkerKvDone(node=1)` 之后回调 1 次。重复的 node=1 和越界的 node=5 都不会再触发回调。
11. `KvSettleSurvivesAliveEraseOnFailure`：先让 `request->finish_status` 非 OK 并触发 waiter（alive 被删除），再收齐 barrier。断言回调仍然正好 1 次。
12. `KvSettleTimeoutReleases`：`kv_done_timeout=50ms`，OnRequestFinished 之后不上报 barrier。约 300ms 内回调 1 次。
13. `KvSettleNotTrackedOnWorkerOrWithoutCallback`：`is_entry=false` 或 `on_kv_settled_fn` 为空时，收齐 barrier 也不回调，而且 alive 原有行为（现有用例）不变。

单元测试，`pd_v2_prefill_endpoint_test`：
14. `on_kv_settled_fn` 透传：endpoint 收到 `OnBarrierDone` 收齐后回调 1 次。

集成测试（容器，需人工判定）：
15. 单机 PD（DeepSeek-V2-Lite），把 TENT 切到非 RDMA（慢速）传输，压测并发长 prompt：Decode 输出与非 PD 基线一致，没有乱码；Prefill 日志能看到 "defer release" 和对应的 settle 释放；`free_kv_blocks` 在压测结束后回到初始值（没有泄漏）。

单元测试，overall_timeout 粘性（`pd_v2_prefill_completion_test` 驱动超时，`event_driven_schedule_processor_test` 断言发射）：
16. `OverallTimeoutBeforeLaunchClearsHoldSticky`：请求入队（Admit）后不发射，`deadline_started` 保持 false。把 `overall_timeout` 调到先于发射到期，触发 `SweepKvSettleTimeouts`，清信号经 `ClearReleaseHold` 落到该请求后再发射。断言 `release_hold == false`（`release_hold_cleared` 已粘上）。与第 5 条的差别是清信号来自 overall_timeout，不是测试里直接投递 settle；与第 12 条的差别是请求尚未 compute 完。当前实现超时不回调，回调接上之前先断言 `on_kv_settled_fn` 未被调用且发射后 `release_hold == true`；一旦按 §B 把超时接上回调且未做 §G 的来源区分，期望改为 `release_hold == false`。

### F. 灰度回滚【真实无变更时整节删除】

- 开关：hold 只在 `RegisterPdV2PrefillEndpoint` 调用 `SetPdV2PrefillKvHold(true)` 后才生效。本次不新增对外配置项。回滚方式是 revert 本 MR，或者删掉这一行调用：调度器会退回立即释放，信号源的回调变成无人处理的空事件。
- Phase A 和 Phase B 必须在同一个 MR 里合入。只合 Phase A（打开开关但没有信号源）会让 block 永久 hold。

### G. 风险待办【必填，可为空】

- **超时放行的残余窗口**：慢速传输超过 `kv_done_timeout`（默认 30s）时，`SweepTimeouts` 会放行，block 被复用时 RDMA 可能还在读。此时请求已经以 kFailed 收尾，影响只落在 Decode 侧那个已失败请求的目标 block 上，与 clarify 范围外第 2 项（Decode 收到 kFailed 后立即复用 block）同源。后续单：[fix: pd_v2 Decode 收到 kFailed 后立即复用目标 block，RDMA 可能仍在写入](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059139031444)。ERROR 日志要带上收齐情况，方便统计这个窗口出现的频率。
- **overall_timeout 提前 settle 导致 `release_hold_cleared` 粘性关闭 hold**：`release_hold_cleared` 一旦置位，`HoldReleaseIfNeeded` 就不再置 `release_hold`（粘性是为了防止 settle 先于发射留下一个永远放不掉的 hold）。`SweepKvSettleTimeouts` 在 `deadline_started == false`（请求尚未 compute 完）时用 `overall_timeout` 判定，生产值由 `RegisterPdV2PrefillEndpoint` 注入为 `waiting_timeout_in_ms`。方案把这条超时和 barrier 收齐接成同一条 `on_kv_settled_fn` → `ClearReleaseHold`。请求还在队列里、KV 传输还没开始时若先被判 overall 超时，清信号会把粘性标记提前打上；之后即使正常发射并开始传输，也不会再加 hold，源 block 在传输完成前被释放。时机与上一条不同：上一条是 hold 已经生效之后由 `kv_done_timeout` 放行，本条是 hold 生效之前就把它关掉。处置与 context snapshot §B 同一条，本单不改行为：只对已发射的请求采纳 clear（`release_hold` 已经为 true 时才置 `release_hold_cleared`，发射前的 clear 丢弃）。也可改为清信号区分来源，overall 超时不走 `ClearReleaseHold`。当前 `SweepKvSettleTimeouts` 只打 ERROR、不回调（日志 "retaining source resources until all transfer barriers settle"），副作用尚未落地；§B 仍写超时后回调放行，把超时接回回调时必须带上上述区分。
- **barrier 失败或超时提前上报**（clarify 范围外第 1 项）：`PdV2KvBarrier::ProcessOne` 在 `per_req_timeout` 到期时把 entry 标 failed，等 inflight batch 清空后以 `kFailed` 上报；`PollBatchStatus` 返回 failed 的 batch 会立刻摘除。若此时 RDMA 仍在读，settle 随之放行。触发条件是 TENT 报 FAILED，或者 barrier 自身的 `per_req_timeout` 到期。本单不修。后续单：[fix: pd_v2 KvBarrier 在 any_failed / per_req_timeout 路径以 kFailed 放行时传输可能仍在进行](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059139031442)。
- **dispatcher 静默跳过某个 rank 的 plan**（例如 `pd_v2_kv_dispatcher.cpp:270-273` 的 `block_ptrs` 长度不足会直接 `continue`）：这时那个 rank 不会 `WaitAndNotify`，settle 只能等超时放行，hold 时长等于 `kv_done_timeout`，期间这批 block 不可用。这和 ai_docs 9.1 §6.4 是同一类问题，本单只记录，不修。
- **settle 表的残留**：overall_timeout 是 `max()`（例如单测默认值）且请求从未触发 waiter 时，`kv_settle` 条目不会被清掉。生产环境由 `waiting_timeout_in_ms` 注入有限值，不受影响。
- **beam / 多 InferRequest**：`OnEventPdV2KvSendDone` 按 req_id 只查 `req_id_to_req_ptr` 中的一个对象。pd_v2 Prefill 目前固定 `num_beams=1`，所以没有问题；如果以后支持 beam，需要遍历 `req_group`。
- **`kv_send_inflight` 置位依赖 `is_last_prefill_step`**：这个字段是在规划阶段（`continuous_batching_backend.cpp:758`）写入的。如果之后有改动在规划之后、发射之前修改它，置位就会失准。施工时在 `MarkPdV2KvSendInflight` 旁边注明这个依赖。

### Env 执行环境提示【必填，本项目新增】

- 本地能否做语法 / 类型级自检：**不能**。当前编码环境是 darwin 主机，没有 nvcc / CUDA（参照同仓 `TAPD-1070131059137184304` 的 verify 记录），无法 cmake 配置和编译 `csrc/`；只能做静态阅读和 lint。
- 是否涉及只能在容器里验证的行为：编译和单测都需要 GPU 容器。慢传输复现需要 TENT 非 RDMA 模式和 PD 双端部署。
- 建议的增量单测目标：`event_driven_schedule_processor_test`、`pd_v2_prefill_completion_test`、`pd_v2_prefill_endpoint_test`；回归测试：`event_driven_scheduler_test`、`pd_v2_multi_scheduler_test`、`schedule_hook_manager_test`。
- 是否预判需要集成测试：**是**（§E 第 15 条）。需要人工触发：切换非 RDMA 传输和压测；需要人工判定：比对输出、检查 block 是否回到初始值。
