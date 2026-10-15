## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：1（`ai_docs/code_wiki/9.1. Prefill与Decode分离.md` 的 2 个章节）
- 关键结论数：8；待确认缺口数：2（clarify 的 3 条缺口中，1 条由 design 查实）
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/9.1. Prefill与Decode分离.md` §5（`PdV2KvBarrier` 段落）：说明 barrier 的职责。文档称 barrier「直到数据完成才放行后续步骤」，实际只拦 PrefillComplete 的发送，不拦 Prefill 侧 block 释放，与实现不一致，是本 bug 的直接背景。
- `ai_docs/code_wiki/9.1. Prefill与Decode分离.md` §6.4「任何提前退出路径必须通知 decode barrier」：Prefill 侧所有异常、回收、失败路径都必须调用 `WaitAndNotify`（如 `SealEpoch` reclaim 分支）。本单的延迟释放依赖这条保证成立。
- [design 补充] 未新增 ai_docs 命中。代码调研结果见 §B 的 [design 补充] 条目。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 延迟释放的放行条件 = 本请求所有参与 rank 的 barrier 上报都已到齐，口径与 `PdV2PrefillCompletion::expected_barrier_reports` 相同，不能只等第一个 rank。
- 每条 Prefill 退出路径都必须保证 `WaitAndNotify` 会被调用（§6.4）。否则不只是 Decode 挂死，Prefill 的 block 也会永久泄漏。新增或修改退出路径时要两者一起核对。
- 状态挂在 `InferRequest::pd_v2` 上（参照 Decode 侧 `awaiting_prefill` / `pending_stop`），不新建调度器跟踪表。
- 放行动作必须回到调度线程执行（经 EDS 事件），不能在 IPC 回调线程里直接调用 `DestroyFinishedRequest`。
- [design 补充] **PP 下只有 entry 节点调度**（EDS 只在 `!IsDistributedWorker()` 时创建，`inference_engine.cpp:487-492`），worker 的 block 和 executor 资源都由 entry 下发的 `finish_req_ids` 统一释放。因此放行条件 = entry 本地 barrier 收齐 + 所有 PP worker 的 `OnWorkerKvDone`。
- [design 补充] **释放必须连同 `stopped_req_ids` 下发一起推迟**：`finish_req_ids` 会触发 executor 侧 `InflightResourceManager::Free`（compressor slot 等），而 c128 / c4 / c4-indexer 的 RDMA 源地址就在这些 slot 里。
- [design 补充] **不能用 `PdV2PrefillCompletion::alive` 作为释放信号源**：失败分支（`OnRequestFinished` 强制 `barrier_done`）和 `SweepTimeouts` 都会提前删掉 alive 条目，迟到的 barrier 会被丢弃。要用独立的 `kv_settle` 表。
- [design 补充] `release_hold`（原 `kv_send_inflight`，go 阶段改名）在 EDS **发射**时置位（bucketed 路径的 `LaunchPlanningTask` 循环 / 非 bucketed 路径 `LaunchScheduleOutput` 前的 `generation_output_group` 循环，均早于 `result_queue_.Put`），不在规划时置位；并且要有粘性的 `release_hold_cleared`（原 `kv_send_settled`）标记，防止 settle 先于发射到达时 hold 永远放不掉（注意反向副作用：overall_timeout 提前 settle 会粘住 `release_hold_cleared`，需保证只对已发射的请求采纳 clear）。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- `DestroyFinishedRequest` 只能在调度线程调用。假设依据：代码里 `GlobalCachePutTracker` 的注释，ai_docs 没有记载。[design 补充] 已确认：EDS 主循环在 `infer_request_mutex_` 下串行处理事件，`DrainPutCompletions` 也在调度线程上执行（`event_driven_schedule_processor.cpp:811-831`），所以本方案通过事件把释放送回调度线程。
- Decode 侧 `awaiting_prefill` / `pending_stop` 的延迟 Stop 模式，ai_docs 没有记载。[design 补充] Prefill 侧不能照搬 hook 的 `UpdateAsyncResult` 唤醒方式（Prefill 没有对应的 hook），改为新增 `EventReleaseHoldCleared`（原名 `EventPdV2KvSendDone`）。
- 真实 TENT 里批次级 `COMPLETED` 是否等价于「所有子任务都成功」。假设等价。影响：若不等价，barrier 的 `kOk` 本身就不可信（本单范围外）。

## D. 供 review 核对的约束清单【必填，可为空】
- 非 pd_v2 请求、Decode 侧、V1 PD 的 `HandleStopRequest` 释放时机不变。
- Stop 先到、barrier 先完成两种顺序都有单测覆盖，且都不出现重复释放或泄漏。
- 延迟释放期间请求仍可被调度器查到；释放完成后 `req_id_to_req_ptr`、`req_to_batch_idx`、`kRequestExited` hook 的清理与原路径等价。
- `req->Notify()` 的触发时机不被推迟，PrefillComplete 的发送时延不回退。
- `pd_v2_prefill_completion.h` 中关于释放时机安全性的错误注释同步修正。
- [design 补充] 非 hold 路径上 `DestroyFinishedRequest` → `Notify` → `stopped_req_ids` / hook / map 删除的执行顺序与改动前一致。
- [design 补充] `on_kv_settled_fn` 在 `PdV2PrefillCompletion` 锁外调用，每个 req_id 最多调用一次（收齐和超时两条路径互斥）。
- [design 补充] `SetReleaseHoldPredicate`（原 `SetPdV2PrefillKvHold(true)`）与信号源接线在同一个 MR、同一个函数（`RegisterPdV2PrefillEndpoint`）里完成，不能出现只开 hold 没有信号源的组合。
- [design 补充] `SyncPdV2PrefillWorker`（worker 节点）不接 `on_kv_settled_fn`，也不开 hold。
- [go 补充] EDS / InferRequest 新增代码不出现 pd_v2 字样；pd_v2 判定只在 engine 注入的 predicate 里。
- [design 补充 r3] bucketed 与非 bucketed 两条发射路径都调用 `HoldReleaseIfNeeded`，缺一条即在该调度模式下 hold 失效。
