---
spec_version: "1"
spec_type: change
id: "no-tapd-pd-v2-prefill-block-hold-until-kv-sent-20261008"
status: draft
subdomain: scheduler
cross_subdomains: [distributed]
complexity: XL
work_type: bugfix
---

> 复杂度：block 释放点在 `scheduler`（`EventDrivenScheduleProcessor::HandleStopRequest`），放行信号来自 `distributed` 侧 pd_v2 barrier（executor → IPC → engine 回调）。跨 2 子域，新增一条请求级延迟释放状态分支。design 调研后发现影响面达到 7 个模块（`InferRequest`、`event_driven_types`、`EventDrivenScheduleProcessor`、`ContinuousBatchingBackend`、`PdV2PrefillCompletion`、`PdV2PrefillEndpoint`、`InferenceEngine`），按「影响面模块数 ≥6」就高定为 **XL**（r2，用户确认升档）。子域数、改动性质、协作范围仍属于 L，也没有对外协议或数据格式变更。
> 来源：会话口述；澄清后新建 TAPD [fix: pd_v2 Prefill 本地 KV block 须等 barrier 完成后再释放](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059138803232)（只同步了 §B 目标）。用户确认 `work_type=bugfix`、主子域 `scheduler` + 交叉 `distributed`，范围只做「Prefill 侧 block 释放等 barrier」。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）

### B. 目标（goal）

pd_v2 Prefill 节点上，请求跑完最后一个 chunk 的 forward、采出首 token 后，调度线程立即在 `HandleStopRequest` 里调用 `DestroyFinishedRequest` 把本地 KV block 还给 block 池。但这些 block 是 Mooncake 向 Decode 写 KV 的**源地址**，写入由 executor 侧 `PdV2KvDispatcher` 异步提交、`PdV2KvBarrier` 异步轮询，两者都不会挡住调度线程。

- **实际**：block 的释放只取决于「forward 和采样都完成了」（`HasInflightTask` 只覆盖 forward 这一步），跟 KV 传输有没有完成无关。现有唯一的延迟释放机制 `GlobalCachePutTracker::DeferDestructionIfNeeded` 只管 GlobalCache put，不管 pd_v2 发送。传输变慢时，被释放的 block 会在下一轮调度里分给新请求，新请求的 forward 会覆盖内容，而 Mooncake 还在读旧内容发往 Decode，于是 Decode 收到混杂的 KV。`PdV2PrefillCompletion` 持有的 `shared_ptr<Request>` 只能保证对象不被析构，挡不住 block 回收。`dispatcher` 的 `reqs_by_epoch_` 持有的是 executor 侧对象，而且在最后一层提交完就删掉了，同样挡不住。`pd_v2_prefill_completion.h` 注释里「barrier gate 在 forward 末层即上报，必早于 tokens_ready」这个前提是错的：barrier 要等 RDMA 完成才上报，通常比 tokens_ready 晚。
- **期望**：对 `is_pd_v2_prefill` 的请求，本地 KV block（以及随请求释放的 compressor/SWA 等源状态）必须等**本请求在所有参与 rank 上的 barrier 上报都到齐之后**才释放。这跟 `PdV2PrefillCompletion` 的 `expected_barrier_reports` 是同一个口径。Stop 和 barrier 完成谁先到都必须能正确收尾：Stop 先到就延迟释放；barrier 先完成，Stop 到达时就按原流程立即释放。
- **已对齐的实现约束**（design 阶段细化）：
  - 「传输未完成」作为**请求自身的状态**挂在 `InferRequest::pd_v2` 上，照搬 Decode 侧 `awaiting_prefill` / `pending_stop` 的模式。不在调度器里另建 `GlobalCachePutTracker` 那样的跟踪表。
  - 状态要在**调度线程、最后一个 chunk 下发之前**置位，不能等 dispatcher 提交时才置位，否则 Stop 可能抢在前面。
  - barrier 完成在 engine 的 IPC 线程上收到，只负责向 EDS 事件队列投一个事件。清状态和执行 `DestroyFinishedRequest` 都在调度线程上做，不在 IPC 线程上碰 cache manager。
  - 延迟释放期间，请求必须还能从调度器里查到，不能提前从 `req_id_to_req_ptr` 中删掉。`req->Notify()`（也就是 tokens_ready 那一路）不受影响，照常触发。
  - Decode 侧、非 pd_v2 请求、V1 PD 的行为不变。
- **范围外**（本单不做，作为已知遗留风险）：
  1. `PdV2KvBarrier::ProcessOne` 在 `per_req_timeout` 到期或 batch 被标 failed 后，等到 inflight batch 清空才以 `kFailed` 上报；`PollBatchStatus` 返回 failed 的 batch 会立刻摘除。若摘除时 RDMA 读尚未停止，本单按 barrier 上报放行，残余窗口仍在。`FreeBatchID` 是否覆盖这条路径尚未核实。后续单：[fix: pd_v2 KvBarrier 在 any_failed / per_req_timeout 路径以 kFailed 放行时传输可能仍在进行](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059139031442)。
  2. `PdV2PrefillCompletion::OnRequestFinished` 失败分支强制设 `barrier_done`，Decode 会提前收到 `kFailed` 并可能立即复用目标 block，此时 RDMA 可能仍在往 Decode 写。后续单：[fix: pd_v2 Decode 收到 kFailed 后立即复用目标 block，RDMA 可能仍在写入](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059139031444)。
  3. fake TENT 对未知 batch_id 返回 `COMPLETED` 的测试盲区。
  4. 真实 TENT 里批次级 `COMPLETED` 是否等价于「所有子任务都成功」，有待核实。

**结论：pd_v2 Prefill 请求的本地 KV block 必须等本请求所有 rank 的 barrier 上报到齐后才释放；状态挂在 InferRequest 上，释放动作回到调度线程执行。barrier 和 Completion 失败路径的加固不在本单。**

现场依据：
- 现象摘要：Decode 侧输出乱码或精度 diff。没有 FATAL、core 或挂起，日志正常。
- 触发条件：与模型无关，所有 pd_v2 Prefill 都受影响。**非 RDMA 传输模式、传输速度很慢时会出现**：传输时间拉长，窗口变大，被释放的 block 更容易在传输完成前被新请求复用并覆盖。RDMA 模式下传得快，窗口小，多数情况下被掩盖，但没有被消除。
- 现场材料：根因通过代码走查定位（链路：`PdV2KvDispatcher::OnLayerComplete` → `submit_queue_` 异步提交 → `PdV2KvBarrier::ProcessOne` 轮询 → `ReportPdV2BarrierDone`，与 `HandleStopRequest` → `DestroyFinishedRequest` 之间没有任何同步）。基线 commit `5365511839716eee2d4371f63b7be397c5e14818`。具体任务号、乱码样例、复现日志：[待定]。复现频率：慢传输下可复现，精确比例 [待定]。
- 与已知模式的关系：`ai_docs` 9.1 §5 称 `PdV2KvBarrier`「直到数据完成才放行后续步骤」，但实际只拦 PrefillComplete 的发送，不拦 Prefill 侧 block 释放，属于**文档与实现不一致**。9.1 §6.4「任何提前退出路径必须通知 barrier」与本单相关但不是同一问题：§6.4 解决的是 Decode 挂死；本单在此基础上，还依赖每条路径都会上报 barrier，否则延迟释放的 block 永远不会被释放（泄漏）。
