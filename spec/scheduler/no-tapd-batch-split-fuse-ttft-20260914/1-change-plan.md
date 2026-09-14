### A. 问题分析与方案总述【必填】
- 问题分析：
  1. `BatchScheduler::UpdateWithGenerationResult`（`batch_scheduler.cpp:448`）把本步 `generation_output.reqs[i]` 交给 `ContinuousBatchingStrategy::UpdateRunningRequests`。该 vector 来自调度时的 `schedule_output->running_reqs`，**含 split-fuse 中间块**（`ProcessWaitingQueue` 在 `is_last_prefill_step==false` 时仍 `push_back`，请求同时留在 `waiting_queue`）。
  2. 收尾循环（`continuous_batching.cpp:462`）在 `CheckRequestFinish` 为 false 后无条件走到 `NotifyStep()`。`HasRemainingPrefillWorkload` 只阻止把中间块当成**生成结束**，不阻止打表。
  3. `InferRequest::UpdateAfterInflightTaskFinished`（`infer_request.cpp:325`）：`IsSplitPrefillStep()` 为真时清空 token、**不改** `infer_stage`（保持默认 `kContext`）；否则 `infer_stage = kDecode` 并 append 生成 token。`NotifyStep`（`:220`）无条件 `StampOnce(first_token_time_us)`。
  4. `max_pp_batch_num<=1` 时 Batch `NotifyNextPPMultiBatch` 直接 return，不 `RetireChunkedReqs`；中间块 `UpdateAfter` 仍返回 true。分叉不在 skip_count，而在循环末尾是否 `NotifyStep`。EDS backend `:147` 在 `UpdateAfter==false` 时 `continue`，中间块到不了 `NotifyStep`（口径已正确，**不改**）。
- 方案总体思路：只在 Batch `UpdateRunningRequests` 循环末尾加门闩：`req->infer_stage != InferStage::kContext` 才 `NotifyStep()`。用 `UpdateAfter` 已经写好的 stage 作「是否 decoded step」代理，不引入新字段、不改 `NotifyStep` 本身（避免波及 PD hook / streaming 其它调用点）。工作区已有与服务器一致的 4 行等价 diff，go 阶段保留该门闩并补单测。

### B. 代码定位【必填】
- `csrc/batch_scheduler/strategy/continuous_batching.cpp` — `void ContinuousBatchingStrategy::UpdateRunningRequests(const std::vector<std::shared_ptr<InferRequest>> &running_reqs)` 末尾（现约 `:569-574`）。将无条件 `req->NotifyStep()` 改为：

```cpp
    // Intermediate split-fuse chunks stay in kContext and do not produce a
    // generated token. NotifyStep would stamp TTFT at the first 8k chunk.
    if (req->infer_stage != InferStage::kContext) {
      req->NotifyStep();
    }
```

  不得改同函数 `:502-504` 的 `GroupRole::PREFILL` 提前 `NotifyStep`（澄清范围外）。不得改 `CheckRequestFinish` / 切块准入 / `RetireChunkedReqs`。
- `csrc/batch_scheduler/strategy/continuous_batching_test.cpp` — 在已有 `UpdateRunningRequestsReportsAccessLogLatencyMetrics` 旁新增用例；复用 `FinishPathCacheManager` + `SetConnectorRole(GroupRole::NONE)`。中间块构造对齐 `InferRequestTest::SetupInflightPrefillTask`：`ResetPrefillingTokens` 后 `SetPlanningWorkload({prefill_token_num < prefilling_tokens.size()})` → `SetPlanningTask` → `LaunchPlanningTask`；`req_ctx` 非空（循环会 `emplace`）。`waiting_timeout_in_ms` 保持默认以免 `CheckRequestTimeout` 误杀。
- **不改**：`infer_request.cpp` `NotifyStep` / `UpdateAfterInflightTaskFinished`；`continuous_batching_backend.cpp:147-215`；`schedule_processor.cpp` `NotifyNextPPMultiBatch`。

### C. 调用链影响【必填】
- `ContinuousBatchingStrategy::UpdateRunningRequests` — 生产唯一调用方：`BatchScheduler::UpdateWithGenerationResult`（`batch_scheduler.cpp:459`），入参是本步 GPU batch 快照。测试直接调：`continuous_batching_test.cpp:838`。
- `InferRequest::NotifyStep` — 本需求**不改签名/实现**。其它调用方（EDS `continuous_batching_backend.cpp:215`、PD Prefill `:503`、`pd_v2_decode_hook.cpp`、`model_driver.cpp`、`global_cache_fetcher.cpp`）行为不变。
- 流式副作用：中间块不再 `step_waiter->Notify()`。`StreamingIterator::GetNext` 会等到末块/decode 才醒；中间块本无新 `output_tokens`，与「等下一个 token」注释一致。非流式 `step_waiter==nullptr`，只差停表。

### E. 测试要点【必填】
| # | 测试点（通过/不通过） | 类型 | 映射 |
|---|------|------|------|
| E1 | 中间块：prompt 6 token、inflight prefill 3+offset 0、`GroupRole::NONE`、未结束。`UpdateRunningRequests` 后 `infer_stage==kContext` 且 `first_token_time_us==0` | unit | 澄清「第一块不得停表」→ 新增 `UpdateRunningRequestsSkipsNotifyStepOnSplitPrefillChunk` |
| E2 | 末块/decode：剩余 prefill=0、inflight decode、未达 EOS/`max_new_tokens`。`UpdateRunningRequests` 后 `first_token_time_us!=0` | unit | 澄清「末块/decode 仍 NotifyStep」→ 新增 `UpdateRunningRequestsStampsTtftOnDecodeStep` |
| E3 | 既有结束路径：`UpdateRunningRequestsReportsAccessLogLatencyMetrics` 仍 `finished==true` 且 cache Destroy 被调（该用例预先写入 `first_token_time_us`，不依赖本次 StampOnce） | unit | 回归 |

`InferRequestTest.IntermediatePrefillKeepsContextStage` 已锁「中间块保持 kContext」，本需求不改 `infer_request.cpp`，不必重写；E1 依赖该不变量。

### G. 风险待办【必填】
- 门闩代理是 `infer_stage` 而非 `IsSplitPrefillStep()`：当前只有 `UpdateAfter` 的非中间块分支写 `kDecode`（`infer_request.cpp:360`）。若未来有路径在仍无生成 token 时把 stage 提前改成 kDecode，会重新提前停表。go 不得在 `NotifyStep` 里再加「有 token 才 stamp」除非澄清扩范围。
- `GroupRole::PREFILL` `:503` 仍会在每步（含中间块）`NotifyStep`。无 PD 对照不覆盖；PD Prefill 节点 TTFT 口径本需求明确不管。
- `max_pp_batch_num>1` 时中间块 `UpdateAfter` 返回 false，stage 仍为 kContext，同一门闩继续跳过 `NotifyStep`。不单独改 Retire 路径。
- 修复后 Batch 长文本 TTFT **数字变大**（靠近真实 first-token），对照实验会表现为 Batch 不再偏乐观。这是口径对齐，不是调度变慢。

### Env 执行环境提示【必填】
- 本次改动能否在编码环境内做语法/类型级自检？**能做语法/类型审查**；`continuous_batching_test` 是进程内 gtest、E1/E2 不依赖 GPU。完整编译需要 CMake `build/`。若编码环境无构建树，go 阶段不得声称已编译通过（F4）。
- 是否涉及需要容器内才能验证的行为？**单测不需要** GPU。线上 P99 对照不作为合入门禁。
- 建议的验证范围（增量单测目标）：`continuous_batching_test` 的 `UpdateRunningRequests*`（E1–E3）。
- 是否预判需要集成测试：**否**；停表是纯 CPU 收尾分支。长文本对照实验可人工回归，不挡 verify。
