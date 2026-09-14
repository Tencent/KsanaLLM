## Summary Card【必读】
- 改动范围（implementation_scope）：`ContinuousBatchingStrategy::UpdateRunningRequests`（`continuous_batching.cpp`）循环末尾 `NotifyStep` 门闩 + `continuous_batching_test.cpp` 两个新用例。未改 `NotifyStep` 本体、EDS backend、PD Prefill `:503`、切块准入。
- `[rev2 / go --redo]` 回修 `4-reviews/20260914-1728-go_only.md` 的 FIX-1（P1）与 FIX-2（P2）：E1/E2 在 `UpdateRunningRequests` 前补 `batch_state_->ResetInfoBeforeSchedule()`（原先读未初始化的 `BatchState::schedule_time_in_ms`，`CheckRequestTimeout` 可能误杀导致用例偶发失败且归因误导）；门闩注释去掉写死的 "8k"（`split_fuse_token_num` 可配）。生产门闩逻辑本身未变。
- 调用链摘要（call_chain_summary）：`BatchScheduler::UpdateWithGenerationResult` → `UpdateRunningRequests`。`UpdateAfterInflightTaskFinished` 后 `infer_stage==kContext`（split-fuse 中间块）则跳过 `NotifyStep`/`StampOnce(first_token_time_us)`；decode/末块 `kDecode` 仍打表。
- 兼容风险（compat_risks）：无新配置、无数据格式变更。回退为还原门闩与两则单测。长文本 Batch TTFT 数字变大（对齐 first-token）是预期口径变化。PD Prefill 节点中间块仍会 `NotifyStep`（范围外）。
- 测试前置（test_prep）：进程内 gtest `continuous_batching_test`，不依赖 GPU。需 CMake 构建树。增量关注 `UpdateRunningRequests*`。
- 需回源（needs_reread）：`1-change-plan.md §B` 施工清单、`§E` E1–E3、`0-context-snapshot.md §D` 约束。

## Verification Handoff【必填】
- 本地自检能力：**无编译条件，未验证**。编码环境仓库根无 CMake `build/`，未编译、未跑 gtest。容器侧必须重新权威编译后再跑单测。不得将本字段理解为已通过（F4）。
- 增量单测范围（unit_test_targets）：
  - `continuous_batching_test`
- 覆盖缺口对照（change-plan §E 逐条）：
  - E1 `UpdateRunningRequestsSkipsNotifyStepOnSplitPrefillChunk` → **已覆盖**（新增）
  - E2 `UpdateRunningRequestsStampsTtftOnDecodeStep` → **已覆盖**（新增）
  - E3 `UpdateRunningRequestsReportsAccessLogLatencyMetrics` → **已覆盖**（保持既有用例）
- 是否需要集成测试：**否**
- 已知不确定项（供容器侧失败归因参考）：
  - 生产门闩与两则单测均未 commit，`produced_by_commit` 为交接时 HEAD（`aea19294`）。容器须带上工作区 `continuous_batching.cpp` / `continuous_batching_test.cpp`，否则 **可能编译通过但测到旧行为**（中间块仍会 stamp TTFT）。
  - E1 依赖 `UpdateAfter` 中间块保持 `kContext`（`InferRequestTest.IntermediatePrefillKeepsContextStage`）。若 inflight 构造未使 `IsSplitPrefillStep()==true` → **可能导致测试失败**（断言 `first_token_time_us==0` 会因误打表失败）。
  - E2 用 `max_new_tokens=16` 且清空 `stop_token_ids`，避免一步 decode 被当成结束；若 fixture 默认 stop id 与生成 token `11` 碰撞 → **可能导致测试失败**（走 finish 分支、仍可能 stamp，但 `finished==true` 会失败）。
  - `[rev2]` E1/E2 是本文件首批走到 `CheckRequestTimeout`（`continuous_batching.cpp:548`）的用例，已补 `ResetInfoBeforeSchedule()` 消除未初始化读。若仍出现 `finished==true` 的意外失败，优先查 `BatchState::schedule_time_in_ms`（`batch_state.h:142` 无默认初始化器）而非 TTFT 门闩。
  - `[rev2]` E2 会走到 `continuous_batching.cpp:168` 的 `stop_checker_->CheckIncrementalStopStrings(req)`。`stop_checker_`（`base_strategy.h:57`）在**全仓无任何赋值点**，恒为空 `shared_ptr`；因 `StopChecker` 是空类且函数体不解引用 `this`，常规构建下不崩。若容器侧开启 `-fsanitize=undefined` → **可能导致 E2 报 "member call on null pointer"**，这是既存生产缺陷（见 review FIX-3，out-of-scope），不是本次门闩引入。
