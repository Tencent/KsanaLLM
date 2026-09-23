## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4
- 关键结论数：6；待确认缺口数：1
- 最近一次更新阶段：design（--redo r2：backend 按 M 分档跳过 inflight + kContext 不 NotifyStep；processor 分档组批保持；r1 工作区代码不当完成）

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：batch_scheduler / 组 batch 归 `scheduler`。
- `ai_docs/code_wiki/4. 批量调度与动态Batching.md` — 相关原因：`P`/`M`/在途 plan — 结论摘要：`M` 是同时飞着的 ScheduleOutput 数；`pipeline_depth_` 记未回流 SO，上限写成 `M`；未区分「组下一拍」与「发射」。
- `ai_docs/code_wiki/4.1. 调度流程与状态机.md` — 相关原因：IsLaunchable — 结论摘要：`max_depth=1` 要求无 inflight 才能 launch；这是续块 pending 发射的正门，不是组批禁令。
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：`max_pp_batch_num` 推导 — 结论摘要：EDS 未写键时关 BA→`M=P`、开 BA→`M=P+1`；显式填写覆盖。现场是显式 `M=1`。

## B. 关键结论（供 go 编码遵守）
- 只改 EDS 默认（非分桶）组批/发射门与 EDS 回包 `NotifyStep`；不要改 executor ModelInput / token 环 / FastPath，不要改 decode 准入。
- `[design 补充]` r1 processor：`M=1` depth 满仍 `Schedule()` 进 Reset 同格；`M>1` depth 满提前 return。本轮不改这套分档。
- `M==1` prefill **不因** `HasInflightTask` 把队头抠掉；`pd_v2.awaiting_prefill` 仍跳过。`M>1` 保持硬跳过 + Retire。
- 发射 pending 靠 `IsLaunchable` 与 `pipeline_depth_ >= M`；`result_queue_` 不得因 lookahead 组批多出第二份 SO。
- `[design 补充]` 中间 split-fuse 在 `UpdateWithGenerationResult` 用 `infer_stage != kContext` 才 `NotifyStep`，对齐 Batch `:572`。
- `[design 补充]` `EstimateRequestPlanningWorkload` + `AddRunningReq::SetPlanningTask` 可在 `HasInflightTask` 仍为真时用 `remaining_workload_` 组续块；`HasPlanningTask` 跳过不必动。`NoopCacheManager::GetRequestUsableBlockNumber==0` 会让队头进格后第二人被 `launch_block_threshold` 挡住，E3 不必改 FakeWB。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- `M=1` 且 BA 开着时 `TryBuild` 用 `max_depth=2` — 假设：pass 1 `pending==false` 且 `pipeline_depth_ >= M` 仍挡住第二份 SO — 影响：若 depth 门被误拆，续块会按 decode 双 inflight 发出去。

## D. 供 review 核对的约束清单
- Diff 主路径：`continuous_batching_backend.cpp` 的 `ProcessPrefillingQueue`（inflight 跳过仅 `M>1`）与 `UpdateWithGenerationResult`（`kContext` 不 `NotifyStep`）；processor 的 RunSchedule 分档组批保持 r1，不回退 `M>1` early return。
- 不得改 `ProcessDecodingQueue`、ModelRunner BA、Batch `ScheduleProcessor`。
- `M=1` 且 depth==1 时按 `prefilling_reqs` 队头 `Schedule()`；队头若是在途 prefill 则续块可进 planning；不得 `Put` 第二份 SO。
- 不得新增 `lookahead_batch_`；depth 满时不得 `FindAvailableExecutionSlot`。
- `M>1` 必须仍 Retire 中间 prefill，且 prefill inflight 硬跳过仍在。
- `[design 补充]` 单测：E3 改为「planning 含队头 A、不含后面的 B」；新增 E5 中间块 `first_token_time_us==0`；R4 保留；R5 为 `M>1` 仍跳过 inflight。
- `[design 补充]` `pd_v2.awaiting_prefill` 跳过不得与 inflight 跳过绑死删除。
- `[design 补充]` r1 工作区 processor 分档组批可留；`LookaheadPrefillAdmitsDoorWaiterNotInflightContinuation` 必须改预期；`UpdateWithGenerationResult` / `ProcessPrefillingQueue` 仍是未施工缺口。
- `[design 补充]` `NotifyNextPPMultiBatch` `:656-658` 注释仍是 r1「Retire 会让续块占 lookahead」——只改注释，不改 `M<=1` return。
