## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（另有 BA 澄清等 spec 文档，不计入 ai_docs）
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：batch_scheduler / 组 batch 归 `scheduler`。
- `ai_docs/code_wiki/4. 批量调度与动态Batching.md` — 相关原因：`P`/`M`/在途 plan — 结论摘要：`M` 是同时飞着的 ScheduleOutput 数；`pipeline_depth_` 记未回流 SO，上限写成 `M`；未区分「组下一拍」与「发射」。
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：`max_pp_batch_num` 推导 — 结论摘要：EDS 未写键时关 BA→`M=P`、开 BA→`M=P+1`；显式填写覆盖。示例 YAML 常写死 `1`。
- `ai_docs/code_wiki/4.1. 调度流程与状态机.md` — 相关原因：IsLaunchable — 结论摘要：`max_depth=1` 要求无 inflight 才能 launch；与本单「只组不发射」一致。
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 相关原因：BA 门控 — 结论摘要：EDS 不要求 `enable_async`；本单不改执行器。

## B. 关键结论（供 go 编码遵守）
- 只改 EDS 默认（非分桶）组批/发射门；不要改 executor ModelInput / token 环 / FastPath。
- `[design 补充]` `pipeline_depth_ >= M` 只禁 launch。depth 满时往 launch 后 Reset 的同一 `planning_batches_[slot]` 再 `Schedule()`；禁止此时调 `FindAvailableExecutionSlot`；不引入 `lookahead_batch_`。
- `[design 补充]` `NotifyNextPPMultiBatch` 在 `M<=1` return（对齐 Batch `:67`），当前 8k 保持 inflight，门口无 inflight 的 prefill 占用下一拍 8k。
- 多 PP + BA 第二格/依赖步保持；backend 不得放开 prefill inflight 进组。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- wiki 把 `pipeline_depth_` 上限写成 `M` 未写组批是否停 — 假设：仅发射上限 — 影响：go 若仍用 depth 挡 Schedule 则本单失败。
- 回包后 join 可能把刚结束的续块补进已 stamp 的格 — 假设：门口人已盖章即可 — 影响：若发射集合也不能含该续块，需 `--redo`。

## D. 供 review 核对的约束清单
- Diff 主路径 `event_driven_schedule_processor.cpp` 的 `RunScheduleForBatches` / `NotifyNextPPMultiBatch`；不得改 ModelRunner BA、不得改 `ProcessPrefillingQueue` 的 inflight 跳过。
- `M=1` 且 `pipeline_depth_==1` 时仍须 `Schedule()`；`result_queue_` 不得多出第二份 SO。
- `[design 补充]` 不得新增 `lookahead_batch_`；`pipeline_depth_ >= M` 时不得 `FindAvailableExecutionSlot`；`M<=1` 不得 `RetireChunkedReqs`。
- `[design 补充]` 单测 E1–E4 + R1–R3 在 `event_driven_schedule_processor_test.cpp`；E3 必须用 `ContinuousBatchingBackend`。
