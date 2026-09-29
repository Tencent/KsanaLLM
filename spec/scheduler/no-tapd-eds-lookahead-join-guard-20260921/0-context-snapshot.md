## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3
- 关键结论数：5；待确认缺口数：1
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：组 batch / `batch_scheduler` 归 `scheduler`。
- `ai_docs/code_wiki/4. 批量调度与动态Batching.md` — 相关原因：`IsRequestAcceptable` 现网职责 — 结论摘要：只列人数、logits、per-dp 配额、全局 `max_step`；未写「大块不得挤已有 prefill 的未发射格」。
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 相关原因：准入失败留待下轮 — 结论摘要：拒绝则本轮不进目标 DP batch。`ModelPerf` 的 `IsRequestAcceptable` 恒 true。

## B. 关键结论（供 go 编码遵守）
- 闸只在本 DP：`Schedule()` 开头按 `planning_task.prefill_token_num` 快照，不是 live 扫，也不看 `infer_stage`。
- 只在旗标为真、候选是 prefill、且本步 token 大于本 DP 已规划 query 总和时拒绝。空拍同轮、小进大、decode-only+8K、跨 DP 放行。
- 多 DP 仍由未改的 `TryBuildAndLaunchScheduleResult` 收进同一次 `ScheduleOutput`。ADP=2 的 P99 TTFT +254 ms 不在本单。
- 拒绝走原有 `continue`。不改 lookahead 发射门，不改 Batch。

## C. 待确认缺口
- 2026-09-23 的 DP=1 / ADP=2 各只一轮。1% 以内当噪声；P99 对齐是这一轮的结果，不是多轮统计。
- 武装后 108 再来 200 仍拒 — 假设：接受为比大小代价，不加 `split_fuse` 阈值。

## D. 供 review 核对的约束清单
- 不得改 Batch、`ProcessPrefillingQueue` 的 `continue`、lookahead 分档组批/发射、`model_perf_workload_balancer.h`。
- 不得把多 DP 拆成独立步。跨 DP 必须放行。
- 单测须覆盖：本 DP 武装后 108+8192 拒、leftover 放、decode-only 放、不武装同轮仍混、别的 DP 仍放。
