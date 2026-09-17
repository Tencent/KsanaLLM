## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4（另 `modules.md` 仅用于子域匹配，未计入高相关）
- 关键结论数：5；待确认缺口数：1；实验归档：已写入 clarification §B
- 最近一次更新阶段：experiment

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/4. 批量调度与动态Batching.md` — 相关原因：EDS balancer 契约 — 结论摘要：`GetDpSchedulingOrderAndQuota` 先小配额再大配额防 head DP 独占；`IsRequestAcceptable` 校验 per-DP 配额与全局 `max_step_token_num`。
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 相关原因：双重校验表述 — 结论摘要：per-DP 写成调度公平、全局写成 kernel/显存上限；未记载 quota < split-fuse 会饿死。
- `ai_docs/code_wiki/4.1. 调度流程与状态机.md` — 相关原因：全局步计数 — 结论摘要：`SchedulerSharedCounter.step_token_num` / PlanningBatch 跨 DP 累加全局已用 token。
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：`max_step_tokens` 与 `split_fuse_token_num` 分列 — 结论摘要：两配置无交叉约束说明。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 只改 EDS `BasicWorkloadBalancer` 准入（主路径 `IsRequestAcceptable`）；不改 Batch、`ModelPerfWorkloadBalancer`、`AddInferRequests`、`dp_num==1` 满额返回。
- per-DP 限额约束「同一 DP 多条请求挤份额」，不约束「单条原子 chunk 有多大」——与现有空 DP 豁免注释一致，把豁免补到「已有 decode」场景。
- 全局 `max_step_token_num` 仍是硬上限；两块 8192 不得同一步进。
- 不要用抬 `large_quota` 代替准入语义；也不要在 round-1 把 chunk 裁到 `small_quota`。
- `[design 补充]` per-DP 拒绝条件加 `per_dp_step_token_num <= step_token_limit`；超限原子 chunk 只受全局门。生产调用仅 `ContinuousBatchingBackend` decode/prefill 两处。既有 `SingleRequestExemptFromPerDpQuotaWhenDpEmpty` busy 段期望要翻转。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- 下一步 8k 的轮转是否要保证 — `[design 补充]` 确认本单不保证；豁免在 round-1 也会越过 small_quota。影响：decode 更轻的 DP 更常先拿到满配 chunk。
- wiki 未写「chunk > per-DP 限额」的预期 — `[design 补充]` 已按方案 A 写成 `per_dp <= limit` 才挤份额；文档更新留给 reflect。
- `[experiment @20260915]` 口径对齐后的对照残留 +6～7% / ~0.15s P99，两档同值。判为「一步一块 + 先扫先得」，不是饥饿残留。Batch 列涨幅来自独立 TTFT 停表修，不记入本单。

## D. 供 review 核对的约束清单【必填，可为空】
- Diff 不得改 `ContinuousBatchingStrategy` / Batch 全局预算路径、`ModelPerfWorkloadBalancer`、`AddInferRequests` 进组。
- `dp_num == 1` 仍返回满额 `max_step_token_num`。
- 空 DP 大请求豁免不得回退（避免再触发注释中的 recompute 活锁）。
- 单条 chunk > per-DP 限额且全局仍够时必须准入；同 DP 第二条较小 prefill 仍受配额拒绝。
- `[design 补充]` Diff 不得改 `GetDpSchedulingOrderAndQuota` 公式/排序、不得裁 `planning_workload`、不得改 `IsRequestAcceptable` 函数签名。豁免判据用 `per_dp_step_token_num` 不是 `seq_token_num`。
- `[design 补充]` 单测至少覆盖：(a) 非空 DP 超限块放行 (b) 同 DP 第二条 8k 全局拒 (c) 3000 短请求 per-DP 拒 (d) 空 DP 豁免仍接受。
- `[design 补充]` `UpdateAfterAsyncTaskFinished` 只搬队列，不是第二条准入门。
