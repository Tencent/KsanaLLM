## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（下列 5 篇均为高相关）
- 关键结论数：4；待确认缺口数：1
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：调度/batch_scheduler 归 `scheduler`。
- `ai_docs/code_wiki/4. 批量调度与动态Batching.md` — 相关原因：EDS DP 进组契约 — 结论摘要：`AddInferRequests` 写 `attn_dp_group_id`；现网描述为按各 DP 请求数取最小、平局轮询。
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 相关原因：BasicWorkloadBalancer 流程 — 结论摘要：DP 分配在 PP 之前，负载须跨全部 PP 加总；文中「动态负载感知」比代码更泛。
- `ai_docs/code_wiki/4.1. 调度流程与状态机.md` — 相关原因：Batch 分桶口径 — 结论摘要：waiting 用 `forwarding_tokens` 或 `input_tokens` 减 `kv_cached_token_num`，再交 `BalanceReqsAlgo`。
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — 相关原因：DP 是请求级分桶 — 结论摘要：Batch 侧入口是 `BalanceReqsAlgo`，与 EDS balancer 不是同一条代码。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 只改 `BasicWorkloadBalancer::AddInferRequests`；不要改配额/准入、Batch `BalanceReqsAlgo`、`ModelPerfWorkloadBalancer`、`PpBatchDistributor`、头文件公开接口。
- 比较顺序：最少在途条数 → 最少在途剩余 token 和（含本批已分入）→ RR。禁止 `workloads * total_tokens / n`。对非空指针副本 `stable_sort`（token 降序），**禁止原地重排**入参 `requests`。
- 剩余 token 与 Batch waiting 对齐；`[design 补充]` 新请求在 `ResetPrefillingTokens` 之后通常 `forwarding_tokens` 空、`kv_cached=0`，等于 `input_tokens.size()`（≤0 则 1）。不用 `GetRemainingWorkload()`。
- `dp_num==1` 全 0；条数/token 均跨全部 PP 三队列。`[design 补充]` T07 进组期望 `1,2,1,0`，quota 段保持。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- wiki「负载感知」是否已含 token — `[design 补充]` 已用代码确认：`AddInferRequests` 只数三队列 size，不含 token — 影响：实现若误抄 `BalanceReqsAlgo` 会破坏条数硬约束。文档更新留给 reflect。

## D. 供 review 核对的约束清单【必填，可为空】
- Diff 不得出现 `batch_scheduler_balance_reqs_algo.cpp` / `BalanceWaitingReqs` / `ModelPerfWorkloadBalancer::AddInferRequests` 行为改动。
- 新请求不得写入当前条数严格大于「当前最小条数」的 DP。
- 单测须覆盖：条数不平衡时长请求仍填少的一侧（T04）；条数并列时 T2（T05）；配额测试不被进组改动误伤（T07）。
- `[design 补充]` Diff 不得原地 `sort`/`stable_sort` `AddInferRequests` 的入参 `requests`；`basic_workload_balancer.h` 公开接口保持不变。
- `[design 补充]` Diff 不得改 `GetDpSchedulingOrderAndQuota` / `IsRequestAcceptable` / `PpBatchDistributor` / `ModelPerfWorkloadBalancer`。
