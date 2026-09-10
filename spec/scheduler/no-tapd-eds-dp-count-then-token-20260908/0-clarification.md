---
spec_version: "1"
spec_type: change
id: "no-tapd-eds-dp-count-then-token-20260908"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: M
work_type: feature
---

> 复杂度：单子域 `scheduler`、影响面约 1～2 个文件（`BasicWorkloadBalancer::AddInferRequests` + 单测）、无新配置/无跨仓，定为 **M**。改动性质是进组比较键增加「条数并列时的 token 平局」，不新增对外接口。
> 来源：会话口述。混长 ADP 对照实验中 EDS 只按在途条数选 DP，Batch waiting 分桶会带 token；本需求在**不牺牲 EDS 条数均匀**的前提下，让条数并列时追 token 均匀。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）
（次要动机：混长下降低 DP 间 input-token 倾斜，属性能向；主类型仍为 feature）

### B. 目标（goal）
问题：EDS `BasicWorkloadBalancer::AddInferRequests` 只比较各 DP 在途条数（`preprocessing + prefilling + decoding`，跨全部 PP batch），平局 round-robin；新请求自身 token 不参与比较。混长时条数可以接近，token 和会偏。Batch `BalanceWaitingReqs`/`BalanceReqsAlgo` 以 token 贪心为主，存量底是 `running×0.7+waiting` 再折 token，**会让条数让位于 token**，本需求不搬那套。

目标：`dp_num > 1` 时进组同时保住 EDS 条数硬约束，并在条数并列时对齐「token 尽量匀」：
1. 本批非空请求按剩余 token **降序**（等 token 用稳定排序，保持相对到达序）。
2. 逐条只能进入 **当前在途条数最少** 的 DP（口径与现网 EDS 相同）。
3. 多个 DP 同为最少条数时，选 **在途剩余 token 和（含本批已分入）最小** 的组（T2）。
4. 条数与 token 都打平：沿用现网 `next_dp_idx_` round-robin。
5. 分入后该 DP 条数 +1，并把该请求剩余 token 累加到该 DP 的 token 和。
6. 剩余 token 口径与 Batch waiting 打标相同：`forwarding_tokens` 非空用其 `size`，否则 `input_tokens.size()`，再减 `kv_cached_token_num`；结果 ≤0 则记 1。不使用 `GetRemainingWorkload()` / `planning_query_len`。

**结论：EDS 选 `attn_dp_group_id` 仍以在途条数硬约束，仅在条数并列时用在途剩余 token 打平，本批先按 token 降序再分。**

### C. 非目标（non_goals）
- 不在 decode/prefill 运行中跨 DP 挪已绑定请求（不改 sticky `attn_dp_group_id`）。
- 不承诺 decode occupancy / GPU 步占用压到 0.1；进组改动不声称修掉 Batch 上仍存在的 decode 队列深度差。
- 不修改 Batch 路径（`BalanceWaitingReqs` / `BalanceReqsAlgo` / `BalanceADPRequests`）。
- 不修改 `ModelPerfWorkloadBalancer`（进组透传）。
- 不修改 `GetDpSchedulingOrderAndQuota` / `IsRequestAcceptable` / `RecordInflightBatch` 的配额与准入语义。
- 不引入 Batch 的 `workloads[i] * total_tokens / n` 折算，也不把 `running×0.7+waiting` 搬进 EDS。
- 不加新调度配置项；`dp_num == 1` 行为保持全 0。
- 不把本改动扩到 PP `PpBatchDistributor`。

### D. 影响面（impact_surface）
`csrc/batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer.cpp`、`csrc/batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer.h`（若抽出剩余 token 辅助函数）、`csrc/batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer_test.cpp`。
调用方 `EventDrivenScheduleProcessor` 仍只调 `AddInferRequests`，不改调用契约。

### E. 行为不变量（invariants）
- I1：`dp_num == 1` 时每条非空请求 `attn_dp_group_id == 0`。
- I2：`dp_num > 1` 时每条非空请求被写入恰好一个合法组号 `[0, dp_num)`；空指针跳过、不计入负载。
- I3：一次 `AddInferRequests` 结束后，各 DP 在途条数（原在途 + 本批新分入）的 max−min ≤ 1，或等于调用前已存在的条数差被「只填最少组」单调缩小后的结果（不得把新请求分给当前条数严格更多的组）。
- I4：等长请求（剩余 token 全相同）且各 DP 在途剩余 token 随条数同比例时，分组结果与「只比条数 + RR」一致。
- I5：已在途请求不因本次进组改变其 `attn_dp_group_id`。
- I6：`GetDpSchedulingOrderAndQuota` / `IsRequestAcceptable` 行为与改前进组算法解耦，本需求不得改其通过条件。

### F. 功能分支（functional_branches）
- F1：`dp_num == 1` 短路，不排序、不读在途 token。
- F2：空请求列表直接返回。
- F3：条数不平衡（例如 DP0 已有 9 条、DP1 有 8 条）：新请求无论长短都先填 DP1，直到条数并列；期间不看 token。
- F4：条数已并列、在途 token 不同：更长的新请求进入当前剩余 token 和更小的 DP。
- F5：条数与 token 都并列：RR（`get_rr_distance` / `next_dp_idx_`）。
- F6：剩余 token ≤ 0 时按 1 计（与 Batch waiting 打标一致）。
- F7：既有单测 `MultiDpAssignAndQuotaFollowLoadBalance` 的进组期望随 T2 更新，配额段期望保持不变。

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: dp_num=1，多条不同长度请求 AddInferRequests
  expect: 全部 attn_dp_group_id=0
  covers: I1, F1
  check_type: unit
  check_id: BasicWorkloadBalancerTest.SingleDpBatchAssembleRespectsBatchLimits（已有进组断言，保持）
- id: T02
  scenario: dp_num=2，在途条数 0/0，本批两条等长
  expect: 分到两个不同 DP；组号由 RR 决定
  covers: I4, F5
  check_type: unit
- id: T03
  scenario: dp_num=2，在途条数 0/0，本批 token 为 32k 与 300
  expect: 先分 32k 再分 300；两条分到不同 DP（条数硬约束）；不出现两条同组
  covers: I3, F4
  check_type: unit
- id: T04
  scenario: dp_num=2，DP0 已有 1 条在途（剩余 token 大），DP1 条数为 0；本批一条短请求
  expect: 短请求必须进 DP1（条数更少），即使 DP1 若只看 token 也更轻
  covers: I3, F3
  check_type: unit
- id: T05
  scenario: dp_num=2，两侧条数已相同，DP0 在途剩余 token 明显大于 DP1；本批一条长请求
  expect: 长请求进 DP1（T2）
  covers: F4
  check_type: unit
- id: T06
  scenario: 请求剩余 token 计算结果为 0 或负数
  expect: 按 1 参与排序与累加
  covers: F6
  check_type: unit
- id: T07
  scenario: 更新 MultiDpAssignAndQuotaFollowLoadBalance 的进组期望
  expect: 前半进组符合「最少条数，并列比在途 token」；GetDpSchedulingOrderAndQuota 的 small/large quota 顺序与数值保持原断言
  covers: F7, I6
  check_type: unit
  check_id: BasicWorkloadBalancerTest.MultiDpAssignAndQuotaFollowLoadBalance

### H. 资源/硬件约束（resource_constraints）
无额外显存/通信/异构约束。T2 在 `AddInferRequests` 内扫描各 DP 在途请求以累加剩余 token，时间 O(在途条数 + 本批条数)，不加配置、无 fallback。

### I. 回退方案（rollback）
无独立开关。回退方式：还原 `BasicWorkloadBalancer::AddInferRequests`（及配套单测）至只比条数 + RR 的实现并重新编译发布。

### J. 风险备注（risk_notes）
- R1：decode 在途的剩余 token（`forwarding_tokens.size()-kv_cached_token_num`）通常远小于未做完的 prefill。条数并列时，T2 会把新的长 prefill 偏向「decode 较多 / prefill token 较少」的 DP。这是口径选择，不是 occupancy 重平衡。
- R2：条数硬约束下，条数尚未并列时仍会把新请求（含超长）填进条数少但可能 token 更重的 DP。与混长实验中「先保条数」的取舍一致，不能当作 Batch 级 token 均匀。
- R3：现网 wiki 把 EDS `AddInferRequests` 写成泛化「负载感知」，与代码「只数条数」不一致；本需求落地后文档需在 reflect 阶段更新，避免后续误对齐 `BalanceReqsAlgo`。
- R4：既有 `MultiDpAssignAndQuotaFollowLoadBalance` 在等长 incoming、不均衡在途条数下，第 4 条及以后的组号会因 T2 变化，必须改期望而不能当回归金丝雀原样保留。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）
- [x] [BLOCK] 进组策略：条数硬约束 + 并列 T2（含在途剩余 token）+ 本批 token 降序 + 双平局 RR — 已确认
- [x] [?] 剩余 token 口径完全复用 Batch waiting 打标：`forwarding_tokens` 非空则用其 size，否则 `input_tokens.size()`，再减 `kv_cached_token_num`，≤0 则 1。不使用 `planning_query_len` / `GetRemainingWorkload()` — 已确认（按建议）
- [x] [AUTO?] 等 token 时对本批使用 `stable_sort` 保到达序 — 已确认（AI默认 → 是）
- [x] [AUTO?] 不把本改动扩到 PP `PpBatchDistributor` — 已确认（AI默认 → 不扩）

§K 确认完成：4 条确认 / 0 条待定。
