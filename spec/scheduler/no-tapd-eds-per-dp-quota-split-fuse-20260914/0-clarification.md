---
spec_version: "1"
spec_type: change
id: "no-tapd-eds-per-dp-quota-split-fuse-20260914"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: L
work_type: bugfix
---

> 复杂度：单子域 `scheduler`，但影响面扩到 EDS 准入（backend 组 batch）+ 既有 balancer 豁免 + 单测，约 3～5 个文件；按影响面定为 **L**。不改 executor 池容量、不改 Batch。
> 来源：会话口述。`--redo`（2026-09-15）：同一账单纳入 8/8 compressor 槽耗尽。配额半边（方案 A、dp=2）保留。
> 已排除：抬 `large_quota`；裁块让两 DP 同一步都满配 prefill；放大 compressor 池；`RetireChunkedReqs` 时 Free 槽；回退配额豁免来「避免 Alloc」；`dp>=3` 公平上界；Batch 代码；`ModelPerfWorkloadBalancer`；0908 进组。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）
（交叉动机：混长 TTFT 对齐 Batch、过载可跑完；主类型仍为 bugfix）

### B. 目标（goal）
**结论：EDS 必须同时满足两件事。(1) Token：`dp_num > 1` 时，一块原子 split-fuse chunk 只要全局 `max_step_token_num` 还塞得下，不得因 per-DP 配额被整块拒绝。(2) 槽：EDS 的本步 batch 名额口径与 Batch 对齐 count-once——有 KV 的续块仍占名额，同一条不 Increment 第二次；不靠回退 (1) 来躲 (2)。「已 Alloc、未 finish/recompute 的 `req_id` 数不超过 compressor 池容量」是最终要保住的运行时不变量，但它不由本单代码单独保证（本步口径不覆盖上一步已 Alloc、本步未被调度的存活请求，Batch 同此），兜底由 8/8 人工压测确认。**

本单两段因果，必须一起上：只合 (1) 时 0.7/1/1 对齐、8/8 从「慢但活着」变成 assert 拆服务。

#### (1) Token：per-DP 配额 vs 原子 chunk（原目标，保留）

实际（改前）：`dp_num>1` 时 `large_quota = max_step/dp`（12288/2=6144）。非空 DP 上 `running + per_dp > limit` 即拒。先 decode 再 prefill，路上有 decode → 8192 进不去。空 DP 豁免、`dp_num==1`、Batch 全局共享预算均无此门。

期望（方案 A，已实现于工作区、尚未作为本 --redo 的最终合入）：

- 单条 `per_dp_step_token_num > step_token_limit` 时跳过 per-DP，只受全局 `max_step_token_num`。
- 未超限的短请求 / 末块仍受 per-DP。
- 射程 **`dp_num == 2`**。`dp>=3` 下豁免无累计上界、单 DP 可连吃多块，**本单仍不修**。
- 不保证两 DP 轮流吃 8k。

#### (2) 槽：本步 batch 名额 vs compressor 生命周期（本次扩入）

实际（(1) 合入后 8/8）：

- 池子启动按 `max_batch_size * max_pp_batch_num` 配死（`deepseek_v4_compressor_slot_resource.cpp` Init）。`pp=1`、`max_batch_size=128` → 全进程 128 槽。第 129 个不同 `req_id` `Alloc` → `KLLM_CHECK`：`free_slot pool exhausted (in-flight=128)`。executor 子进程 assert，父进程 SIGCHLD（signal 17）拆服务。
- 账 A：EDS `GetRunningReqNum()` 每步从 0 组 batch，满 128 拒新人；step 结束归零。中间块 `RetireChunkedReqs` 人回 `prefilling_reqs`，本步名额释放。
- 账 B：`InflightResourceManager` 第一次进 `executor_running_reqs` 时 `Alloc`，只在 `finish_req_ids` / `recompute_req_ids` 时 `Free`。中间块槽不还。
- Batch 用 `split_fuse_holding_req_num_`（waiting 里 `kv_cache_blocks` 非空）+ `holds_batch_slot` count-once 把两本账焊住：续块不占第二个名额，也不允许 128 decode 把它们挤掉。EDS 没有这本预留。
- 改 (1) 之前 8/8 能跑，是配额 bug 的副作用：有 decode 的 DP 拒 8k，waiting 里是还没第一次 forward 的长请求，没有槽；batch ≈ ≤128 decode，槽占用 ≈ 128。

期望：

- 不改池容量，不在 `RetireChunkedReqs` 里 Free（下一块还要用同一 slot）。
- EDS 对齐 Batch count-once（用户确认）：已开算 / 有 KV 的续块仍占对槽池的名额；本步进组时同一条不 Increment 第二次。曾走过「预留 + 准入再 Increase」对同一续块计两次、续块把自己挡在门外的死锁，**禁止抄那版**。
- 代理量与 Batch 一致：`kv_cache_blocks` 非空 ⇔ 已至少跑过一步 ⇔ 已 Alloc（split-fuse 续块）。精确插入点（backend 哪一层、是否单独计数器）留给 `/ai-design`。
- 新 `req_id` 在**本步名额**已满时拒入或延后。口径为「续块 seed + 本步新准入的非续块 ≤ `max_batch_size`」，与 Batch `step_batch_size` 同构，不含 `max_pp_batch_num` 因子（pp>1 时每个执行槽各自受 `max_batch_size` 约束，聚合上界由槽数隐式给出）。
- **放行条件**：该口径不覆盖「上一步已 `Alloc`、本步因 inflight 未被调度」的存活请求（Batch 靠抢占把两者拉近，EDS 的跳过是非抢占的）。因此单测通过**不等于**本单可合入，必须人工跑一次 8/8 过载确认不再 assert；若仍 assert，回 `ai-design --redo` 扩 seed 口径。
- 0.7 / 1/1 的 token 豁免不得回退。

#### 现场依据

- 现象摘要：
  - Token：EDS `dp>1` + chunk > `large_quota` + 路上有 decode → 8k 整块拒入；`dp=1` / Batch 无此现象。
  - 槽：8/8 两次必现 `CompressorSlotResource: free_slot pool exhausted (in-flight=128)`；心跳 `decoding_req_num=128`、`waiting_req_num` 一百多、KV 约 12–19%。排除 OOM、KV 满、watchdog。
- 触发条件：`dp_num>1`、`split_fuse_token_num=8192`、`max_step_token_num=12288`、`max_batch_size=128`、`max_pp_batch_num=1`。Token 洞在 1/1 即现；槽洞要过载把「已 Alloc 续块 + 满编 decode」推过 128。
- 现场材料：
  - Token 对照（左 EDS / 右 Batch；「这场」EDS 带本单豁免，Batch 带独立 TTFT 停表修，两列不是同一处代码）：

    | 指标 | 0911 修前 | 这场（仅 (1)，未修槽） |
    |---|---|---|
    | 0.7 QPS | 0.699 vs 0.699 | 0.699 vs 0.699 |
    | 0.7 Median TTFT | +22%（0.31 vs 0.26s） | −5.1%（0.33 vs 0.35s） |
    | 0.7 P99 TTFT | +438%（4.43 vs 0.82s） | +6.2%（2.36 vs 2.22s） |
    | 1/1 QPS | −11%（0.89 vs 1.00） | 打平 0.998 vs 0.998 |
    | 1/1 Avg TTFT | 28.5s vs 0.36s（排队，废） | 0.398 vs 0.398 打平 |
    | 1/1 P99 TTFT | 262s vs 1.41s（废） | +6.8%（2.36 vs 2.21s） |

    归因：EDS 积压消失 = (1)。Batch P99 升高 = 旁支停表口径，不是本单。残留 ~0.15s 两档同值 = dp=2 一步一块 + 先扫先得。
  - 槽：8/8 两次同一 assert；任务号 / yaml / pod `[待定]`。
- 与已知模式的关系：
  - `ai_docs` 把 per-DP 写成调度公平，**未见**「quota < chunk 饿死」；**未见**「compressor 池 vs 本步 batch 两本账」。
  - pd_v2 的 `in_flight_admitted_` 管 KV 预占，不是 compressor 槽；本单不复用那套集合（用户未选）。
  - Batch `holds_batch_slot` 是要对齐的实现；其错误的「预留+Increase」死锁版（`no-tapd-dsv4-adp-wo-a-assert` 澄清记载）是反面教材。
  - 0908 进组、Batch TTFT 停表都不是本问题。
