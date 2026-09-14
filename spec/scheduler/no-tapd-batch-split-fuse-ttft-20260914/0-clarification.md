---
spec_version: "1"
spec_type: change
id: "no-tapd-batch-split-fuse-ttft-20260914"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: M
work_type: bugfix
---

> 复杂度：单子域 `scheduler`、影响面约 1 个文件（`ContinuousBatchingStrategy::UpdateRunningRequests`），纠正 TTFT 打表时机，无新配置/无跨仓，定为 **M**。
> 来源：会话口述。对照实验与代码走读确认：无 PD、`max_pp_batch_num=1` 时，长文本 split-fuse 下 Batch 与 EDS 的 TTFT 口径不一致。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）
（次要动机：对比实验里 Batch P99 TTFT 偏乐观；主类型仍为口径错误，不是调度性能优化）

### B. 目标（goal）
修 **Batch 调度在 split-fuse 多块 prefill 下提前停 TTFT 表**。

- **实际**：`first_token_time_us` 只在 `InferRequest::NotifyStep()` 里 `StampOnce` 一次。Batch `UpdateRunningRequests` 对本步 GPU batch（`generation_output.reqs`，含仍在 `waiting_queue` 的中间块）收尾时，只要请求未结束就 `NotifyStep()`。中间块 `UpdateAfterInflightTaskFinished()` 因 `IsSplitPrefillStep()` 清空 `generated_tokens`，`infer_stage` 仍为 `kContext`，但照样打表。TTFT = arrive → **第一块 prefill 结束**（time-to-first-chunk）。后续块再 `NotifyStep` 不改时间；缺口时间进 TPOT / E2E。
- **期望**：与字段注释 `first decoded step observed` 及 EDS 对齐。EDS 中间块 `UpdateAfter` 返回 false 后 `continue`，到不了 `NotifyStep`；末块转 `kDecode` 并写入第一个生成 token 才打表。TTFT = arrive → **第一个真 decode token**。
- **修复目标**：Batch 中间块不再调用 `NotifyStep`。约定：`infer_stage == kContext` 视为尚未进入 decoded step（`UpdateAfter` 只在非 `IsSplitPrefillStep` 时置 `kDecode`）。末块 / decode 仍 `NotifyStep`。不改切块、准入、KV、EDS 收尾循环。
- **范围外**：PD Prefill 路径 `GroupRole::PREFILL` 下提前 `NotifyStep`；EDS（口径已正确）；`max_pp_batch_num`；waiting 塞批的 `break`/`continue`（那是 waiting 不是停表）。

**结论：长文本一旦被切成多块，Batch 必须在末块（`infer_stage != kContext`）才停 TTFT；第一块不得 `NotifyStep`。**

现场依据：
- 现象摘要：无 PD 对照下，prompt 大于 `split_fuse_token_num`（实验约 8k）时 Batch P99 TTFT 明显小于 EDS；E2E P99 可打平。L1（32k+、wait≈0）仍差几倍，符合「少算 (N−1) 块 prefill」。短请求单块时两边都在唯一一块打表，口径一致。
- 触发条件：`split_fuse_token_num > 0` **且** 本步剩余未缓存 prefill `> split_fuse_token_num`。仅开开关但请求不够长不会切块，不会误停表。`max_pp_batch_num=1` 仍复现（Batch 此时不 `RetireChunkedReqs`，分叉在「false 之后有没有 continue」之前就已因无条件 `NotifyStep` 打表）。必现，可用单条长 prompt 复现。基线分支 `local_upstream_master` @ `aea19294`。
- 现场材料：对照实验 P99 分档（T1/L1 等）与代码走读（`continuous_batching.cpp` 收尾循环、`NotifyStep`、`IsSplitPrefillStep`）。无 Venus/Pod 号。[待定] 线上实例与完整 yaml 副本。
- 与已知模式的关系：`ai_docs` 有 `split_fuse_token_num` 配置说明，以及 PD/LinUCB 的 TTFT **预算**；**未见**「中间块 `NotifyStep` 提前 `StampOnce(first_token_time_us)`」的同类条目。
