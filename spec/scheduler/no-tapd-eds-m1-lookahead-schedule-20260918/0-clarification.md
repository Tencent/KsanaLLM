---
spec_version: "1"
spec_type: change
id: "no-tapd-eds-m1-lookahead-schedule-20260918"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: L
work_type: bugfix
---

> 复杂度：单子域 `scheduler`，但触及 EDS 组批/发射两道门、`M=1` 与 `M>1` 分档、以及回包 TTFT 记账，约 3～5 个文件；按改动性质定为 **L**。不改 executor build-ahead / ModelInput，不改 Batch。
> 来源：会话口述。用户确认：无 TAPD；`work_type=bugfix`；子域 `scheduler`；现场 `max_pp_batch_num_ == 1`。本文件为 **clarify --redo revision 2**（2026-09-18）：作废 r1「门口人优先 + `M=1` 不 Retire」。组批仍是 **prefilling 队头顺序**（与 kujoucai 前一致）；单 PP 下队头常常是当前在途 prefill 的续块，这是队列结果，不是「续块优先于门口人」的新策略。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）
（次要动机：中间 8k 回包误记 TTFT；主类型仍是合入 BA 后 `M=1` 丢掉原 EDS 的队头 lookahead 组批）

### B. 目标（goal）
修 **EDS 在 `max_pp_batch_num_ == 1` 下，split-fuse prefill 续块无法在 GPU 在途时被组进下一拍，回包后才现组，GPU 空一截**；并修 **中间 8k 回包误盖 `first_token_time_us`**。

- **实际**：kujoucai build-ahead（`8e55dd9c`）做了三件相关的事：① `RunScheduleForBatches` 用 `pipeline_depth_ >= M` 挡住整段 `Schedule()`；② `ProcessPrefillingQueue` 新增 `HasInflightTask` **硬跳过**（改前没有），在途请求连组批都不进；③ EDS 才有 `NotifyNextPPMultiBatch` + `RetireChunkedReqs`。`M=1` 没有邻格，①+② 叠加后 chunk N 在 GPU 时 chunk N+1 既不组也不发，回包才从头组批 → 续块之间空拍。回包路径 `ContinuousBatchingBackend::UpdateWithGenerationResult` 在 `UpdateAfter` 成功后**无条件** `NotifyStep()`；`M=1` 若不再 Retire，中间块 `infer_stage` 仍是 `kContext` 也会盖章，TTFT 落在第一块 8k，后面的 prefill 进 ITL/TPOT。
- **期望（对齐 kujoucai 之前的 EDS 组批规则，不是新发明「续块优先」）**：
  - **组批仍按 `prefilling_reqs` 队头往下走**，和改前一样。`M=1` 时不要用 `HasInflightTask` 把队头这条在途 prefill 从队列里抠掉。因此 GPU 在算 chunk N 时，下一拍 `Schedule()` 从队头取到的往往就是它的续块，写入 Reset 后的格并 `StampOnce`。若队头是别人、8k 还塞得下，别人照样进——没有「续块 vs 门口人」二选一策略。r1 错在硬跳过队头 inflight，等于让后面的人插队占 8k。
  - **组批与发射是两道门。** 发射仍 pending：`IsLaunchable(max_depth=1)` 看到格子里还有 inflight 就不发；`pipeline_depth_ >= M` 也不发第二份 SO。回包清掉 inflight 后，已组好的下一拍立刻发，不要再空等一轮完整组批。
  - **不要**把「GPU 未回就把下一份 SO 丢上 GPU」当成目标（那是旧 `kMaxPipelineDepth=2` 给「格子里没人 inflight」时再挂一份，与续块 pending 不是一回事）。不空拍 = 计划已在、回包即发。
  - **`M>1` + decode build-ahead 不回退**：decode 侧「有 inflight 仍可再组一步」不动；prefill 硬跳过 + Dispatch 后 Retire、续块进邻格，保留。
  - **TTFT**：中间 split-fuse 块（仍 `kContext`）不得 `NotifyStep`；首字打在最后一块 prefill 真正 sample 出 token 之时。对齐 Batch 的 `infer_stage != kContext` 门。
- **修复目标**：
  - `M==1`：depth 满仍 `Schedule()`；prefill **不因** `HasInflightTask` 跳过（硬跳过只在 `M>1` 保留，避免 BA 下 `IsLaunchable(2)` 把续块当 decode 双 inflight 发出去）。
  - 发射门保持：`TryBuild` 的 `IsLaunchable` + `pipeline_depth_ >= M`；`M=1` 在途 SO 仍最多 1 份。
  - EDS 回包对 `kContext` 跳过 `NotifyStep`。不靠「`M=1` 不 Retire」来碰 TTFT。
  - 不改 executor BA、不改 `P`/`M` 推导、不改 Batch、不改 decode 准入。
- **范围外**：`M=1` 同时挂两份已发射 SO；prefill 走 decode 式 `max_depth=2` 双 inflight；把队头 inflight 抠掉让后面的人插队（r1）；另做一套「续块优先于队头」的特殊排序；executor ModelInput / token 环；分桶；Batch `enable_async`；PD 分离叠加。

**结论：`M=1` 恢复 kujoucai 前的队头组批（在途 prefill 仍可被队头扫到，单 PP 下常见结果就是续块进下一拍），发射因 inflight/`M` pending；`M>1` 的 Retire+硬跳过与 decode BA 不回退；中间 8k 不记 TTFT。**

现场依据：
- 现象摘要：显式 `max_pp_batch_num: 1` 的 EDS 上，队头的 split-fuse 续块在 GPU 在途时组不进去，回包后才组，GPU 空一截；中间块回包会把 TTFT 打在第一块 8k 上。r1「跳过 inflight、门口人占 8k」不是原 EDS，作废。
- 触发条件：EDS + **`max_pp_batch_num_ == 1`**（用户现场如此配置；含 BA 开着但被显式 `M=1` 压死）。关 BA 未写键、自动 `M=P=1` 同源。合入点：build-ahead `8e55dd9c`。`M>1` 不是本回归。
- 现场材料：会话对照 kujoucai 前后 diff——改前 `ProcessPrefillingQueue` 无 inflight 硬跳过，launch 后立刻再 `RunScheduleForBatches()`，`IsLaunchable()` 默认 depth=1 使续块 pending；改后硬跳过 + depth 焊在 `M` 上。Batch 已用 `kContext` 跳过 `NotifyStep`。 [待定] 空拍/TTFT 的 access log 分位数、任务/Pod、完整 yaml。
- 与已知模式的关系：`ai_docs` 写清 `pipeline_depth_` 上限是 `M`（在途 SO）、`IsLaunchable(max_depth=1)` 要求无 inflight 才能 launch，**未写**「`M=1` 组批可与 GPU 重叠」以及「中间 prefill 不得 NotifyStep」。build-ahead 澄清曾把「已能异步形成调度计划」当前提；本单是该前提在 `M=1` + prefill 硬跳过下被焊死，外加 EDS 回包缺 Batch 那道 TTFT 门。
