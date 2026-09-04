---
spec_version: "1"
spec_type: change
id: "no-tapd-forwarding-tokens-incremental-transfer-20260902"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: XL
work_type: perf
---

> 复杂度：按「影响面模块/文件数（engine/executor/runtime 共 3 模块、8 文件 ≥6）」与「IPC 序列化数据格式变更（sampling_result 线格式 + patch offset 语义）」两维度就高定为 XL；其余维度（单子域、单仓单人闭环、无兼容迁移负担）均为 M。
> 来源：会话口述——基于已合入的 commit 2f4d052f（增量传输）/ b94af43f（单测）/ e731af2d（world_size>1 修复）追溯澄清。

### A. 工作类型（work_type）【必填，先于目标】
`perf` — 性能优化（吞吐/时延/资源，默认不改对外语义）
（次要动机：修复增量路径在 world_size>1 下的传输缺陷，随本 perf 改动一并交付）

### B. 目标（goal）
优化对象为 PD 分离（multi-scheduler 协同）下 scheduler→executor 的 `InferRequestPatch` IPC 传输路径：基线是每个调度步全量序列化传输 `forwarding_tokens`（随生成/MTP/DSpark 推进线性增长，原代码 TODO 明示「transfer full ... change to incremental later」），且 `SamplingOutput::sampling_result` 以 `vector<int>` 承载、需 `GenerationResult` 序列化/反序列化往返拷贝；目标为 patch 只传 offset+delta 增量（executor 侧按 offset 合并，offset==0 为全量替换）、`sampling_result` 直接承载 `GenerationResult` 以消除往返拷贝。范围边界：`kv_cache_blocks`/`swa_kv_cache_blocks` 维持全量传输（不做增量）；不改对外 API 语义；含 world_size>1 下同一 `ScheduleOutput` 双路径序列化（本地 dispatch + 分布式发送）导致 `forwarding_tokens_synced_num` 重复推进、第二次起 delta 丢失的缺陷修复（`SnapshotTransferState` 一次快照 + 序列化幂等）及配套单测。基线/目标指标：[待定]（commit 未附 benchmark 数据）。**结论：scheduler→executor 的 patch 传输从每步全量 `forwarding_tokens` 改为 offset+delta 增量同步，并消除采样结果冗余序列化往返，不改对外语义。**
