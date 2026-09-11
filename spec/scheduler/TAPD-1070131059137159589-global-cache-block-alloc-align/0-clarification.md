---
spec_version: "1"
spec_type: change
id: "1070131059137159589"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: L
work_type: bugfix
---

> 复杂度：按「影响面模块数」就高定 L——跨 scheduler 调度准入（`global_cache_query_hook`）、configure 配置解析（`schedule_config_parser`）、runtime 投机解码资源估算（`SpeculativeRegistry` 两个 estimator）三处机制面；其余维度（单仓、6 文件 +28/-15 行、无兼容迁移）为 M。
> 来源：TAPD 1070131059137159589 + MR !1988；代码在 ai 开发流程发布前已完成（commit `a7427717`），本文档为回溯补澄清，事实依据取自该 commit 与修复前后运行日志。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）
（次要动机：随修复顺带补齐 `SpeculativeRegistry::Aggregate` 对 `extra_kv_tokens` 的缺失累加，并统一 hook 与 backend 的 block 分配口径，属同一根因链）

### B. 目标（goal）
修复 PD 分离（pd_v2 Decode 走 `GlobalCacheQueryHook` fast-path）与投机解码（DSpark / MTP）叠加场景下 **KV block 预留量计算错误**的问题。三个互相叠加的缺陷：

1. **hook 与 backend 分配口径不一致**：`GlobalCacheQueryHook::PrepareRequest` 旧实现用 `seq_token_num + runtime_config.mtp_step_num` 计算 `req_step_block_num`，而 backend `ProcessPrefillingQueue` / `ProcessDecodingQueue` 用 `GetMaxRequiredTokenNum`（= `token_num + extra_token_capacity`）并额外加 `req->draft_tokens.spec.size()`。两侧口径不一致导致 pd_v2 Decode 准入预留与 Prefill/backend 实际用量错位，KV 跨节点传输可能错位甚至卡死。
2. **`SpeculativeRegistry::Aggregate` 漏加 `extra_kv_tokens`**：`Aggregate` 只累加 `extra_decode_tokens_per_req` / `workload_multiplier` / `extra_token_capacity`，`total.extra_kv_tokens` 恒为 0——调用方（hook）即使正确取 `extra_kv_tokens` 也拿到 0，block 预留偏小。
3. **DSpark / MTP estimator 双重计数**：两个 estimator 都以 `cfg.mtp_step_num > 0` 为唯一门槛，而 DSpark 复用 `mtp_step_num` 代理 `dspark_block_size`，导致纯 MTP 模型上 DSpark estimator 误报、DSpark 模型上 MTP estimator 也贡献，`Aggregate` 把两者求和后资源预算双计（实测 `dspark_block_size=5` 时 `extra_token_capacity = 5 + 4 = 9`，应为 5；`workload_multiplier` 同理 5+5=10）。

修复目标（与 commit `a7427717` 一致）：
- hook 分配口径对齐 backend：`GetRequestStepBlockNumber(req_id, seq_token_num + req->draft_tokens.spec.size() + extra_kv_tokens)`，其中 `extra_kv_tokens` 取自 `SpeculativeRegistry::Aggregate(config_)`，不再读 `runtime_config.mtp_step_num`。
- `Aggregate` 补上 `total.extra_kv_tokens += profile.extra_kv_tokens`。
- estimator 互斥：`BatchSchedulerConfig` 新增 `dspark_block_size` 字段（parser 从 `ModelConfig::dspark_config.dspark_block_size` 折入）；`DSparkEstimateProfile` 门槛加 `cfg.dspark_block_size > 0`，`MtpEstimateProfile` 门槛加 `cfg.dspark_block_size == 0`。

范围边界：不改 `ContinuousBatchingBackend` / cache_manager 分配实现；不改对外配置语义（`dspark_block_size` 为 parser 内部新增派生字段）。

**结论：对齐 GlobalCacheQueryHook 与 backend 的 KV block 预留口径（extra_kv_tokens + draft_tokens.spec），修复 Aggregate 漏加 extra_kv_tokens 与 DSpark/MTP estimator 双重计数，使投机解码下 PD 两侧 block 分配一致且资源预算不再虚增。**

现场依据：
- 现象摘要：DSpark（`dspark_block_size=5`）模型上 `SpeculativeRegistry::Aggregate` 算出 `extra_token_capacity=9`（期望 5）；修复前 hook 侧 `extra_kv_tokens` 恒为 0（Aggregate 漏加），`req_step_block_num` 口径与 backend 不一致。
- 触发条件：`setting.connector.backend=v2`（pd_v2）+ DSpark 或 MTP 任一启用（`mtp_step_num > 0`）。纯 MTP 模型同样受缺陷 3 影响（DSpark estimator 误报），缺陷 1/2 影响所有走 hook fast-path 的 pd_v2 请求。
- 现场材料：commit `a7427717`（MR !1988）；修复后引擎日志（2026-09-07）`GetMaxRequiredTokenNum: token_num=3066 extra_token_capacity=5` 证实双计已消除；executor 日志证实 `AllocateRequestBlocks` 与 `GetRequestStepBlockNumber` 口径回读正常。修复前 `extra_token_capacity=9` 的观测来自 2026-09-04 会话分析（dspark_block_size=5 → DSpark 5 + MTP 4）。
- 与已知模式的关系：ai_docs `4. 批量调度与动态Batching.md`、`6.1. 缓存管理器与复用.md`、`9.2. 全局缓存与LinUCB路由.md` 有调度/cache/全局缓存相关内容，但均未记载 SpeculativeRegistry estimator 聚合机制与本次口径问题（见 0-context-snapshot §C）。
