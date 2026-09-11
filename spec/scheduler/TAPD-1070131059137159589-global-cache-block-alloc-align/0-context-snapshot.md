## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4（另有无命中的关键机制，见 §C）
- 关键结论数：4；待确认缺口数：3
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- ai_docs/code_wiki/4. 批量调度与动态Batching.md — 相关原因：调度准入与每步 block 预留的总体流程 — 结论摘要：调度每步按 `GetRequestStepBlockNumber` 预留增量 block，多入口（hook fast-path / backend fallback）必须同口径。
- ai_docs/code_wiki/4.2. 调度策略与负载均衡.md — 相关原因：event-driven backend 的 quota / IsRequestAcceptable 口径 — 结论摘要：`max_required_token_num` 依赖聚合的投机资源信息，口径错误会传导到准入判断。
- ai_docs/code_wiki/6.1. 缓存管理器与复用.md — 相关原因：`GetRequestStepBlockNumber` 的 input_blocks + mtp_blocks 计算 — 结论摘要：块数按 input 与投机 lookahead 分别向上取整后求和，入参 token 数偏小会直接少留块。
- ai_docs/code_wiki/9.2. 全局缓存与LinUCB路由.md — 相关原因：GlobalCacheQueryHook 所在的全局缓存链路 — 结论摘要：hook fast-path 是 pd_v2 下 block 分配的单一所有者，其口径即准入口径。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 投机解码资源预算唯一来源是 `SpeculativeRegistry::Aggregate(BatchSchedulerConfig)`；任何 block/token 预留计算必须取聚合值（`extra_kv_tokens` / `extra_token_capacity` / `workload_multiplier`），禁止直接读 `runtime_config.mtp_step_num`。
- `GlobalCacheQueryHook::PrepareRequest` 的 block 计算口径必须与 `ContinuousBatchingBackend::ProcessPrefillingQueue` 完全一致（`seq_token_num + draft_tokens.spec.size() + extra_kv_tokens`），pd_v2 两侧不一致会导致 KV 传输错位/卡死。
- `Aggregate` 对每个字段做全量累加，新增 SpeculativeResourceProfile 字段时必须同步加入累加列表（本次 `extra_kv_tokens` 即为漏加反例）。
- DSpark 与 MTP 在模型层互斥：estimator / decoder 创建两处都必须按 `dspark_block_size` 与 `mtp_step_num` 的组合判断，不能只看 `mtp_step_num > 0`（它是 DSpark block_size 的代理值）。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- SpeculativeRegistry 反向静态注册机制（estimator 在静态初始化期注册、Aggregate 求和）ai_docs 无记载 — 假设：新增投机方法时须在 adapter 内静态注册 estimator 并保证 TU 被链接 — 影响：漏注册则该方法的资源预算静默为 0。
- `BatchSchedulerConfig::dspark_block_size` 仅作"DSpark 是否生效"的非零门使用（parse 期取值可能早于 `UpdateModelConfig` 的 mtp_step_num 覆盖，数值可能过期）ai_docs 无记载 — 假设：不将其作为数值参与计算 — 影响：若未来有人按数值使用会引入偏差。
- backend `GetAggregatedSchedulingInfo` 中 `info.extra_kv_tokens = workload_multiplier`（continuous_batching_backend.cpp:77）疑似应为 `spec_profile.extra_kv_tokens`；当前两字段数值恒相等故无实际影响 — 假设：维持现状不动，后续单独确认 — 影响：若未来某 estimator 使两字段分离，decode 侧 extra_kv_tokens 会取错值。

## D. 供 review 核对的约束清单【必填，可为空】
- hook 的 `req_step_block_num` 计算必须含 `req->draft_tokens.spec.size()` 与聚合 `extra_kv_tokens`，不得回退到 `runtime_config.mtp_step_num`。
- `SpeculativeRegistry::Aggregate` 必须累加 `extra_kv_tokens`。
- `DSparkEstimateProfile` 门槛须为 `mtp_step_num > 0 && dspark_block_size > 0`；`MtpEstimateProfile` 门槛须为 `mtp_step_num > 0 && dspark_block_size == 0`（二者互斥，任何 cfg 下至多一个贡献）。
- `BatchSchedulerConfig::dspark_block_size` 由 parser 从 `ModelConfig::dspark_config.dspark_block_size` 折入，DSpark 关闭时为 0。
