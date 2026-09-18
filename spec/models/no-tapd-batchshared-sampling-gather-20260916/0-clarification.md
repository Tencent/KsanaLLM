---
spec_version: "1"
spec_type: change
id: "no-tapd-batchshared-sampling-gather-20260916"
status: draft
subdomain: models
cross_subdomains: [cache_manager, scheduler]
complexity: L
work_type: perf
---

> 反写说明：本澄清由分支 `kunlun-gptmoe-opt-0916` 相对 `master` 的 8 个提交（`497c0c86c..590ccb0bc`，18 文件，+414/-43）回溯，描述**已落地行为**，不是待开发需求。复杂度按「跨 2~3 子域 + 新增分支逻辑 + 影响面文件数（18，约半数为测试适配）」定为 L（影响面文件数维度触及 XL，按 batch-shared 先例声明于顶部）。

### A. 工作类型（work_type）【必填，先于目标】
`perf` — 性能优化（吞吐/资源，不改对外语义）

次要动机：bugfix（prefix + batch_shared 冲突修复，`666169cc9`）与 refactor（`sampling_token_num` / `own_logits_row_num` 字段拆分，`5d87f0dd2`）。主类型 perf——核心收益是把 BatchShared 去重范围从 hidden 态延伸到 lm_head / softmax / 采样 logits buffer，省掉共享前缀行的大矩阵投影与 softmax 计算。

### B. 目标（goal）

问题：master 上 BatchShared（yaml `enable_intra_batch_prefix_cache`）只去重 hidden 态——`CommonModel::LmHead` 前把 dedup 布局 restore 回 full 布局（D2D memcpy + `GatherFirstDimLayer`），lm_head 投影与 softmax 仍按 full 行数计算；批内共享前缀（如相同 system prompt 的打分请求）在大 vocab 下是显著冗余计算。

**把 dedup 布局贯穿 hidden → lm_head → softmax → 采样 buffer：共享前缀不占 logits 行，采样输出阶段通过 `shared_req_ids` 从源请求 gather 概率行与结果 token，对外行为（打分 logits、生成 token）不变。**

配套改动（与优化一体，保证正确性）：

1. **字段拆分**：`sampling_token_num`（逻辑输出位置数：打分请求 == `logits_custom_length`、普通生成 == `kStepGenerateTokenNum`+draft，**永不收缩**——全复用共享前缀的请求若收缩到 0 会导致 `sampling_result_tokens` 空断言失败）与 `own_logits_row_num`（BatchShared 去重后的物理 logits 行数，`logits_offset` 按它累加），在 `ExecutorInferRequest` / `ForwardRequest` / `SamplingRequest` 三级同步引入。
2. **BatchShared 激活判据前置**到 `ModelBuilder::ReorderInferRequests`（batch 级单点决策，收缩前执行）：input-refit 活跃（token 下标漂移与 dedup 布局不自洽）或「打分 + 非打分混合批」（普通生成请求 logits 区只含 last token 行，作共享源会让消费端 gather 落空）→ 清空全批 `shared_req_ids`，全链路自动退化为 full 布局。
3. **采样 gather**：`Sampler::CopyProbsOutput` 对共享位置按 `row = src.logits_offset + (index - src_shared)` 从源请求 gather 概率行（列/目标 token 恒用本请求 ground-truth）；`CopyProbsOutputToRequests` 按同口径登记结果 token，产出恰好 `logits_custom_length` 个。
4. **冲突修复**：`UpdateRunningRequests` 在 context 阶段结束后清 `shared_req_ids`（decode 期 stale shared_r 会破坏 own_token_num 布局）；`enable_batch_shared` 时配置期强制 `min_flexible_cache_num=0` + warning（IntraBatchPrefixCaching 与 flexible cache 的 token indices 会漂移）。
