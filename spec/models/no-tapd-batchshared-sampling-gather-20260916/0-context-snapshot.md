## 0. Summary Card【必读】
- 检索是否命中：是（BatchShared 既有知识 + 采样/执行器文档，但均描述本分支之前的旧行为，部分已被改写）
- 命中文档数：4
- 关键结论数：6；待确认缺口数：3
- 最近一次更新阶段：clarify（反写：代码已在分支实现，未经 design/go/verify/review）

## A. 检索到的相关文档【clarify 起草】
- `spec/cache_manager/TAPD-1070131059124249254-batch-shared/0-clarification.md` — 相关原因：BatchShared 本体（上游 feature） — 结论摘要：Trie 批内前缀去重，gather/restore 三处对称点（embedding after / attention before+after / LmHead before）；本分支改变其中 LmHead 一处
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` §6 — 相关原因：BatchShared 机制真源 — 结论摘要：§6.3 gather/restore 对称模式与 §6.4 互斥约束均被本分支部分改写（见 §C）
- `ai_docs/code_wiki/5. 执行器与采样解码.md` — 相关原因：采样链路组装 — 结论摘要：`BuildSamplingRequest` 透传 `sampling_token_num`/`logits_offset`；本分支新增 `own_logits_row_num`/`shared_req_ids` 双口径
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 相关原因：`BuildModelInput`/`ReorderInferRequests` — 结论摘要：重排序后重置 `logits_offset`；本分支在此新增 BatchShared 激活判据与 own 行数计算

## B. 关键结论（供 go 编码遵守）
- `own_logits_row_num` 的**三处口径必须一致**：model_builder 收缩计算（`ComputeExecutionSamplingTokenNum`）/ model_input dedup 行登记（`dedup_row_offset`）/ sampler buffer 索引（`bs`、容量检查、topK/topP/temperature、repetition penalty）；漂移由 `PrepareInputIds` 收尾断言兜底（registered rows == `total_sampling_token_num_` == Σ own_logits_row_num）
- `sampling_token_num` 是逻辑输出位置数（打分请求 == `logits_custom_length`），永不被 BatchShared 收缩——全复用共享前缀的请求 own==0，但结果 token 仍要产出 `logits_custom_length` 个
- `shared_req_ids`（逐共享前缀 token 的源请求 id，已拍平，共享段为连续前缀 `[0, size())`）是三处消费者（model_builder own 收缩 / model_input shared_r 行登记 / sampler gather）的**唯一判据来源**；清空即全链路退化为 full 布局
- 采样 gather 行号换算：共享位置 `row = src.logits_offset + (index - src_shared)`；成立前提：① 源请求 logits slice 单一连续自 0（`is_valid_source` 校验）② `index >= src_shared`（R4：trie 节点创建者语义，源请求把 index 当自有位置计算）
- `req_id_to_index_` 仅在本批 any_shared 时构建（一次 O(bs) 扫描 + reserve），非 batch-shared 步零额外哈希开销；**源请求可能排在本请求之后**，必须在 gather 前建完整映射；`CopyProbsOutputToRequests`（后调用）复用该映射
- decode 期 `shared_req_ids` 必须为空——`UpdateRunningRequests` 在 context 阶段结束后清空，否则 stale shared_r 破坏 decode 的 own_token_num 布局（`666169cc9`）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- code_wiki `6.1` §6.3 仍描述 LmHead（before）restore——本分支已删除该 restore，dedup 布局贯穿 lm_head/softmax/logits，恢复点移到采样阶段；文档过时 → ai_docs 更新建议 #1
- code_wiki `6.1` §6.4 仍描述 flexible caching / input refit 互斥在 `PrepareBatchShared` 批次期拦截——本分支改为：input refit 在 model_builder 批次级拦截（清空全批 shared_req_ids）、flexible cache 在配置期强制 `min_flexible_cache_num=0`；文档过时 → ai_docs 更新建议 #2
- code_wiki `5` / `5.1` 仍描述采样透传 `sampling_token_num` 单一口径、`ReorderInferRequests` 仅重置 logits_offset——本分支引入 `own_logits_row_num` 双口径与激活判据；文档过时 → ai_docs 更新建议 #3/#4

## D. 供 review 核对的约束清单
- 打分（"logits"+GATHER_TOKEN_ID）+ 非打分混合批 → BatchShared **整批**关闭；input refit（`input_refit_embedding.pos` 非空）→ 整批关闭
- `enable_batch_shared=true` 时 `min_flexible_cache_num` 配置期强制 0 + warning
- 源请求约束：logits slice 必须单一连续区间 `[(0, R)]`（带空洞 slice 的 index→ordinal 映射非线性）；仅消费端会 gather（`logits_custom_length>0` 且有 slice）时才校验源
- 直构请求的单测必须显式设置 `own_logits_row_num`（默认值对打分请求不成立；`sampler_test` / `gpt_moe_test` / 各模型 test_base 均已适配）
- `cur_batch_pairs` 登记条件用 `own_logits_row_num > 0`（全复用请求 own==0 不占输出行，须排除以保持与采样输出对齐）
- DSpark transpose 路径 `block_size` 取 `front().own_logits_row_num`——隐含要求 dspark batch 内请求 own 行数一致
