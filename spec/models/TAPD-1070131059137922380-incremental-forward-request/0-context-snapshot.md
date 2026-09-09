# 0-context-snapshot — ForwardRequest 增量构建

## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4
- 关键结论数：4；待确认缺口数：3
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 相关原因：描述 `ModelBuilder::BuildModelInput` / `BuildForwardRequestFromInferRequest` 的旧全量构建路径与 build-ahead 下 `forwarding_tokens` 绑定策略 — 结论摘要：文档所述「BuildForwardRequestFromInferRequest 填充」已被 commit `5878d816` 移除（构建移入 `ExecutorInferRequest::GetForwardRequest`），该文档需更新，是 reflect 阶段知识库反馈候选
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` — 相关原因：记录 `BlockAllocatorInterface` 原语清单（`GetBlockPtrs` / `GetBlocksBasePtr` / `GetBlocksBaseId` 等）及引擎侧不解析地址的边界 — 结论摘要：接口新增 `AppendBlockPtrs` 原语（增量解析；`GetBlockPtrs` = 清空 + 追加特例），文档原语清单需同步；引擎侧新原语与 `GetBlockPtrs` 一致抛未实现，边界不变
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：记录 `StandardAttentionMeta` / `DSAAttentionMeta` 的 `block_table` / `expanded_block_table` 等字段（本次消费侧改动的下游） — 结论摘要：attention meta 字段本身不变，仅其块表来源从 `atb_kv_cache_base_blk_ids[attn_dp_rank_id]` 改为单槽 `[0]` 读取
- `ai_docs/code_wiki/3.2. 请求主链路与上下文.md` — 相关原因：`ExecutorInferRequest` 作为 executor 侧请求对象在 ScheduleOutput 中的角色 — 结论摘要：`forward_request_` 缓存绑定 ExecutorInferRequest 生命周期，与序列化 / patch 传输 / ScheduleOutputPool 对象池机制正交，本次不改

## B. 关键结论（供 go 编码遵守）【必填】
- ForwardRequest 缓存所有权契约：`forward_request_` 由 ExecutorInferRequest 独占（`unique_ptr`），7 个指针型字段指向该对象成员；禁止让缓存指针存活得比宿主请求久，也禁止跨请求共享缓存
- `forwarding_tokens` 双路径绑定语义必须保留：fast path（build_ahead 开启）每步深拷贝隔离，slow path 非持有 aliasing 只绑定一次；不得合并为单一策略（并发覆写风险，见 5.1 执行器流水线）
- ATB 块 ID 映射规则不变：DSA ×1 / MLA ×layer_num / 标准 K+V ×layer_num×2，K/V 因子已烘焙进块 ID，消费侧直接使用（model_input.cpp 既有注释约定）；增量追加只是消除重复计算，不是新映射
- `AppendBlockPtrs` 语义契约：只追加 `i >= addrs.size()` 的新块、已满立即返回；`GetBlockPtrs` 必须保持「clear + AppendBlockPtrs」的等价实现，两条路径行为不得分叉

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- `kv_cache_blocks` 单调增长假设 — 假设：块收缩/重算（recompute、迁移）路径总是重建 ExecutorInferRequest 对象，`AppendFlatKVCacheBlkIds` 的 `exist==size` 短路不会读到残留旧块表 — 影响：若存在原地收缩路径，decode 块表会残留已释放块的旧 ID；design 阶段需核对 `recompute_req_ids` 处理链
- `atb_kv_cache_base_blk_ids` 单槽化（`[rank]`→`[0]`）的等价性 — 假设：各 attention DP rank 的块 ID 映射确实完全相同（commit 注释如此声明）— 影响：若某些配置下按 rank 偏移（dedicated device KV 块场景），单槽读取会错位
- TAPD 单 1070131059137922380 内容未拉取 — 假设：commit `5878d816` 即该单的完整实现，单内无额外验收要求 — 影响：若单内有性能指标/验收标准，clarification §B 指标部分需补充

## D. 供 review 核对的约束清单【必填】
- `ModelBuilder` 不再有逐字段构建逻辑：`BuildForwardRequests` 仅做 `GetForwardRequest()` + `emplace_back(*cached_req)`（csrc/executor/model_builder.cpp）
- 指针型字段只在 `forward_request_ == nullptr` 分支绑定一次；每步动态字段在该分支之外刷新（csrc/runtime/executor_infer_request.cpp `GetForwardRequest`）
- SWA 静态字段以 `!swa_block_base_addr` 判空只取一次；动态字段按 size + front 双键比较，且覆盖空↔非空双向迁移
- 消费侧 4 个文件（model_input / attention_meta_builder / dsa_attention_meta_builder / deepseek_v4_compressor_builder）无 `[attn_dp_rank_id]` 索引残留
- `ForwardRequest::step` 字段删除后全仓无引用残留；`GetBlockPtrs` 与「clear + AppendBlockPtrs」行为等价
- 新增单测覆盖：静态字段一次绑定 / 缓存指针跨调用复用 / 动态字段每步刷新 / prefix_cache_len 组合 / aliasing 非持有 / kv_to_remote 推导
