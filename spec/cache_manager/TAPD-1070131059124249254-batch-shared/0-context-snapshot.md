## 0. Summary Card【必读】
- 检索是否命中：是（cache_manager 框架与 prefix cache 相关文档）；但 batch shared / intra-batch prefix cache 本身为本次新增能力，ai_docs 无直接覆盖
- 命中文档数：4（另有若干低相关未列）
- 关键结论数：3；待确认缺口数：2
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分真源 — 结论摘要：`cache_manager` 覆盖 `csrc/cache_manager/`；`models` 覆盖 `csrc/models/`、`csrc/layers/`；`scheduler` 覆盖 `csrc/batch_scheduler/`
- `ai_docs/code_wiki/6. KVCache缓存管理.md` — 相关原因：三类缓存管理器与接口 — 结论摘要：`CacheManagerInterface` 统一契约；`PrefixCacheManager` 有跨请求前缀共享，`DirectCacheManager` 无；`BaseCacheManager` 模板基类
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — 相关原因：管理器选型与 prefix 复用语义 — 结论摘要：`enable_prefix_caching` 二选一实例化 Prefix/Direct；prefix 共享是跨请求的（命中同前缀共用块），batch shared 是同批次内的新机制，二者正交
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` — 相关原因：块布局与 SWA 解耦 — 结论摘要：FA/SWA 块独立池；batch shared 的 gather/restore 在 token 维度操作，不涉及块级布局

## B. 关键结论（供 go 编码遵守）
- 新增的 `GetBatchShared` / `ClearBatchShared` 必须在 `CacheManagerInterface` 声明、并在 `BaseCacheManager` 模板实现 + `DirectCacheManager` / `PrefixCacheManager` 各自委托基类——三者缺一会导致链接/虚函数报错
- batch shared 是**同批次内**的前缀去重，与 `enable_prefix_caching`（**跨请求/跨批次**的块级共享）正交；二者可同时开启，互不替代
- gather/restore 使用已有的 `GatherFirstDimLayer`（dim-0 gather），不新增算子；在 `LookupEmbedding`（after）、`CommonAttention`（before+after）、`LmHead`（before）三处对称执行

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- ai_docs 无 intra-batch prefix sharing 概念描述 — 假设：这是本次提交引入的新优化模式，无前置设计文档 — 影响：若仓库外有设计文档未同步进 ai_docs，可能遗漏约束
- batch shared 与 split fuse 同时使用的交互 — 假设：yaml 注释称可一起用，以注释为准 — 影响：ai_docs 未详述二者交互边界，未测的 edge case 可能存在

## D. 供 review 核对的约束清单
- `enable_batch_shared` 默认 false；所有新代码路径均 guard 该 flag
- `BatchSharedTrie::Clear()` 必须由 scheduler（`continuous_batching`）在批次间调用——漏调会残留上批次共享关系
- `ForwardRequest::shared_req_ids` 是裸指针，生命周期由 `InferRequest::shared_req_ids`（`std::vector`）持有
- gather/restore 三处对称点：`LookupEmbedding`（after embedding）、`CommonAttention`（before + after）、`LmHead`（before update response）；新增模型层须遵循
- 平台/模型 guard：NPU（`ENABLE_ACL`）/ visual / MLA 在 `schedule_config_parser` 强制 false + warning
- `shared_idx_from_full_tensor` / `full_idx_from_shared_tensor` 仅在 `enable_batch_shared=true` 时分配，尺寸 `max_token_num`
- yaml key `enable_intra_batch_prefix_cache` ↔ 代码字段 `enable_batch_shared`（parser 内做映射）
