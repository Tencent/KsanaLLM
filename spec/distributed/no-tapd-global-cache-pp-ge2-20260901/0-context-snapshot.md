## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（另有若干低相关未列：引擎生命周期、调度状态机、块布局等）
- 关键结论数：6；待确认缺口数：1
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分真源 — 结论摘要：PP/多机归 `distributed`；`global_cache_connector` 归 `cache_manager`；QueryHook 归 `scheduler`
- `ai_docs/code_wiki/9.2. 全局缓存与LinUCB路由.md` — 相关原因：GlobalCache 接口与 key — 结论摘要：Put/Query 按层；key=`kv_{hash}_tp{rank}_l{layer}_b{block}`，文档未提 pipeline rank
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — 相关原因：PP 切层 — 结论摘要：PP 按层分段，层间传激活；`GetMaxPpBatchNum` 控制在途 batch
- `ai_docs/code_wiki/7. 分布式并行与集群通信.md` — 相关原因：PP 建簇 — 结论摘要：`world_size>1` 为 PP；控制面同步层分配（`SynchronizeNodeLayers`）
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 相关原因：命中准入 — 结论摘要：`GlobalCacheQueryHook` + `GlobalCacheFetcher` 异步 QueryAndFetch，文档按单节点描述

## B. 关键结论（供 go 编码遵守）
- 现有 block key **不含 pipeline rank**；`inference_executor` 在 `world_size>1` 且 SWA 时已警告多 PP 节点会互相覆盖。本期新格式 **必须带 `pp_rank`**
- Put 路径当前把 `layer_index` 写死为 0，块内打包本节点层。PP 下各 stage `block_byte_size` 会不同（如 2+1），新布局必须按 stage 可解，禁止假定全模型层数相同
- 全局 cache 仍走 `GlobalCacheConnectorInterface`；SWA 与主 KV 分 key 空间（`kv_` / `skv_`）。本期不改 PD v2 传输路径
- 启用条件沿用：`ENABLE_GLOBAL_CACHE_HOOK=1` + 非空 `service_endpoint`；PP 只增加并行维度，不新增大豆部署开关
- `[design 补充]` Fetcher/QueryHook/PutTracker **只在 PP master**（`!IsDistributedWorker()`）。Worker 只有 `HandleDistributedScheduleOutput`。跨 PP Get 必须在准入阶段走 **ControlChannel 新报文**，不能只改 connector
- `[design 补充]` 本 stage 继续打包、`layer_index=0`；`MakeBlockKey` 增加 `pp_rank`。Fetcher 把 worker 各卡纳入 `OnDeviceComplete`（`device_id = pp * tp + local`），复用已有 FA min 与 SWA 不一致则整段放弃

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- Worker Query 时用 master 下发的 block id 调本节点 `GetBlockPtrs` — 假设：worker 无 CacheManager、不会并发占用同一 id — 影响：若假设错会写串块（见 change-plan §G）
- SWA「全局对齐」的聚合点 — `[design 补充]` 已定为 master Fetcher 收齐各 PP 卡后再 `FinalizePendingLocked`，不是各 executor 本地对齐后直接用
- Fetcher 如何广播 Query — `[design 补充]` 已定为 ControlChannel REQ/RSP + worker 本节点 IPC，与 ScheduleOutput 通道分离（Query 早于 Schedule）

## D. 供 review 核对的约束清单
- 不改 `csrc/pd_v2/` 生产传输路径，不做 PD+PP
- 新 key 与旧 cache 不混读；不测旧 key；新格式必须含 `pp_rank`；**保持本 stage 打包**
- 仅主 KV 跨 PP 取 min；SWA 路径要么全局统一，要么整段放弃（含主 KV）；聚合点在 master Fetcher
- 3L 切 2+1 必须作为正确性场景，不能只测均分层；3L E2E 为验收门禁，全量 DeepSeek V4 不验收
- 回退以回滚代码为准，不依赖「PP=1 仍读旧格式」
- `[design 补充]` Get 位置与现网一致：`GlobalCacheQueryHook` 准入、未 Schedule 即跨 PP 拉取（已选方案 A；不采用 Schedule 后再 Get）
- `[design 补充]` 不改 `QueryAndFetch` 虚函数签名来传 pp（pp 进 `GlobalCacheConnectorConfig`）
