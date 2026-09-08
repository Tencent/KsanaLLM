## 0. 摘要卡【必读】
- 检索是否命中：是；命中文档数：3（另有 wiki 总览 1 篇低相关未展开）
- 关键结论数：4；待确认缺口数：1
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草】
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — Prefix 持有 `timed_cached_blocks_`（按加入时间排序）与 `reusable_cached_blocks_`；未写扫描方向与叶子约束。
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` / `6. KVCache缓存管理.md` — 驱逐章节写的是 **SWA LFU**（`EvictOneSWABlock`），不是主 KV 前缀树回收；本次 **不改 SWA**。
- `scripts/e2e/dsv4_global_cache_swa/NOTES.md` — 已记录 `FreeCachedBlocks` 从 `rbegin()` 扫导致 seed 前缀挤不掉（旁证，非本需求验收脚本）。

## B. 关键结论（供 go 编码遵守）
- 真源是 `PrefixCacheManager::FreeCachedBlocks`：`timed_cached_blocks_.rbegin()` + `FreeCachedBlockRecursively`。
- `AppendCachedBlockToTimedList` 目前只在新 unique 节点挂树时调用；实现须保持「命中不刷新」，不要在 prefix hit 路径再 `push_back`。
- 回收单位是**叶子**（无孩子、无 `active_requests`、非 reserved），不是时间线上的任意节点。
- SWA `EvictOneSWABlock`（非 content-fixed 优先，再 LFU）与本次正交，禁止顺手改。

## C. 待确认缺口（ai_docs 未覆盖）
- wiki 未定义「最旧叶子」算法（从 timed 队头滤叶子 vs 维护叶子集合）— 假设：行为满足「最旧可回收叶子先走、剥叶成新叶再走」即可，具体结构留给 `/ai-design`。 — 影响：澄清不锁数据结构。

## D. 供 review 核对的约束清单
- 不得对 `children` 非空的节点递归释放子孙。
- 不得从 `timed_cached_blocks_` 队尾（最新）作为第一优先回收源。
- 前缀命中不得把节点挪到时间线队尾。
- 不修改 `SWACacheManager` 滑窗 / LFU 语义。
