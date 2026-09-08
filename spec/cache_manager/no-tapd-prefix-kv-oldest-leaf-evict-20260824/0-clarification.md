---
spec_version: "1"
spec_type: change
id: "no-tapd-prefix-kv-oldest-leaf-evict-20260824"
status: draft
subdomain: cache_manager
cross_subdomains: []
complexity: M
work_type: bugfix
---

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — 纠正 Prefix 主 KV 压力回收语义：必须按前缀树回收**最旧叶子**，而不是时间线队尾扫描 + 对内部节点递归拆子树。

SWA 滑窗 / LFU 不在本次范围。口述需求，无 TAPD。

### B. 目标（goal）

**现象**：`PrefixCacheManager::FreeCachedBlocks` 对 `timed_cached_blocks_` 做 `rbegin()` 扫描，选中无 `active_requests` 的节点后调用 `FreeCachedBlockRecursively`（先拆全部子孙再拆自己）。结果是优先碰到**最新入队**节点，且一旦扫到内部节点会整条后缀链被清掉。持续小额腾块时只啃新叶子，旧独特后缀难以按树结构公平退出；共享前缀根也可能被「从内部节点递归」误伤。

**期望（已确认）**：

1. **只回收叶子**：`children.empty()` 且 `active_requests.empty()`，且不在本次分配的 `reserved_blocks` 内。禁止对仍有孩子的内部节点做递归清子树。
2. **最旧优先**：在上述可回收叶子中，按 `timed_cached_blocks_` **首次挂树（成为 shareable）的入队时间**取最老者先释放。叶子摘掉后，父节点若也变成叶子且无人引用，后续轮次自然向根剥。
3. **命中不刷新时间线**：共享前缀命中不得把该节点重新 `push_back` 到队尾；时间线表示首次成叶/入树先后，不是 LRU recency。

**范围**：`csrc/cache_manager/prefix_cache_manager.cpp`（及现有 prefix 单测）。不改 `SWACacheManager` 滑窗与 LFU，不改 DirectCacheManager（无前缀树）。

**现场依据**：代码路径如上；E2E `scripts/e2e/dsv4_global_cache_swa/NOTES.md`（2026-08-04）已记录 filler 从 MRU 端挤不掉 seed。`ai_docs` 只写「`timed_cached_blocks_` 按加入时间排序」，未写 rbegin/叶子策略。

**结论：把主 KV 压力回收改成「可回收叶子集合上的最旧优先、沿树向根剥」，停止 rbegin + 内部节点递归拆树。**
