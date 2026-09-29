## 0. 摘要卡【必读】
> 代码行号对应 as-built 原始提交 `5858cf555`；rebase 后请以函数名定位。下文的 wiki 检索记录保留当时状态，本 MR 已对 `6.1. 缓存管理器与复用.md` 做局部修正。后续调度修复另在 `CacheManagerInterface` 暴露已有的 dummy 预留块计数。
- 检索是否命中：是；命中文档数：3（另 3 篇旁述未展开）
- 关键结论数：5（design 阶段 +3 条代码事实）；待确认缺口数：3
- 最近一次更新阶段：design（2026-09-28，追加代码调研摘要与调用链事实）

## A. 检索到的相关文档【clarify 起草】
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md:171` — 列了 Prefix 的内部结构：`reusable_cached_blocks_`（已填满、无引用、可复用）与 `timed_cached_blocks_`（按加入时间排序）；没写扫描方向、叶子约束、命中是否刷新。按「加入时间」的描述已与改后代码不符。
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md:233-240` — 驱逐章节只讲 SWA：`EvictOneSWABlock` 配 LFU 与内容固定，可回收条件是有无引用。与本次正交。
- `ai_docs/code_wiki/6. KVCache缓存管理.md:390-446` — 同一套 SWA 侧的 LFU 优先级（非固定块优先，再按 `hit_count` 升序）与引用释放条件。
- `ai_docs/modules.md` — 子域划分确认 `cache_manager` 覆盖 `csrc/cache_manager/`；本次单子域，`cross_subdomains` 为空。
- 低相关度未展开：`wiki/pd-cache.md`、`wiki/radix-cache.md`、`docs/design/deepseek-v4/prefix-cache-manager-swa-support.md` 提及 `FreeCachedBlocks`，均为旁述。

## B. 关键结论（供 go 编码遵守）
- 真源是 `PrefixCacheManager::FreeCachedBlocks`（`prefix_cache_manager.cpp:687`）；排序依据落在节点字段 `last_access_seq`（`prefix_cache_manager.h:45`，0 表示尚未入树），不在容器里。
- 命中即刷新：一次前缀查询命中，要把可用匹配路径上所有块 touch 一遍（`GetRequestPrefixBlockNumberInternal`，`cpp:295-300`），包括 waiting 请求上一轮留下的块。touch 只改序号，不占 KV，占 KV 仍然由分配路径负责。
- 候选集合 `evictable_cached_leaves_` 的进出由 `RefreshEvictableLeaf` 独占维护，判据五项：已入树、在 `reusable_cached_blocks_` 中、`is_shareable`、无引用、无子节点。任何会改动这五项的路径都要跟着调一次。
- 回收只走叶子：从候选摘除 → 按 `token_ids` 在父节点 `children` 里核对指针后再摘 → `FreeCachedBlockRecursively`（此时必为单节点）→ `ForgetCachedBlock` 把释放的块从两个集合清干净。
- SWA 的 LFU / 滑窗 / `EvictOneSWABlock` 不动；`timestamped_cached_blocks_` 不再是驱逐依据，只服务日志与测试计数。
- `FreeCachedBlocks` **不在接口层**（`cache_manager_interface.h` / `base_cache_manager.h` / `direct_cache_manager.*` 均无需改动），全仓只有三个调用点：`AllocateRequestBlocksInternal`（`cpp:825`，`reserved_blocks` 取本请求 `cached_blocks`，失败打状态日志并返回 `RET_OUT_OF_DEVICE_MEMORY`）、`ClearAllCachedBlocksForTest`（`cpp:680`，传 `1e8`）、`csrc/utils/forward_test.cpp:251` 与 `:354`（2 参重载，手工工具）。`[design 补充]`
- 准入与回收的口径差是**既有**的，不是本次引入：`continuous_batching_backend.cpp:688` 用 `GetRequestUsableBlockNumber`（算法 `free + reusable − 本请求 reserved`，`cpp:89-103`，本次未改）做 prefill 阈值检查，它算的是"可复用"而非"驱逐得出"；该偏差与 master 相同、未被叶子策略放大（非 reserved 的 reusable 块要么自身在候选集合里，要么其父节点在一次回收内被提升进来），影响只落在"准入偏乐观 → 到 `AllocateRequestBlocks` 才发现不足 → 走既有 preempt / recompute"。`[design 补充]`
- 块对象会复用：`ResetCachedBlock`（`cpp:414`）清 `token_ids`/`children`/`parent`，回收后的块回 `free_cached_blocks_` 再被分配。所以挂在指针上的记账必须在回收时显式摘除，这是 `ForgetCachedBlock` 存在的原因；`last_access_seq = 0` 同时充当"未入树"哨兵。`[design 补充]`

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- ai_docs 原未定义 FA 前缀树的 LRU 口径（原文只有「按加入时间排序」）；本 MR 已局部同步 `6.1. 缓存管理器与复用.md`，说明节点访问序号与按需驱逐。
- `ResetCachedBlock` 本身不摘候选或日志集合 — **已裁定**：树内回收先摘候选，再 Reset，随后 `ForgetCachedBlock` 清理日志集合；其余 Reset 处理非共享块。新增路径若跳过候选摘除，会留下 seq 为 0 的候选并触发断言。集合按指针去重且块池有上界，无内存泄漏风险。`[design 补充]`
- 驱逐循环里的 `KLLM_CHECK_WITH_INFO` 记账不一致即 abort — 假设：这是刻意的 fail-fast — 影响：若判定线上不可接受，需改成跳过加告警。
- 本会话环境无 CUDA 工具链（`which nvcc` 无结果，`build/CMakeCache.txt` 记 `CMAKE_CUDA_COMPILER-NOTFOUND`）— 假设：验证在带 GPU 的容器里做 — 影响：`no-tapd-gdn-d2d-prefix-cache-20260914` 的 plan 记过"本机能 `make -j128`"，两份记录不一致，交接前需按实际开发机更正 Env 一节。`[design 补充]`

## D. 供 review 核对的约束清单
- 不得对 `children` 非空的节点调 `FreeCachedBlockRecursively`；父节点必须等最后一个子节点被回收后才入候选。
- 不得把 `timed_cached_blocks_` 或任何「入树顺序」重新引回驱逐依据。
- 引脚块（`active_requests` 非空）不得出现在 `evictable_cached_leaves_` 中。
- 前缀命中路径的 touch 只改 `last_access_seq`，不得顺带改 `reusable_cached_blocks_` 或占 KV。
- 不修改 `SWACacheManager` 的 LFU / 滑窗 / 内容固定语义；`block_num == 1` 的路径不建堆、不建 reserved 集合。
- 单次 `FreeCachedBlocks(n)` 释放的块数必须 ≤ n：`FreeCachedBlockRecursively` 只允许作用在已确认无子的节点上，禁止用它连带释放子树。`[design 补充]`
- 候选集合的进出只允许出现在四类状态变化点（`cpp:898` 引脚、`cpp:1135` 解引、`cpp:1395` 合并、`cpp:1493` 挂子），加上 `ForgetCachedBlock`，以及 `FreeCachedBlocks` 回收现场自身（`cpp:743` 摘出选中叶子、`cpp:763` 刷新父节点）；其余任何地方不得直接增删 `evictable_cached_leaves_`。`[design 补充]`
- FA LRU 不改 `AllocateRequestBlocks` / `GetRequestPrefixBlockNumber` / `FreeCachedBlocks` 的签名与返回值含义；后续调度修复在内部接口增加了已有 dummy 计数的透传。`[design 补充]`
- 候选为空导致 `FreeCachedBlocks` 返回 false 是**合法语义**，不是缺陷：无块可腾时由调度侧重算/抢占处理（`continuous_batching.cpp:633-671`）。不得为了"总能腾出块"把候选判据放宽到内部节点或已引用块。`[design 补充]`
