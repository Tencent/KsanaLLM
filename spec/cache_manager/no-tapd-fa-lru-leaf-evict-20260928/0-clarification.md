---
spec_version: "1"
spec_type: change
id: "no-tapd-fa-lru-leaf-evict-20260928"
status: draft
subdomain: cache_manager
cross_subdomains: []
complexity: L
work_type: feature
---

> 复杂度一句话声明：按「改动性质」一维（新增分支逻辑与记账状态机）定为 L，`impact_surface` 的 3 个文件为辅证；子域数与协作范围两维均为 M。
> 本文是 as-built 记录；`cpp:` / `test.cpp:` 行号对应原始提交 `5858cf555`，当前分支请按函数名和测试名定位。frontmatter 的 `draft` 是需求稿状态，`meta.yaml` 的 `designing` 是工作流状态，均不表示代码未实现。
> 下文的「没有 e2e 数据」是 2026-09-28 的阶段记录；需求方现已确认压测通过，原始结果尚未归档到本 spec。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 为 FA 前缀缓存新增「按最后访问时间回收可回收叶子」的回收能力：访问时间记账（`last_access_seq`）、可回收叶子候选集合（`evictable_cached_leaves_`）、逐块按需回收、单块回收快速路径。它替掉原有的入树时间线扫描。

次要动机是性能（命中路径 O(1) 记账、单块回收免建堆），写进 §B 与 §H，主类型仍是 feature。

与既有澄清的关系：`spec/cache_manager/no-tapd-prefix-kv-oldest-leaf-evict-20260824/`（另一 agent 产出，`status: draft`，尚未实现）针对同一子系统，口径是「按入队时间回收最旧叶子、命中不刷新时间线」。本 spec 记录分支 `dev-lru-fa-cache` 实际落地的另一套口径：命中即刷新、按最后访问时间回收。两者并列保留，本 spec 不改动前者。

来源：会话口述（分支 `dev-lru-fa-cache`，as-built 回写），无 TAPD。

### B. 目标（goal）

现状（master，baseline `1e16120cf`）有四个独立问题，都在主 KV 的压力回收路径上：

1. **回收顺序不反映使用情况**。`FreeCachedBlocks` 的排序依据是节点首次挂树的时间（`timed_cached_blocks_`），不是被命中的时间。反复命中的共享前缀只要挂树早，照样先被挑走。
2. **回收单位是子树，不是块**。选中一个无人引用的节点后调 `FreeCachedBlockRecursively`，该函数先把子孙全部释放再释放自己。于是实际释放量常常远超调用方要的块数，共享前缀也跟着丢。
3. **扫描方向与目标相反**。遍历用 `rbegin()`，从列表最新端往最旧端走。最先被回收的是最新入树的未引用节点；持续小额腾块时新叶子被反复啃掉，旧块留着不动。
4. **记账结构撑不起「最后访问时间」**。`timed_cached_blocks_` 是 `std::list` 加一张 ptr→iterator 反查表，命中要刷新就得挪节点或追加，成本压在命中路径上。这是新增 `last_access_seq` 与候选集合的直接原因。

目标：把压力回收改成「在可回收叶子集合上按最后访问时间取最旧、逐块按需释放、被引用的块不参与」，命中只在 O(1) 内刷新一个序号。

**回收顺序由入树时间改为最后访问时间，回收单位由子树改为单个叶子，命中路径只做 O(1) 时间戳记账。**

### C. 非目标（non_goals）

- 不动 SWA 侧语义：`EvictOneSWABlock`、LFU 列表（`reclaimable_content_fixed_lfu_`）、内容固定、滑窗窗口计算都不改。
- 不动 `DirectCacheManager`（无前缀树）。
- FA LRU 不修改对外接口、配置项或 block 分配接口；`AllocateRequestBlocks` / `GetRequestPrefixBlockNumber` 的签名与返回值含义不变。后续调度修复仅将已有 dummy 预留块查询暴露到内部 `CacheManagerInterface`。
- 不给 `timestamped_cached_blocks_` 增加驱逐职责。它现在是「曾经入树」的成员标记，只服务日志与测试计数。
- `ai_docs` 仅同步 `6.1. 缓存管理器与复用.md` 中已过时的 FA 缓存结构描述，不扩展其他章节。

### D. 影响面（impact_surface）

- `csrc/cache_manager/prefix_cache_manager.h`、`csrc/cache_manager/prefix_cache_manager.cpp`、`csrc/cache_manager/prefix_cache_manager_test.cpp`
- 改写的方法：`FreeCachedBlocks`（`cpp:687`，回收主体）、`ResetCachedBlock`（`cpp:414`，清 `last_access_seq`）
- 新增的记账入口：`RefreshEvictableLeaf` / `TouchCachedBlock` / `ForgetCachedBlock`（`cpp:1723-1745`）；删除 `AppendCachedBlockToTimedList` / `RemoveCachedBlockFromTimedList`
- 加挂记账的调用点：`GetRequestPrefixBlockNumberInternal`（`cpp:295-300`）、`AllocateRequestBlocksInternal`（`cpp:898`）、`TruncateRequestBlocks`（`cpp:1135`）、`MergeFilledCachedBlocks`（`cpp:1393-1396`）、`AppendFilledCachedBlock`（`cpp:1493-1495`）
- 结构体与成员：`PrefixCachedBlock::last_access_seq`（`h:45`）、`next_cached_block_lru_seq_` / `timestamped_cached_blocks_` / `evictable_cached_leaves_`（`h:387-394`）；删除 `timed_cached_blocks_` 与 `timed_cached_block_iters_`
- 日志字段：`AllocateRequestBlocksInternal` 的 OOM 诊断行与 `DestroyFinishedRequest` 的 `timed=` 现在取 `timestamped_cached_blocks_.size()`（`cpp:855`、`cpp:1382`）

### E. 行为不变量（invariants）

- `FreeCachedBlocks` 释放的每个块，在被释放前都满足 `children.empty()` 且 `active_requests.empty()`；不可能选中内部节点。违反时 `cpp:746` 的 `KLLM_CHECK_WITH_INFO` 会 abort，而不是静默放过。
- 单次 `FreeCachedBlocks(n)` 释放的块数 ≤ n。选中一个候选只释放它自己，不存在子树连带释放。
- `evictable_cached_leaves_` 是判据的子集，不会多：集合内每个块都满足「已入树（`last_access_seq != 0`）∧ 在 `reusable_cached_blocks_` 中 ∧ `is_shareable` ∧ 无 `active_requests` ∧ 无 `children`」。
- 被 waiting / running 请求引用的块不被回收。这类块不在候选集合里，因此回收可能返回 false（块数不够），但不会把引脚块释放掉。
- 命中刷新只写时间戳：前缀查询命中后，`reusable_cached_blocks_`、`active_requests`、SWA 绑定关系完全不变；变化的只有命中路径上各块的 `last_access_seq`。
- 候选集合中，未命中过的新块不会比本轮命中的块更早被驱逐：一次命中后，该命中路径上任一可回收叶子的 `last_access_seq` 大于本次查询前就在集合里的所有叶子。

### F. 功能分支（functional_branches）

1. 单块回收、最老叶子未被 reserved：线性扫候选集合取最老者，不建堆、不建 reserved 查找集合（`cpp:708-727`）。
2. 单块回收、最老叶子恰好被 reserved：回退到建 reserved 集合 + 重扫，选次老的非 reserved 叶子（`cpp:715-724`）。
3. 多块回收（`block_num > 1`）：建 reserved 集合 + `last_access_seq` 最小堆，逐块弹出（`cpp:728-737`）。
4. 候选为空或全部被 reserved：返回 false，`free_block_num = 0`，调用方走原有 OOM 诊断与恢复路径（`cpp:827-861`）。
5. 父节点提升：一个叶子被回收后，其父节点若满足五项判据且未超需量，同一次调用内被压进堆继续参与回收，可一路向根剥（`cpp:762-770`）。
6. 父节点被 reserved：不回堆，循环继续从堆中取其它候选。
7. 命中刷新：`GetRequestPrefixBlockNumberInternal` 对可用匹配路径上每个块 touch，含该 waiting 请求上一轮查询留下的块；touch 不占 KV。
8. 引脚与解引：`AllocateRequestBlocksInternal` 绑上 `active_requests` 时该块退出候选；`TruncateRequestBlocks` 释放最后一个引用后可能重新入候选。
9. 新块挂树：`AppendFilledCachedBlock` 把新块挂到父节点后，父节点因不再是无子节点而退出候选。
10. 合并命中：`MergeFilledCachedBlocks` 命中已有树节点时，取消该节点的 reusable 身份并刷新其访问时间。
11. 块被回收：`FreeCachedBlockRecursively` 之后由 `ForgetCachedBlock` 把释放的块同时从候选集合与 `timestamped_cached_blocks_` 摘除；`ResetCachedBlock` 把 `last_access_seq` 归零。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 三条共享首块的分支 A/B/C 依次写入缓存，之后命中 A，再 `FreeCachedBlocks(1)`
  expect: 驱逐更老的叶子 B；A 与 C 保留，A 的公共祖先不被连带释放；之后再查 A、C 仍各命中 2 块，查 B 只剩 1 块
  covers: E-1、E-2、E-6、F-1
  check_type: unit
  check_id: `PrefixCacheManagerTest.FaLruTouchesMatchedPathAndEvictsOnlyLeaves`（`test.cpp:2585`，已落地）
- id: T02
  scenario: 命中 A 并用 `AllocateRequestBlocks(8)` 钉住该路径，逐块回收直到只剩被引用的叶子
  expect: `FreeCachedBlocks(1)` 返回 false 且 `free_block_num = 0`；`DestroyFinishedRequest(8)` 释放引用后同一调用可继续回收
  covers: E-4、F-8
  check_type: unit
  check_id: 同上用例后半段（已落地）
- id: T03
  scenario: 连续回收直到候选耗尽
  expect: 每轮释放 1 块，最终 `root_cached_block_->children` 为空
  covers: E-2、F-5
  check_type: unit
  check_id: 同上用例末段（已落地）
- id: T04
  scenario: 单块回收且最老叶子被 `reserved_blocks` 排除
  expect: 驱逐次老的叶子，被 reserved 的最老叶子仍留在 `root_cached_block_->children` 中；不带 reserved 的下一次调用才回收它
  covers: F-2、F-4
  check_type: unit
  check_id: `PrefixCacheManagerTest.FaLruSingleBlockReclaimSkipsReservedOldestLeaf`（`test.cpp:2684`，已落地）
- id: T05
  scenario: 既有回归用例在新记账下的计数
  expect: `reusable_cached_blocks_.size() == 1`、`timestamped_cached_blocks_.size() == 4`
  covers: F-11
  check_type: unit
  check_id: `PrefixCacheManagerTest.SingleRequestTest`（`test.cpp:324`，随字段改名更新，已落地）
- id: T06
  scenario: 多块回收走堆路径（`block_num > 1`），含父节点提升后继续补足数量
  expect: 一次调用内按最后访问时间升序释放，释放数等于请求数，被 reserved 的候选始终未被释放
  covers: F-3、F-5、F-6
  check_type: unit
  check_id: `PrefixCacheManagerTest.FaLruMultiBlockReclaimPromotesParentInSeqOrder`（`test.cpp:2745`，已落地，覆盖堆顺序与父节点提升）+ `PrefixCacheManagerTest.FaLruMultiBlockReclaimKeepsReservedParentInTree`（`test.cpp:2792`，已落地，覆盖父节点被 reserved）

### H. 资源/硬件约束（resource_constraints）

- 驱逐发生在 Decode 压力与 OOM 重试路径上，属于高频调用点，因此两条硬约束：命中路径的记账必须 O(1)（只写一个 `uint64_t`），单块回收不得建堆、不得建 reserved 查找集合。
- 回收效率直接决定 FA 显存的可回收上限：不允许出现「要 1 块释放 1 棵子树」的放大释放，否则共享前缀会被反复丢掉并触发重算。
- 无通信、异构、fallback 相关约束；不涉及跨设备同步。

### I. 回退方案（rollback）

`git revert e667d1b95 2c7d3006c`（两个提交都局限在 `prefix_cache_manager.{h,cpp}` 与单测），即回到入树时间线扫描的原语义。没有配置开关、没有数据格式或落盘变更，也不需要重启之外的运维动作。回退后原有单测断言（`timestamped_cached_blocks_` 那处会随字段一起回退）保持自洽。

### J. 风险备注（risk_notes）

- 记账不一致会让 `cpp:746` 的 `KLLM_CHECK_WITH_INFO` 直接 abort 进程。驱逐在 Decode 压力下高频执行，一旦漏掉某个 `RefreshEvictableLeaf` 调用点，后果是整进程崩溃，而不是「回收变慢」。现有单测覆盖了 touch、引脚与父节点提升，但没有压力或模糊用例。
- `ResetCachedBlock` 清 `last_access_seq` 却不摘记账集合。当前树内回收路径先从 `evictable_cached_leaves_` 摘除候选，再 Reset，随后 `ForgetCachedBlock` 清理 `timestamped_cached_blocks_`；其余 Reset 作用于非共享块。新增 Reset 调用点必须保持这个顺序，否则 seq 为 0 的残留候选会被优先选中并触发断言。
- waiting 请求的每轮前缀查询也会刷新命中路径的访问序号；这是「查询即命中」口径。若长期排队造成淘汰抖动，应结合线上命中率和 p99 再调整触达时机。
- flexible cache 的拷贝源块不刷新访问序号；本次「命中即刷新」只指前缀树查询。该行为早于本改动，若要让 flexible 复用参与 FA LRU，需单独定义拷贝期间的引用保护。
- linear-attn 下，同键兄弟的旧 SWA 快照失效时可能被新节点覆盖，留下树外旧节点；这是既有行为。旧节点若仍被请求引用，后续回收需注意其 `parent` 生命周期，另案处理。
- 驱逐顺序变化会波及长尾命中率与 p99：共享前缀留得更久，旧的独特后缀更早退出。本阶段没有 e2e 数据，需要重测才能确认收益与副作用。
- 单块快速路径仍要 `std::min_element` 线性扫候选集合。它与建堆只差一个常数，若线上候选叶子规模到数千级，这个 O(|leaves|) 可能仍是热点，届时需要额外的索引结构。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [ ] [?] 本 spec 与 `spec/cache_manager/no-tapd-prefix-kv-oldest-leaf-evict-20260824/` 的关系怎么收敛：以本 spec 为准、两份合并、还是把前者标为被取代？AI 倾向：不动别人的产物，等两份都进 review 时由人决定。改判属于跨所有权的动作，本 spec 不擅自处理。
- [x] [?] `ResetCachedBlock` 是否补一层保护？→ 当前不增加逻辑：树内回收先摘候选、Reset 后由 `ForgetCachedBlock` 清理日志集合；其他 Reset 路径不在候选集合中。块对象运行期复用，`timestamped_cached_blocks_` 有块池规模上界，不会泄漏。新增树内 Reset 路径必须维持上述摘除顺序（见 §J）。（由 change-plan 查实 + 需求方定判据）
- [ ] [?] 驱逐循环里的 `KLLM_CHECK_WITH_INFO` 保持 fail-fast（记账不一致即 abort），还是改成跳过加告警？AI 倾向：保持 abort，因为记账不一致意味着缓存树状态已不可信。
- [x] [?] §G 的 T06（多块回收堆路径的专门用例）是否补上？→ **补，已落地**：需求方确认后由设计阶段施工，新增 `FaLruMultiBlockReclaimPromotesParentInSeqOrder`（F-3/F-5）与 `FaLruMultiBlockReclaimKeepsReservedParentInTree`（F-6），带 `MakeFaBranchPrompt` / `CacheFaBranch` helper（`prefix_cache_manager_test.cpp:2722` 起）。已随本 spec 一并提交，但未编译（本环境无 torch 与 CUDA）。（由需求方确认 + 本阶段产出）
- [x] [?] 长尾命中率与 p99 需要重测吗，测在 verify 阶段还是单独跑 e2e？→ 需求方将在 GPU 环境自行测试，不并入自动化的 verify 范围；§E 的用例清单作为该次手工执行的核对表。（由需求方确认）
- [ ] [?] `complexity` 定为 L（依据「改动性质：新增分支逻辑与记账状态机」，`impact_surface` 3 个文件为辅证）。若你认为仍是 M，改 `meta.yaml` 与本文顶部声明即可。
- [ ] [AUTO?] `timestamped_cached_blocks_` 的命名保留（它现在只服务日志与测试计数）→ AI 倾向 N/A（保留原名，改名只会扩大 diff）。
- [x] [AUTO?] `ai_docs/code_wiki/6.1. 缓存管理器与复用.md:171` 的旧结构描述 → 本 MR 仅修正该处 FA 回收口径。
