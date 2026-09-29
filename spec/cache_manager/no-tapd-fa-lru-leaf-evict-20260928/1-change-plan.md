### A. 问题分析与方案总述【必填】

本 plan 是 **as-built 反写**：代码已在分支 `dev-lru-fa-cache` 上完成（`2c7d3006c` 记账与 LRU 回收 + `e667d1b95` 单块快速路径），本文按实际落地结构回写，Phase 分组与两个提交对应。
文中的 `cpp:` / `test.cpp:` 行号以原始提交 `5858cf555` 为锚点；当前分支 rebase 后以函数名和测试名定位。

- **问题分析（代码层，业务背景见 `0-clarification.md §B`）**
  - **记账在容器里，不在节点里**。旧实现用 `std::list<PrefixCachedBlock*> timed_cached_blocks_` 加一张 `std::unordered_map<PrefixCachedBlock*, iterator>` 反查表记录顺序，而 append 只发生在 `AppendFilledCachedBlock`。于是这个列表的序是「首次挂树序」，与「最近使用」无关；反查表存在的原因就是要能 O(1) 删除，属于为"顺序"付出的结构成本。
  - **回收单位失控**。`FreeCachedBlocks` 从 `rbegin()` 起扫，跳过 reserved 与 `!is_shareable`，命中第一个 `active_requests.empty()` 的节点后调 `FreeCachedBlockRecursively`；后者先递归释放全部子孙（`cpp:660-662`）再释放自己，释放数量不受 `block_num` 约束。`FreeCachedBlockRecursively` 的递归语义本身是给"整块清空"用的，被压力回收复用属于误用。
  - **reserved 判定已经修过一半**。master 里 `reserved_set` 已从逐次 `std::find` 改成一次性 `unordered_set`（代码注释记着当时的 O(scanned × reserved) 会拖垮 Decode 吞吐），但它是**无条件构建**的：哪怕只要 1 块，也要建集合、并且遍历整条时间线。
  - **对象会复用，所以记账必须显式摘除**。`ResetCachedBlock` 清空 `token_ids`/`children`/`parent`，回收后的 `PrefixCachedBlock` 直接回 `free_cached_blocks_` 再被下一轮分配复用。任何"挂在指针上的状态"都要在回收时摘掉，否则同一指针复活后带出脏记账。这是新方案给每个记账结构都配一个 `ForgetCachedBlock` 的直接原因。

- **方案总体思路（三个搬家）**
  1. **时间维度搬进节点**。`last_access_seq` 是一个单调递增的 `uint64_t`，存在 `PrefixCachedBlock` 里，0 当哨兵表示"尚未入树"。命中时只写这一个字段，O(1)，不碰任何容器。
  2. **"谁可回收"搬进一个只随状态变化的集合**。`evictable_cached_leaves_` 的成员判据是五项的合取：已入树 ∧ 在 `reusable_cached_blocks_` 中 ∧ `is_shareable` ∧ 无 `active_requests` ∧ 无 `children`。命中不碰它（命中只改序号），只有引脚、解引、挂子节点、回收这四类状态变化才调 `RefreshEvictableLeaf`。
  3. **排序搬进驱逐现场**。不常驻有序结构，等真要腾块时再按需构建：单块走线性取最小，多块建最小堆，驱逐结束即丢弃。

  设计意图是把成本从高频侧挪到低频侧：Decode 每步都可能命中，而驱逐只在 free pool 见底时发生。命中路径只欠一个整数字段的写；驱逐路径付一次 O(n) 或 O(n log n)，但 n 是**可回收叶子数**，不是整棵树。

- **备选方案与取舍**
  - 常驻 LRU 链表（`std::list` + `splice`）：touch 与驱逐都是 O(1)，但 touch 时要判成员、定位、必要时 splice，还得维护 ptr→iterator 映射；命中路径的常数与失效面都比"写一个整数"大，而且 reserved 判定仍要另立集合。等于把旧结构换个名字。
  - 常驻最小堆 + 惰性删除：touch 会让堆里出现过期条目，要么加版本号、要么加删除标记，堆体积随命中次数增长，最终仍要定期重建。
  - 选定方案：单调序号 + 候选集合 + 驱逐时建堆。它不追求驱逐的渐进最优，换的是"命中路径不加结构"。

- **单块快速路径（第二个提交）**。`block_num == 1` 是线上常态（Decode 步进、OOM 重试），为它单开一条路：先 `std::min_element` 在候选集合里找最老叶子，通常不必建堆也不必建 `reserved_set`；只有当这个最老叶子恰好被 reserved 时，才退化成建集合 + 重扫。

- **叶子耗尽时返回 false 的语义**。候选集合为空意味着当前没有任何「可共享、无引用、无子」的块，也就没有块可腾。这不是本次引入的退缩：master 能选中的节点必须满足 `is_shareable ∧ active_requests.empty() ∧ !reserved`，而引用与预留都是路径级的（分配时按整条 `cached_blocks` 登记 `active_requests`，`cpp:885-898`），所以 master 选中的节点，其子孙必然同样无引用、未被本请求预留；这些子孙叶子在新实现里同样是候选。两侧的失败面一致，区别只在释放单位。真正的出路在调用方：调度器先重算持有 KV 的 waiting 请求，再抢占 decoding 请求（`continuous_batching.cpp:633-671`），详见 §C。

### B. 代码定位【必填】

**Phase A — 记账与 LRU 回收（提交 `2c7d3006c`）**

- `csrc/cache_manager/prefix_cache_manager.h` — 节点加时间字段、成员与声明换新 — `PrefixCachedBlock::last_access_seq`（`h:45`，`uint64_t`，0 = 未入树）；新增 `next_cached_block_lru_seq_` / `timestamped_cached_blocks_` / `evictable_cached_leaves_`（`h:387-394`）；删除 `timed_cached_blocks_` 与 `timed_cached_block_iters_`；新增声明 `RefreshEvictableLeaf` / `TouchCachedBlock` / `ForgetCachedBlock`（`h:326-331`），删除 `AppendCachedBlockToTimedList` / `RemoveCachedBlockFromTimedList`
- `csrc/cache_manager/prefix_cache_manager.cpp` — 新增 `void RefreshEvictableLeaf(PrefixCachedBlock*)`（`cpp:1723`）：按五项判据 insert/erase，root 直接返回
- 同上 — 新增 `void TouchCachedBlock(PrefixCachedBlock*)`（`cpp:1735`）：首次入树时登记进 `timestamped_cached_blocks_`，随后 `last_access_seq = ++next_cached_block_lru_seq_`
- 同上 — 新增 `void ForgetCachedBlock(PrefixCachedBlock*)`（`cpp:1742`）：从候选集合与 `timestamped_cached_blocks_` 同时摘除
- 同上 — 改写 `bool FreeCachedBlocks(size_t block_num, size_t& free_block_num, const std::vector<PrefixCachedBlock*>& reserved_blocks = {})`（`cpp:687`）：`block_num == 0` 短路；单块快速路径；多块建堆；循环内逐块弹出 → 断言可回收 → 按 `token_ids` 核对指针后从父节点摘除 → `FreeCachedBlockRecursively` → 对释放块 `ForgetCachedBlock` → `RefreshEvictableLeaf(parent)` → 未满需量且父节点已入候选则压堆
- 同上 — `void ResetCachedBlock(PrefixCachedBlock*)`（`cpp:414`）：补 `last_access_seq = 0`
- 同上 — `GetRequestPrefixBlockNumberInternal`（`cpp:295-300`）：对 `request->cached_blocks` 全路径 `TouchCachedBlock`，含 waiting 请求上一轮命中的块
- 同上 — `AllocateRequestBlocksInternal`（`cpp:898`）：写入 `active_requests` 后 `RefreshEvictableLeaf(cb)`；OOM 诊断行的 `timed_total` 改读 `timestamped_cached_blocks_`（`cpp:855`）
- 同上 — `TruncateRequestBlocks`（`cpp:1135`）：移除本请求引用后 `RefreshEvictableLeaf(cb)`
- 同上 — `MergeFilledCachedBlocks`（`cpp:1393-1396`）：`reusable_cached_blocks_.erase(dst)` + `RefreshEvictableLeaf(dst)` + `TouchCachedBlock(dst)`
- 同上 — `AppendFilledCachedBlock`（`cpp:1493-1495`）：新块挂树后 `RefreshEvictableLeaf(shadow_parent)`（父节点不再是叶子），`TouchCachedBlock(cached_block)` 取代原来的 append-to-timeline
- 同上 — `DestroyFinishedRequest`（`cpp:1382`）：日志字段 `timed=` 改读 `timestamped_cached_blocks_.size()`，字段名不变

**Phase B — 单块回收快速路径（提交 `e667d1b95`，依赖 Phase A）**

- `csrc/cache_manager/prefix_cache_manager.cpp` — `FreeCachedBlocks` 的 `block_num == 1` 分支（`cpp:708-727`）：`std::min_element` 取最老候选；仅在它命中 `reserved_blocks` 时才建 `reserved_set` 并重扫，多块分支保留最小堆（`cpp:728-737`）
- `csrc/cache_manager/prefix_cache_manager_test.cpp` — 新增 `FaLruSingleBlockReclaimSkipsReservedOldestLeaf`（`test.cpp:2684`）覆盖该回退分支
- 依赖关系：Phase B 复用 Phase A 的 `last_access_seq` 与 `evictable_cached_leaves_`，两提交顺序不可交换

**Phase A 附带**：`csrc/cache_manager/prefix_cache_manager_test.cpp` 新增 `FaLruTouchesMatchedPathAndEvictsOnlyLeaves`（`test.cpp:2585`），`SingleRequestTest` 的 `timed_cached_blocks_` 断言随字段改名（`test.cpp:324`）

**设计阶段补写（与本文档同一笔提交）**：`prefix_cache_manager_test.cpp` 新增 `MakeFaBranchPrompt` / `CacheFaBranch` 两个文件内 helper 与两条 T06 用例 `FaLruMultiBlockReclaimPromotesParentInSeqOrder`（`test.cpp:2745`）、`FaLruMultiBlockReclaimKeepsReservedParentInTree`（`test.cpp:2792`），并补 `#include <algorithm>`。这部分由本阶段施工，不在 `2c7d3006c` / `e667d1b95` 内。

### C. 调用链影响【必填】

- `FreeCachedBlocks` — 调用方三处，签名均未变：
  - `AllocateRequestBlocksInternal`（`cpp:825`）：`reserved_blocks` 取 `cached_request->cached_blocks`（仅 kWaiting / kRunning）。失败时打完整 cache 状态日志并返回 `RET_OUT_OF_DEVICE_MEMORY`（`cpp:827-861`），调度侧按既有 preempt / recompute 恢复。
  - `ClearAllCachedBlocksForTest`（`cpp:680`）：传 `1e8`，走多块堆路径；单测清理路径，行为等价。
  - `csrc/utils/forward_test.cpp:251` 与 `:354`：2 参重载（`reserved_blocks` 为空），手工工具，无影响。
- `GetRequestUsableBlockNumber` — 调用方 `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp:688`，用返回值做 prefill 的 block 阈值准入检查，随后调 `AllocateRequestBlocks`。该函数的算法（`free + reusable − 本请求 reserved`，`cpp:89-103`）本次未改，口径是"可复用"而非"一定驱逐得出"。这一偏差与 master 相同、未被叶子策略放大：路径级引用（见 §A 末段）保证非 reserved 的 reusable 块既无引用、也不是被引用或 reserved 块的后代，于是它自身在候选集合里，或在其子节点被回收后由父节点提升带进候选，一次 `FreeCachedBlocks` 内即可驱逐出来。实际影响仍只落在"准入偏乐观 → 到 Allocate 才发现不足"，接口契约不变。
- `GetUsableBlockNumber` / `GetUsedBlockNumber`（`cpp:85-112`）— 语义未变；`csrc/ipc/*_test.cpp`、`csrc/batch_scheduler/**/*_test.cpp` 里的 mock 定义与断言不受影响。
- 日志消费 — `DestroyFinishedRequest` 与 `AllocateRequestBlocksInternal` 的诊断行仍用 `timed=` 字段名，取值改为 `timestamped_cached_blocks_.size()`。按字段名解析日志的脚本无需改动，但数值口径从"时间线长度"变成"已入树块数"，两者在块被复用后可能不等（见 §G 第 3 条）。
- **回收失败后的调度侧行为（本次不变，但它是叶子策略的兜底）** — `csrc/batch_scheduler/strategy/continuous_batching.cpp:617-681`：`AllocateRequestBlocks` 失败 → 置 `step_sched_finish = true` → 先重算 `waiting_queue` 里持有 KV 的请求以释放块（`:633-651`）→ 仍不足且 `decoding_queue.size() > 1` 时 `RecomputeRequest(req)` 抢占该 decoding 请求（`:656-671`）→ 都不成立时只记 `alloc_failed_req_num` 并在下轮重试，日志打 `(no preempt)`。也就是说"没有可回收的块"对应的动作是重算/抢占，不是继续啃缓存树，叶子策略与这套恢复路径的方向一致。
- 接口层 — `cache_manager_interface.h`、`base_cache_manager.h`、`direct_cache_manager.{h,cpp}` 无需改动；`FreeCachedBlocks` 不在接口里，只有 `PrefixCacheManager` 声明。

### E. 测试要点【必填】

澄清 §G 已落地的四组用例逐条映射（`check_type` 均为 unit，目标 `prefix_cache_manager_test`）：

- T01 命中刷新与最老叶子驱逐 → `PrefixCacheManagerTest.FaLruTouchesMatchedPathAndEvictsOnlyLeaves`（`test.cpp:2585`）
- T02 引脚块不被回收、解引后可继续回收 → 同用例后半段
- T03 逐块回收到 root 无子 → 同用例末段
- T04 单块快速路径遇到 reserved 最老叶子时改选次老 → `FaLruSingleBlockReclaimSkipsReservedOldestLeaf`（`test.cpp:2684`）
- T05 记账计数回归 → `SingleRequestTest`（`test.cpp:324`）
- T06 多块堆路径（含父节点提升）→ **已落地**：`PrefixCacheManagerTest.FaLruMultiBlockReclaimPromotesParentInSeqOrder`（覆盖 F-3/F-5：一次 `FreeCachedBlocks(3)` 取 A2→B2→提升后的 A1，更年轻的 C2 存活；随后单块调用只取 C2，提升后的 C1 不越量释放）与 `PrefixCacheManagerTest.FaLruMultiBlockReclaimKeepsReservedParentInTree`（覆盖 F-6：`reserved={A1}` 时提升的父节点不被压回堆，第三块改从 C2 取，A1 仍在树上）。两个用例共用 `MakeFaBranchPrompt` / `CacheFaBranch` helper：A、B 共享首块，C 独立，33 个 token 让每支在树上两个块、尾部残块不入树。两条用例已随本 spec 一并提交，但**未经编译验证**（本环境无 torch / CUDA，见 Env）。

本阶段补充的边界场景：

- 全部候选都被 `reserved_blocks` 排除时，`FreeCachedBlocks` 返回 false 且 `free_block_num == 0`，且没有任何块被摘出 `root_cached_block_->children`。
- `RefreshEvictableLeaf(root_cached_block_)` 是 no-op，root 不得进入 `evictable_cached_leaves_`。
- 多块回收的释放顺序：一次 `FreeCachedBlocks(k)` 的释放集合按 `last_access_seq` 升序对应到被回收的块集合。

判断方式都是二元：块数相等/不等、集合成员有/无、返回 true/false。不写"性能有提升"这类无法判定的表述。

### F. 灰度回滚

无灰度开关。本次是纯内存策略替换，不带配置项、不带落盘格式、不带 RPC 字段，回滚就是代码回退：`git revert e667d1b95 2c7d3006c`，回到时间线扫描语义，重启生效。回退后 `SingleRequestTest` 的断言随字段名一并回退，不需要单独改测试。

### G. 风险待办【必填，可为空】

- **"空手而归"不是本次引入的回归（已核）**。候选为空表示无块可腾，此时 master 同样腾不出：它可选的节点受 `is_shareable ∧ active_requests.empty() ∧ !reserved` 三重约束，而引用与预留都是路径级的，故其子孙必然也无引用、未被本请求预留，这些子孙叶子在候选集合里。前提是「被填充中的块必被其请求引用」，路径完整性的真源在 `cpp:885-898`。review 时值得按这条前提复核一遍，若它不成立，叶子策略确实会比 master 更早失败。
- **抢占路径有前置条件**。调度侧另有独立提交允许跨 PP slot 的其他请求持块时抢占单个 decode；没有其他可回收持块者时，失败请求下轮重试。该逻辑与 FA LRU 独立，排查时应同时看当前 slot 的请求数与非 dummy 的已用块数。
- **记账漏点会把回收失败升级为进程崩溃**。`cpp:746` 的 `KLLM_CHECK_WITH_INFO` 在候选块不满足"可共享 / 无子 / 无引用"时直接 abort。驱逐在 Decode 压力下高频执行，任何一处状态变化漏调 `RefreshEvictableLeaf` 都会让候选集合与真实状态脱钩，后果是 abort 而不是"少回收几个块"。缓解：候选集合的进出集中在四类状态变化点（`cpp:898`、`1135`、`1395`、`1493`）加 `ForgetCachedBlock`，再加上 `FreeCachedBlocks` 回收现场自身（`cpp:743`、`763`），review 时逐个核对。
- **`timestamped_cached_blocks_` 的卫生（已裁定：不加保护）**。`ResetCachedBlock` 清 `last_access_seq` 却不摘集合。树内回收时，`FreeCachedBlocks` 先从 `evictable_cached_leaves_` 摘除选中叶子，再 Reset，随后 `ForgetCachedBlock` 摘除日志集合；其他 Reset 路径处理非共享块。这个顺序是正确性前提：若新增路径直接 Reset 候选块，seq 变成 0 的残留候选会被优先选中并触发断言。现有路径没有残留候选；块对象运行期复用，日志集合规模也受块池上界约束，**无泄漏**。
- **单块路径仍是 O(|leaves|)**。`std::min_element` 扫的是候选集合，不是整棵树，常数比建堆小，但候选叶子到数千级时仍是热点。待办：线上确认 `evictable_cached_leaves_` 的实际规模，再决定要不要加索引。
- **顺序变化的收益没有数据**。共享前缀留得更久、旧独特后缀更早退出，命中率与 p99 都会变。目前只有单测，没有 e2e 基线；需要重测才能判断是收益还是回退。

### Env 执行环境提示【必填】

- **编码环境能否做语法/类型级自检**：**不能**。本会话环境未发现 CUDA 工具链：`which nvcc` 无结果，`/usr/local/cuda*` 与 `/usr/local/bin` 下均无 `nvcc`；`build/CMakeCache.txt` 记录 `WITH_CUDA:BOOL=ON` 且 `CMAKE_CUDA_COMPILER:FILEPATH=CMAKE_CUDA_COMPILER-NOTFOUND`。而 `CMakeLists.txt:140` 在未选后端时 `FATAL_ERROR`，`:143-144` 明确禁止四个后端全关，所以没有 CPU-only 兜底路径。仓库内也找不到预编译的 `prefix_cache_manager_test` 二进制。
  退一步连 `-fsyntax-only` 也走不通：把 `loguru.hpp`（从 `build/router-link-deps/loguru` 借）补齐后，`.cpp` 的头链经 `csrc/device/device_types.h:6` 引入 `torch/torch.h`，而本机没有 torch（`python3 -c "import torch"` 失败）也没有 CUDA 头。**因此本阶段新增的两条 T06 用例只经过人工推演，未经编译与执行**，需要在 GPU 环境首次编译时重点看这两处。
  注：同目录另一个 spec（`no-tapd-gdn-d2d-prefix-cache-20260914`）的 plan 记录过"本机能 `make -j128` 编译通过"，与本会话环境不一致，那份记录应来自带 CUDA 的机器或容器。若你手边的开发机有 nvcc，请更正这一条再交给 `/ai-go`。
- **提交状态**：Phase A/B 两个提交（`2c7d3006c`、`e667d1b95`）已在远端；设计阶段补写的 T06 用例与本 spec 四份文档合为一笔提交（`test(cache): cover FA multi-block reclaim and add the as-built spec`），不含生产代码改动。
- **是否需要容器才能验证**：**是**。本改动依赖 GPU 环境的编译与运行；纯逻辑单测也需要先把带 CUDA 的 target 编出来。本地只能做读码级核对。
- **建议的验证范围（增量单测目标）**：`prefix_cache_manager_test`，点名 `FaLruTouchesMatchedPathAndEvictsOnlyLeaves`、`FaLruSingleBlockReclaimSkipsReservedOldestLeaf`、`FaLruMultiBlockReclaimPromotesParentInSeqOrder`、`FaLruMultiBlockReclaimKeepsReservedParentInTree`、`SingleRequestTest`；回归 `cache_manager` 与 `continuous_batching` 相关用例（准入路径依赖 `GetRequestUsableBlockNumber`）。前两条已在分支上编过并跑过，后两条的首次编译就在这次。
- **是否预判需要集成测试**：**是**。单测只能证"回收不再误伤子树"，证不了驱逐顺序变化对长尾命中率与 p99 的影响，需要 e2e 起服务跑 bench 对比。自动化程度：**需人工触发**（起服务 + bench 脚本），结果判定可自动（对比命中率与 p99 基线）。
- **编码阶段无需重跑**：代码已在分支上完成，本 spec 是 as-built 反写，`skipped_phases` 记 `ai-go`。`ai-go` 的代码产出为空，它唯一还剩下的交付物是 `2-coding-snapshot.md` 与 `2-handoff-manifest.json`。
- **容器验证的前提（T06 必补，已确认）**：§E 的 T06 是进 GPU 环境前的施工项，未补之前堆路径没有直接断言，即使跑到测试也证不了这块。`/ai-verify` 冷启动只认 `2-handoff-manifest.json`（Phase 1 用 `produced_by_commit` 校验版本，缺文件即停止），而本 spec 记了 `skipped_phases: [ai-go]`，所以 GPU 侧有两条路：① 先在那边补一次 `ai-go`（零代码改动，只反写 snapshot + manifest）再跑 `/ai-verify`；② 按 §E 的用例清单手工执行，把结果回写 `3-verify-report.md` 并补齐 `artifacts.verify-report` 的 `produced_at` / `produced_by_env: container`。两条路都需要 T06 先落地。
