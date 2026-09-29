---
spec_version: "1"
spec_type: coding-snapshot
revision: 8
id: "1070131059137245487"
---

## 修复轮次记录【revision 8】

- **本轮不是"修 verify 报告的 compile/unit 归因"**。上一轮 verify（`3-verify-report.md` revision 7，2026-09-14 15:20）结论是 `compile=pass` + `unit 577 pass / 0 fail`（19/19 target 全绿）、`integration=not_run`，**零 code_bug、零 compile_error、零 test_infra_issue 新增**。本轮的输入是**评审**：`4-reviews/20260914-1548-verify_informed.md`（`verify_informed` 模式，model=opus），它按分流规则把 `🔧 P1/P2 在代码 → 回 ai-go 修复` 的 6 条 FIX + 1 条 minor SPEC_DRIFT 交回本阶段。
- 旧 revision 7 归档于 `revisions/7-coding-snapshot.r7.md`。
- **本轮新增 §B 块**：这 6 条 FIX 在 `1-change-plan.md` revision 3（§B-A9）里没有对应条目。按本需求 `meta.yaml.status_history` 2026-09-09T15:10 的先例（`§B-A8` 同样由 ai-go 在施工前补写），本轮由 ai-go 先把它们收口成 **`1-change-plan.md` revision 4 的 Phase A″（§B-A10，A10-1..A10-7）** 并在 plan 的 revision 注记里声明来源，然后严格按 §B-A10 施工。**不是偷偷加码**：7 条都是评审结论的 1:1 机械投影，无任何新设计判断。
- **SR-1 不在本轮**：评审把 SR-1（`0-context-snapshot.md §D` 首条表述收窄 + §D 第 11 条日志级别措辞）分流给 `ai-review --reconcile`，本轮**不动** `0-context-snapshot.md`。**已知且已记账的暂态不一致**：A10-5 之后代码是 `ERROR`，而 `0-context-snapshot.md §D` 第 11 条仍写 `WARNING`。该口径差由 `--reconcile` 收口，容器侧**不得**把它记为 `spec_drift` 失败。
- **用户范围红线（2026-09-14，仍然生效）**：PP 并行不干涉 prefix Cache 实现；state slot 过量准入守卫另开基线 master 的非 PP MR。本轮 7 项全部落在 PP 自身的日志/守卫/测试面，零 prefix-cache 触碰。

### 本轮各 A10 项落地明细

**A10-1（P1，FIX-A9R-1）`d_begin > 0` 分支补单测** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp`（+197 行）：

A9-2 把 D 侧 `swa_cached_block_count` 从"DSv4 恒 0"改成上报真实值，`pd_v2_kv_dispatcher.cpp` 的 `d_begin` / `d_want` 算术因此第一次成为**活路径**；但在 rev7 的 577 例里，每个 SWA 用例都是 `swa_cached_block_count = 0` 且 `d_n <= W`，两个分支从未被执行。新增两例（判据 §E T19/T20），均沿用 `SwaPairsByFaOffsetAndFailsOnMissing`（`:582`）的手工装配范式：

1. `SwaCachedBlockCountSkipsSharedPrefixHead`（T19）：`swa_cached_block_count = 1`，D 侧 SWA ids `{0,1,2}`，P 侧持有全 3 块 → `d_begin = 1`、`d_writable = 2`、`d_want = 2`。断言 D 块 0 **逐字节仍为 0**（共享前缀块未被覆写）、D 块 1/2 分别等于 P 侧块 1/2，且 `Completed == 1` / `Failed == 0`（跳头不是 `missing`）。
2. `SwaWindowTruncationSendsOnlyNewestBlocks`（T20）：`swa_cached_block_count = 0`、`W = 2 < d_writable = 3` → `d_want = 2`，只发**最新**两块。断言形状与 T19 相同但成因不同（窗口截断 vs 前缀命中），覆盖 `d_want = min(d_writable, W)` 的另一半。

**`W` 必须显式注入**：`SwaWindowBlockNum()`（`csrc/pd_v2/public/pd_v2_model_traits.h:32`）每次调用都从 `Environment` 单例现读 `CacheManagerConfig`，默认配置下返回 0 = **不截断** —— 若不注入，T20 会**因为错误的原因通过**。因此在该 TU 内新增文件局部 `ScopedSwaWindowConfig`（RAII，构造时 `SetCacheManagerConfig`、析构时还原），范式对齐 `pd_v2_decode_hook_test.cpp:581-595`（两个 target 不共享 TU，故不提取共享工具）。配套新增 TU 局部 helper：`MakeDistinctSwaSource()`（每块一个独特填充字节 `0xB0+b`，让写错块在字节层可见而不是看起来正确）、`BuildThreeBlockSwaReq()`（既有 `BuildSwaReq` 硬编码 2 块，无法复用）；include 补 `configure/environment.h` + `utils/singleton.h`。

已核实 `SwaWindowBlockNum()` 在 dispatcher 里**只有一个调用点**（`pd_v2_kv_dispatcher.cpp:510`），所以注入只影响被测路径。

> **T17 仍 open**：本项只关闭"`d_begin` 分支零单测覆盖"这个覆盖缺口，不构成 A9-2 的端到端证据。

**A10-2（P2，FIX-A9R-2）`has_state_to_send` 补 `swa_broken`** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:658-662`：

层区间 gate 的 `any_failed` 判定原先只看三类"确实有 state 要发"的来源（`swa_block_ptrs` 非空 / c128 / c4 / c4_indexer），漏了 A9-6 新加的第 4 条：`swa_broken = true` 时 `swa_block_ptrs` **已被清空**，于是 `has_state_to_send` 读 false，gate 不失败 —— 即"P 侧 SWA 装配坏了"且"层区间又不匹配"两个故障叠加时反而静默放行。

```cpp
const bool has_state_to_send = !p.swa_block_ptrs.empty() || p.swa_broken ||
                               (p.c128_src != nullptr && p.c128_len > 0) || ...
```

未动 A9-6 在 gate **之后**的那条独立检查（`p.swa_broken && matched_layer_range && peer_expects_swa`）：两条覆盖的是互斥的层区间情形（不匹配 / 匹配），不重复。

**A10-3（P2，FIX-A9R-3）`missing>0` ERROR 的数组体积上界** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:35-67, 556-572`：

A9-5 给这条 ERROR 补了 `p_offsets` / `d_offsets` / `target_swa_block_ids` 三个数组，长 prompt 下单行可达数 KB；而同一轮的 A9-8 刚给 `WarnPlainCompressorAlloc` 加了节流，两者口径矛盾。本轮**只解体积**：新增 TU 局部模板

```cpp
constexpr size_t kLogArrayEdgeEntries = 8;
template <typename T> std::string VectorHeadTailStr(const std::vector<T>& vec);
```

超过 `2 * 8` 项时输出 `(前8项, ...(N total), 后8项)`，否则直接委托 `Vector2Str`。三处调用点改用它（ERROR 行 + 紧随的 `KLLM_LOG_DEBUG`）。

- **明确不改共享 `Vector2Str`**（`csrc/utils/string_utils.h:61`）：它在 `batch_scheduler/`、`cache_manager/`、`engine/`、`utils/tensor.cpp` 有约 20+ 个与本需求无关的调用点，截断语义会外溢。故截断器是文件局部的。
- **明确不加频率门限**：这条 ERROR 每次都伴随请求判失败，一次失败一条是正确口径（不像 A9-8 那条是"每请求都可能打"）。评审指出的矛盾点是**体积**，体积已有界，矛盾即解除。

**A10-4（P2，FIX-A9R-4）"前 8 次"实际是 9 次** — `csrc/executor/inflight_resource.cpp:67-78`：

A9-8 的 `last_log_us` 初值 0 且只在走时间门限分支时写入，于是第 1~8 次无条件打印期间 `last_log_us` 一直是 0，第 9 次的 `now_us - 0 >= 10s` 恒真 → 连打 9 条才进入节流。**修实现而非改注释**（注释与 A9-8 的 commit message 都写"前 8"）：无条件打印的分支也 `store(now_us)` 播种时钟。

**A10-5（P2，FIX-A9R-5）三源 `any_failed` 日志级别统一为 ERROR** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp`：

层区间 gate 那条原为 `KLLM_LOG_WARNING`，而另两条同样导致请求 `kFailed` 的已是 `KLLM_LOG_ERROR`。同后果同级别，改为 ERROR。**只改这一条**；`:488` / `:534` 两条 WARNING 对应的是"降级但不失败"，按设计保留。

> 与 `0-context-snapshot.md §D` 第 11 条的 `WARNING` 措辞由此产生暂态不一致，见本节开头的 SR-1 记账。

**A10-6（P2，FIX-A9R-6）T15(a) 去除魔数耦合** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_topology_test.cpp:202-204, 334-345`：

原断言写 `w.target_va < kSwaBaseVa`，隐含依赖"所有 FA base 都低于 `0x9000`"。抬高任一 FA base 或 `block_size` 会让它静默退化成恒真式。改为对每个 stage 的 `[swa_kv_pool_base_va, +kSwaBlockSize)` 做显式区间重叠判定：

```cpp
const bool overlaps = w.target_va < swa_lo + kSwaBlockSize && swa_lo < w.target_va + w.length;
EXPECT_FALSE(overlaps) << "SWA write leaked into stage " << idx << "'s SWA pool (...)";
```

`kSwaBaseVa` 的注释同步改写，不再声称断言依赖地址序。

**A10-7（minor，SR-2）manifest T18 判据换基线** — `2-handoff-manifest.json.unit_test_pass_criteria`：

rev7 的 verify 已实测证明 manifest 里"预期总数 ≈504 / 差异只允许出现在 3 个 target"这条判据**基线取错**（≈504 推自 rebase 前树 `136c6675` 的 506；且 target 集合从 18 换成 19）。本轮把判据整体换成 rev7 §B.3 实际执行的那一条：**对 master `aea19294` 逐 target 用例名集合对账**，并把 `549 + 33 − 5 = 577` 的可复算分解表连同逐 target 差异明细搬进 manifest，`≈504` 删除。`1-change-plan.md §E T18` 同步改写。

本轮 A10-1 在此基线上加 2 例 → **新预期 `549 + 35 − 5 = 579`**，增量只允许出现在 `pd_v2_split_fuse_transfer_fake_test`（13 → 15）。

### A″ 与 A′ 的关系

A10-1..A10-7 全部是对 A9-1..A9-8 落地结果的**加固**，不回退 A′ 任何一项，也不触碰 A9-1 撤回后与 master 逐字相同的 `global_cache_query_hook*`。

---

## Summary Card【必读】

- **改动范围（implementation_scope）**：4 个文件（2 生产 + 2 测试，`git diff HEAD --stat -- csrc/`：**+279 / −17**）。
  - 生产：`csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp`（A10-2 / A10-3 / A10-5，+73/−?）、`csrc/executor/inflight_resource.cpp`（A10-4，9 行）。
  - 测试：`csrc/pd_v2/prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp`（A10-1，+197）、`csrc/pd_v2/prefill/pd_v2_kv_dispatcher_topology_test.cpp`（A10-6，17 行）。
  - 文档：`1-change-plan.md`（revision 3 → 4，新增 Phase A″ §B-A10 + §E T18 改写 + T19~T22）、本文件、`2-handoff-manifest.json`、`meta.yaml`。**未动** `0-context-snapshot.md`（SR-1 留给 `--reconcile`）。
- **调用链摘要（call_chain_summary）**：
  - `VectorHeadTailStr` / `kLogArrayEdgeEntries` 在 `pd_v2_kv_dispatcher.cpp` 的匿名 namespace 内，TU 外不可见；共享 `Vector2Str` 未改，其约 20+ 个调用点零影响。
  - `has_state_to_send` 是函数局部 `const bool`，只被同一个 gate 的 `if` 读。
  - A10-4 的 `last_log_us` / `occurrences` 是 `WarnPlainCompressorAlloc` 的函数内 `static std::atomic`，唯一调用点在同文件 `:190`。
  - A10-1 / A10-6 只在测试 TU 内，`ScopedSwaWindowConfig` 是文件局部类，通过 `Environment` 单例改配置并在析构还原 → 同 TU 其它用例不受影响（已实测：该 target 15/15 全绿）。
  - A10-5 纯日志级别，零行为变更。
- **兼容风险（compat_risks）**：
  - **无 wire / IPC / msgpack / 数据格式变更**，无跨版本兼容风险。A′ 的 A9-2 语义兼容约束（旧 P 配新 D 会覆写共享 KV → P/D 必须同版本成对部署）**仍然成立且未被本轮放松**。
  - A10-5 把一条 WARNING 抬成 ERROR：**若有日志告警规则按级别过滤**，这条会新进 ERROR 通道。这是期望行为（它确实导致请求失败），但运维侧需知情。
  - 本轮 7 项可独立回滚，互不依赖，也不是编译前置。
- **测试前置（test_prep）**：见下节。本轮验证关注点 = T19/T20（A10-1 两个新例）、T21（T15(a) 去耦后仍绿）、T22（`inflight_resource_test` 31 例不回归）、T18（19 target 逐名对账，新预期 579）、**T17（仍是 A9-2 的唯一端到端证据，仍 open）**。
- **需回源（needs_reread）**：`1-change-plan.md` §B-A10 全节 + §E T18~T22；`4-reviews/20260914-1548-verify_informed.md` 的 FIX-A9R-1..6 与 SR-1/SR-2；`3-verify-report.md §B.3`（对账基线表）。

---

## Verification Handoff【必填】

### 本地自检能力：**能，且本轮实际执行了**（`1-change-plan.md §Env` 判定"能，且本轮必须做"）

| 项 | 结果 | 证据 |
|----|------|------|
| 全量生产编译 | **PASS** | `make -C build -j`，`[100%] Built target torch_serving`，**exit code 0** |
| 单测编译 + 运行（6 target） | **80 pass / 0 fail** | 见下表 |

构建方式同 memory `ksanallm-unit-test-external-build`（驱动 `/tmp/vbuild.py`，产物 `/tmp/vt/<target>/`）：`build_test` 无 test target，逐 TU 外部编译（`-fno-access-control -std=c++17 -fPIC -DGLOG_USE_GLOG_EXPORT` + gtest/gmock include + `-lgcov`），链接**本轮刚重链的** `build/lib/libtorch_serving.so` + `libloguru.so` + `libpython3.10.so` + `build_test/lib/libgtest*.a`。运行环境 `PYTHONPATH=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages`、`GCOV_PREFIX=<scratch>`。

| target | 结果 | 覆盖的 A10 项 / 判据 |
|--------|------|--------------------|
| `pd_v2_split_fuse_transfer_fake_test` | **15/15 PASS**（rev7 为 13/13，本轮 +2） | **A10-1 / T19 `SwaCachedBlockCountSkipsSharedPrefixHead` + T20 `SwaWindowTruncationSendsOnlyNewestBlocks` 均首跑通过**；A10-2 / A10-3 / A10-5 改过的 `pd_v2_kv_dispatcher.cpp` 在此 target 内被整体重编 |
| `pd_v2_kv_dispatcher_topology_test` | **4/4 PASS** | **A10-6 / T21**（T15(a) 去耦后仍绿）；运行日志实见 `pd_v2_kv_dispatcher.cpp:667 ERR\| ... no decode stage matches ...` → **A10-5 的级别提升已生效** |
| `inflight_resource_test` | **31/31 PASS** | **A10-4 / T22**（时间门限播种后 31 例零回归，未新增用例） |
| `pd_v2_kv_dispatcher_routing_test` | **16/16 PASS** | dispatcher 邻域回归 |
| `pd_v2_kv_barrier_test` | **8/8 PASS** | dispatcher 邻域回归 |
| `pd_v2_kv_dispatcher_epoch_test` | **6/6 PASS** | dispatcher 邻域回归 |

**T19/T20 非恒真式的说明（重要）**：两例都以"D 块 0 逐字节仍为 0"为核心断言，同时断言 D 块 1/2 等于 P 侧对应块的独特填充字节（`0xB1` / `0xB2`）。若 dispatcher 忽略 `swa_cached_block_count`（T19）或 `SwaWindowBlockNum()` 返回 0 不截断（T20），块 0 都会被写成 `0xB0` → 断言失败。块 1/2 的非零断言同时排除了"dispatcher 根本没发 SWA、全零蒙过"这种伪通过。

> ⚠️ 这一节**不能替代**容器侧的权威编译与全量单测。容器 verify 必须自己从零重新编译并跑满 19 个 target（T18）。本地只跑了 6 个，**另外 13 个本轮未跑**。

### 增量单测范围（unit_test_targets）

19 个 target 全量（T18 要求逐 target 对 master `aea19294` 对账用例名集合）。`*` = 本轮核心：

`pd_v2_split_fuse_transfer_fake_test` *、`pd_v2_kv_dispatcher_topology_test` *、`inflight_resource_test` *、`pd_v2_kv_dispatcher_routing_test`、`pd_v2_kv_dispatcher_epoch_test`、`pd_v2_kv_barrier_test`、`global_cache_query_hook_test`、`pd_v2_decode_hook_test`、`pd_v2_engine_connector_fake_test`、`schedule_output_test`、`pd_v2_connector_interface_test`、`pd_v2_decode_topology_sync_test`、`pd_v2_prefill_completion_test`、`pd_v2_peer_selector_test`、`pd_v2_wire_test`、`pd_v2_prefill_endpoint_test`、`event_driven_schedule_processor_test`、`engine_test`、`ipc_test`

### 覆盖缺口对照（§E 测试要点逐条）

| 测试点 | 覆盖状态 |
|--------|---------|
| T19（A10-1 `swa_cached_block_count = 1` 跳共享头块） | ✅ 本地 PASS |
| T20（A10-1 `W` 截断只发最新块） | ✅ 本地 PASS，`W` 经 `ScopedSwaWindowConfig` 显式注入 |
| T21（A10-6 T15(a) 去耦后仍绿） | ✅ 本地 PASS（4/4） |
| T22（A10-4 `inflight_resource_test` 31 例不回归） | ✅ 本地 PASS（31/31）。**按设计不新增用例**：断言"第 9 次不打印"需注入时钟，属设计外加码 |
| A10-2 / A10-3 / A10-5 | 🟡 **仅编译 + 邻域回归覆盖**。三项均无独立断言面：A10-5 纯级别；A10-3 纯日志格式（已由运行日志目视确认未截断的短数组仍走 `Vector2Str` 原格式）；**A10-2 需要"`swa_broken` + 层区间不匹配"双故障叠加，构造该组合需在 fake 里同时伪造长度不一致的 SWA 指针集与错位层区间 —— 评审未要求、§B-A10 未列，故本轮不加**。容器侧若认为必须，应回 `ai-design` 补 §B 而非在 verify 阶段自行添加 |
| T18（19 target 全量，逐 target 对 master 名集合对账，**新预期 579**） | 🟡 **部分**。生产侧全量编译本地 PASS（有实际 Linking 动作）；单测侧本地 6/19 → 容器侧必须跑满 19 |
| T17（integration，A9-2 的唯一端到端证据） | ❌ **未覆盖，本地不可能覆盖，本轮未改变其状态**。需 skill `pd-pp2-test`：DeepSeek-V4 系 SWA 模型**全量 43 层**、tp=4 pp=2 **双节点**，同 prompt 连发两次，断言第二次输出连贯不乱码。Prefill **不得**开 `ENABLE_LAYER_TRACKER`。**禁止**用 3 层裁剪单机模型冒充通过 |

### 是否需要集成测试：**是**（`pending_integration_decision`，见 F7）

`integration_test_requested = true`。T17 是 change-plan revision 3 的强制项，**本轮的 7 项都不能替代它**：A10-1 的两个单测覆盖的是 `d_begin`/`d_want` 算术的**单机 fake** 行为，不是真机 P/D prefix 命中。自动化程度：**需人工触发**（多机拉起 prefill/decode PD 服务，走 `pd-pp2-test` skill），结果可自动断言。

> 前轮阻塞项仍在：`meta.yaml.artifacts.verify-report.integration.blocked_by` 记录对端机 `29.226.50.79` sshd(9753) connection refused、decode 端口 8089/8189 closed。**若本轮仍不可达，integration 必须记 `not_run` + `blocked_by`，不得降级为 3 层裁剪模型冒充通过。**

### 已知不确定项（供容器侧失败归因参考）

1. **【版本核对，F5 必读】本轮 4 个 csrc 改动 *未 commit***。`HEAD = 5717b7b9`（`[docs] pd_v2 PP: spec revision 7 handoff package, retargeted at the committed tree`），`working_tree_dirty = true`，脏文件见 manifest `dirty_files`。用户本轮**未**要求提交。容器侧若在**同一工作区**消费本 handoff（本地自检即在此工作区完成），F5 的语义应理解为"`HEAD` 相符 **且** `dirty_files` 与清单逐条相符"；若容器侧是**独立 checkout**，则 `5717b7b9` **不含**本轮改动 → 按 F5 拒绝执行并要求先提交。
2. **【已知且已记账的 spec 口径暂态不一致，禁止记为 `spec_drift` 失败】** A10-5 之后 `pd_v2_kv_dispatcher.cpp` 的层区间 gate 日志是 `ERROR`，而 `0-context-snapshot.md §D` 第 11 条仍写 `WARNING`。评审已把该项（SR-1）分流给 `ai-review --reconcile`，本轮按分流**不动** `0-context-snapshot.md`。
3. **【可能导致测试失败】A10-1 的 `ScopedSwaWindowConfig` 改的是 `Environment` 进程级单例**。它在析构还原，且该 TU 内 15 例本地全绿；但若容器侧以**不同顺序 / 并行 / `--gtest_shuffle`** 跑该 target 而出现 SWA 相关偶发失败，第一嫌疑是这个单例还原路径，归因倾向 `test_infra_issue`（测试隔离），而非 A10-1 的被测算术。
4. **【可能导致测试失败】A10-2 无独立断言面**（见上表）。若容器侧在 `pd_v2_kv_dispatcher_*` 出现与 `has_state_to_send` 相关的失败，注意它现在**多了一条 `swa_broken` 触发源**：原先静默放行的双故障组合现在会 `kFailed`。这是 A10-2 的**期望行为**，不是回归。
5. **【禁止重复归因】** `engine_test::ModelDriverTest.ConvertMultimodalEmbeddingWithPyObjects` 是既有 `test_infra_issue`（嵌入式解释器需 `PYTHONPATH` 指向 env-3.10 site-packages 才能 `import torch`；rev7 设了 PYTHONPATH 后已 OK），与本轮零交集，**不得归因 `code_bug`，不得消耗 `verify_attempts`**。
6. **【禁止记为回归】** state slot 过量准入（`max_pp_batch_num == 1` 下 in-flight cap `2 * max_batch_size` > slot 池 `max_batch_size * max_pp_batch_num`）：A9-1 撤回后本分支行为与 master 同等，用户 2026-09-14 明确另开基线 master 的非 PP MR 解决。
7. **【证据失效，禁止引用】** memory `pd-v2-pp-swa-rebase` 里"V4 cross-stage compressor c4/c128 KV byte-equality VERIFIED (`KLLM_PD_KVCHK`)"取自"D 关 prefix cache、全量传输"。A9-2 之后传输是**部分**的。**T17 通过前，不得在任何产出物里声称 SWA/compressor 跨 stage 路径已验证**（A10-1 的两个单测同样不构成该声称）。
8. **【范围声明】** 本 MR 只做 PP 并行（用户 2026-09-14 指示）。TAPD 同步在更早一轮因脚本凭证失败（F2）未完成，记录在 `meta.yaml.tapd_sync.last_attempt`，与本轮代码无关。

---

## §B-A10 施工对照

| 项 | 优先级 / finding | 状态 | 落地文件:行 | 本地验证 |
|----|----------------|------|------------|---------|
| A10-1 `d_begin > 0` 分支补两例单测 | P1 / FIX-A9R-1 | ✅ 完成 | `pd_v2_kv_dispatcher_split_fuse_fake_test.cpp`（+197） | ✅ T19 + T20 均 PASS（15/15） |
| A10-2 `has_state_to_send` 补 `swa_broken` | P2 / FIX-A9R-2 | ✅ 完成 | `pd_v2_kv_dispatcher.cpp:658-662` | 🟡 编译 PASS + 邻域回归绿；**无独立断言面**（见覆盖缺口对照） |
| A10-3 `missing>0` ERROR 数组体积上界 | P2 / FIX-A9R-3 | ✅ 完成 | `pd_v2_kv_dispatcher.cpp:35-67`（`VectorHeadTailStr`）、`:556-572`（3 处调用） | ✅ 编译 PASS（纯日志格式，无行为变更） |
| A10-4 "前 8 次"实际 9 次 | P2 / FIX-A9R-4 | ✅ 完成 | `inflight_resource.cpp:67-78` | ✅ T22 `inflight_resource_test` 31/31 |
| A10-5 三源 `any_failed` 级别统一 ERROR | P2 / FIX-A9R-5 | ✅ 完成 | `pd_v2_kv_dispatcher.cpp:667` | ✅ 运行日志实见 `:667 ERR\|` |
| A10-6 T15(a) 去除魔数耦合 | P2 / FIX-A9R-6 | ✅ 完成 | `pd_v2_kv_dispatcher_topology_test.cpp:202-204, 334-345` | ✅ T21 PASS（4/4） |
| A10-7 manifest T18 判据换 master 基线 | minor / SR-2 | ✅ 完成（文档） | `2-handoff-manifest.json.unit_test_pass_criteria`、`1-change-plan.md §E T18` | n/a |
| SR-1 `0-context-snapshot.md §D` 措辞 | minor / SR-1 | ⏭️ **不在本轮**（评审分流给 `ai-review --reconcile`） | 无改动 | 暂态不一致已记账（不确定项 2） |

> revision 1~7 的 §B-A1..A9 全部改动见 `revisions/{2,3,4,5,6,7}-coding-snapshot.r*.md`；本轮全部保留，未回退任何一项。
