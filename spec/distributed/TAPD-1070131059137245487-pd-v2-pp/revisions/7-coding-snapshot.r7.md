---
spec_version: "1"
spec_type: coding-snapshot
id: "1070131059137245487"
revision: 7
---

## 修复轮次记录【revision 7】

- **本轮不是"修 verify 报告"，是施工 `1-change-plan.md` revision 3 新增的 Phase A′（§B-A9，A9-1..A9-8）**。
- 上游触发：历史评审的 F-2..F-9 + SR-1/SR-2（摘要保留在 `meta.yaml.status_history`），由 `/ai-design --redo` 收口成 §B-A9。
- **不针对任何一版 `3-verify-report.md` 的 compile/unit 归因**：rev6 的 `compile=pass` / `506 pass / 0 fail` 已在 `meta.yaml` 被置 `stale=true`（绑定 pre-rebase 树），本轮从零重建证据。
- **用户范围红线（2026-09-14）**：「PP 并行功能不应干涉和改变任何 prefix Cache 的实现，rebase 冲突按 master 方案」。A9-1 因此从"补回 clamp"翻转为"整体撤回 master"；state slot 过量准入守卫按用户 2026-09-14 指示**另开基线 master 的非 PP MR**，本 MR 只做 PP。

### 本轮各 A9 项落地明细

**A9-1（P0，F-3）`GlobalCacheQueryHook` 整体撤回 master** — 5 步全部完成：
1. `csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.h`：删除第 5 形参 `state_slot_usable_capacity` 及成员/注释，回到 master 4 参声明（`.cpp` 本就是 master 全文，未动）。
2. `csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook_test.cpp`：整段删除 `QueryHookSlotClampTest`（77 行，含 `MakeHook(size_t)`）。
3. `csrc/engine/inference_engine.cpp:525-536`：调用点收窄为 4 实参，连带删除 `ModelUsesPerRequestStateSlot(*base_cfg) ? GetStateSlotUsableCapacity(runtime_config) : 0` 与日志字段 `state_slot_usable_capacity`。
4. `csrc/pd_v2/mooncake/mooncake_engine_connector.cpp:511-534`：重写 `ReserveCompressorSlot` 的重试注释——原文以 clamp 为前提断言"并发在上游有界"，撤回后该前提失效。新注释区分两种失败源（① 调度器 in-flight 集与 executor free-list 的瞬时不一致，重试有效；② `max_pp_batch_num == 1` 下的真实超订，重试无效），并指向 `1-change-plan.md section G` 的独立议题。
5. `csrc/models/base/base_model_config.h:122-140`：`ModelUsesPerRequestStateSlot` 保留（唯一非定义引用点已删），注释改写为"调度器**不**以该谓词做准入门限"，指向 `1-change-plan.md section G`。

**A9-2（P0，编译错误 ②，F-4 定夺路线 (b)）采纳上游「D 端自查 prefix cache」** — `csrc/pd_v2/decode/pd_v2_decode_hook.cpp:246-255`：删除 DSv4 强制清零分支（`offset` / `cached_block_count` / `swa_cached_block_count` 改为上报真实值），删除 `ModelUsesDsv4Attention()` 唯一调用点（该函数上游已无定义 → 这是编译错误 ②）。原逻辑保留为一段历史说明注释。

**A9-3（SR-1，minor）/ A9-4（SR-2，minor）** — 纯文档项，已由 `/ai-design --redo` 写入 `1-change-plan.md §B-A9` 与 `0-context-snapshot.md §D`（context-snapshot revision 4）。本轮无代码改动。

**A9-5（P2，F-6）SWA `missing` 的 ERROR 行补定位字段** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:513-527`：`missing>0` 的 ERROR 行补齐 `p_offsets` / `d_offsets` / `W` / `swa_cached`，使三源 `any_failed` 中的这一条可现场定位。

**A9-6（P2，F-7）`swa_block_ptrs` fail-safe 清空改为显式失败** — 三处：
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.h:127-132`：`ReqDispatchPlan` 新增 `bool swa_broken = false;`（TU 内部字段，不跨 TU、不进 wire/IPC）。
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:199-222`（`BuildDispatchPlans`）：长度不一致时清空 `swa_block_ptrs` 的同时置 `plan.swa_broken = true`。
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:619-641`（`emit_swa_c128`）：在**层区间 gate 之后**加 `swa_broken && matched_layer_range && peer_expects_swa` → `any_failed`。放在 gate 之后是关键：合法地不持有 SWA 层的 stage 不会被这条判失败。新增 `peer_expects_swa`（对端确实广告了 SWA 池且 block ids 非空）避免对无 SWA 需求的对端误失败。

**A9-7（P1，F-2，自 `20260909-1740` 结转）层区间 gate 的 `any_failed` 行为断言** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_topology_test.cpp`（+173 行）：
- 新增 T15(a) `SwaWithoutLayerRangeMatchDropsStateAndFailsRequest`：stage 层区间 `[0,2]/[3,5]/[6,8]` vs 本 rank `[0,8]` → 断言 FA 写入非空、**零** SWA 写入（靠 `kSwaBaseVa = 0x9000` 远高于所有 FA base，可只用 `target_va` 判定）、`CompletedCountForTest()==0` 且 `FailedCountForTest()==1`。
- 新增 T15(b) `SwaWithMatchingLayerRangeWritesAndSucceeds`（对照组）：单 stage `[0,8]` → 恰 1 条 SWA 写入（`target_va == kSwaBaseVa`、`length == kSwaBlockSize`、`source == swa_src.data()`）、`Completed==1` / `Failed==0`。防 gate 过度触发。
- 观测手段：`RecordingConnector`（`GetInflightBatchIds()` 默认返回 `{}`）+ 真实 `PdV2KvBarrier`（`ipc_func_wrapper = nullptr` 合法），`ProcessOne` 立即以 `dispatch_failed` 结论收尾 → `CompletedCountForTest()` / `FailedCountForTest()` 就是断言面。
- 配套：`RecordingConnector` 补 `GetLocalSwaPoolShape` override；新增 `MakeStageWithSwa` / `MakeSwaReq` / `WaitForBarrierOutcomes` 辅助。
- **A9-6 的 T14 同步落地**：`csrc/pd_v2/prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp` 的 `SwaPtrMismatchDropsSwaKeepsFa` 改写为 `SwaPtrMismatchFailsRequestKeepsFaAttempt`，尾部补 `Completed==0` / `Failed==1`（FA 仍落盘、远端 SWA 池全零的既有断言保留）。经实读代码确认：`swa_block_ptrs` 被清空后 `:459` 的 SWA 写 gate 被跳过、`missing` 不会自增，所以该用例只有 A9-6 这一条失败源，断言"恰好 1"是成立的。

**A9-8（P2，F-9）`WarnPlainCompressorAlloc` 静默窗口** — `csrc/executor/inflight_resource.cpp:42-82`：`n % 1000` 改为时间门限（前 8 次全打，其后每 10s 至多 1 条，每条都带 `occurrences=<累计>`），用 `std::atomic` + CAS 保证同一窗口只有一个线程打印；新增 `#include "profiler/timer.h"`。

### 施工中对 `1-change-plan.md` 的两处勘误（已回写 plan revision 3，容器侧按新判据执行）

1. **T12 判据勘误**：原文的 `git diff aea19294 HEAD -- csrc/batch_scheduler/` 会假失败——该目录另有 4 个 PP 本体文件合法分叉（`event_driven_schedule_processor.cpp` / `_test.cpp` / `pd_v2_multi_scheduler_test_helper.{h,cpp}`）。判据收窄为 glob `git diff aea19294 -- 'csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook*'`。
2. **T18 用例总数勘误**：`506` 不可直接沿用（A9-1 删 4 例、A9-7 加 2 例、A9-6 改写 1 例不增减）→ 预期 ≈ **504**，且判据改为**逐 target 对账用例名集合**，差异只允许出现在上述三处。

### 本轮新发现的前置修复（非新增设计项）

`csrc/pd_v2/prefill/pd_v2_kv_dispatcher_topology_test.cpp` 的 `FakeBlockAllocator` **原本就编译不过**：上游 `4445868f`（[perf] Build forward requests incrementally, MR !1841）把 `BlockAllocatorInterface::AppendBlockPtrs(...)` 改成纯虚，该 fake 早于此改动 → `invalid new-expression of abstract class type`，失败实例化点在**既有**的 `MakeReq`（`:155`），不在本轮新增代码里。
`git show aea19294:<该文件>` 报 "exists on disk, but not in 'aea19294'" → 该文件整体是本分支净新增，修它属本需求范围，无需回 `ai-design` 补 §B（与 rev6 "机械修复使 target 可构建" 同一先例）。修法：加一行委托 override（`return GetBlockPtrs(blocks, addrs);`），与 `split_fuse_fake_test.cpp:64` 的等价实现一致。

---

## Summary Card【必读】

- **改动范围（implementation_scope）**：11 个文件（8 生产 + 3 测试，`git diff HEAD --stat -- csrc/`：+293 / −154）。
  - 生产：`global_cache_query_hook.h`、`inference_engine.cpp`、`mooncake_engine_connector.cpp`、`base_model_config.h`（A9-1）、`pd_v2_decode_hook.cpp`（A9-2）、`pd_v2_kv_dispatcher.{h,cpp}`（A9-5/A9-6）、`inflight_resource.cpp`（A9-8）。
  - 测试：`global_cache_query_hook_test.cpp`（A9-1 删段）、`pd_v2_kv_dispatcher_topology_test.cpp`（A9-7 新增 2 例 + 前置 override 修复）、`pd_v2_kv_dispatcher_split_fuse_fake_test.cpp`（A9-6/T14 改写 1 例）。
- **调用链摘要（call_chain_summary）**：
  - A9-1 收窄面已闭合：全仓 `grep -rn state_slot_usable_capacity csrc/` **零命中**；`ModelUsesPerRequestStateSlot` 与 `GetStateSlotUsableCapacity` 定义保留（后者仍被 `deepseek_v4_compressor_slot_resource.cpp` 使用）。
  - A9-2 下游：`pd_v2_decode_hook.cpp` → `mooncake_engine_connector_decode.cpp`（wire）→ `pd_v2_kv_dispatcher.cpp:392`（`plan.cached`）/ FA 写循环起点 / SWA `d_begin`。**wire 字段名与结构未变，只是取值从"DSv4 恒 0"变成真实值。**
  - A9-6 的 `swa_broken` 只在 `pd_v2_kv_dispatcher.cpp` 内部流转（`BuildDispatchPlans` 写 / `emit_swa_c128` 读），不跨 TU、不进 wire/IPC。
  - A9-8 的门限是文件内 `static`，唯一调用点同文件。
- **兼容风险（compat_risks）**：
  - **A9-2 有语义兼容问题（无 msgpack 兼容问题）**：旧 Prefill（按 `cached=0` 全量写）配新 Decode（上报真实 `cached>0` 且持有共享块）**会直接覆写共享 KV**，不会解析失败。P/D 必须同版本成对部署/回滚（§I 既有约束，本轮使其不可放松）。
  - A9-1 撤回后 `csrc/batch_scheduler/event_driven_scheduler/` 在本需求的净差为空，这是**终态**：state slot 过量准入守卫另立基线 master 的非 PP MR（用户 2026-09-14 指示），**验收本需求时不得把该风险记为回归**。
  - Phase A′ 不可单独回滚（A9-1/A9-2 是当前 HEAD 的编译前置）。若 T17 暴露 A9-2 问题，回退方向不是"回滚 A′"而是 §F 的路线 (a)，而该路线与范围红线冲突 → **必须先回到用户重新定夺，ai-go / ai-verify 不得单方面执行**。
- **测试前置（test_prep）**：见下节。首轮验证关注点 = T12(2)（`QueryHookSlotClampTest` 已消失、master 既有用例全绿）、T15（A9-7 两个新例）、T14（改写例）、**T17（A9-2 的唯一端到端证据）**。
- **需回源（needs_reread）**：`1-change-plan.md` §A 范围红线块 / §B-A9 全节 / §E T12~T18 / §F Phase A′ 回滚 / §G 末三条 / §Env；`0-context-snapshot.md §D` 四条约束。

---

## Verification Handoff【必填】

### 本地自检能力：**部分自检，且本轮实际执行了（这是历轮首次）**

`1-change-plan.md §Env` 判定"能，且本轮必须做"，已执行：

| 项 | 结果 | 证据 |
|----|------|------|
| 全量生产编译 | **PASS** | 后台 `make -j`，`[100%] Linking CXX shared library ../../lib/libtorch_serving.so` / `Built target torch_serving`，exit code **0**。`build/lib/libtorch_serving.so` mtime 已刷新（4.1 GB，2026-09-14 12:45）。A9-1 / A9-2 两个 P0 硬编译错误在此被证伪。 |
| 单测编译 + 运行（5 target） | **102 pass / 0 fail** | 见下表 |

按 memory `ksanallm-unit-test-external-build` 的方式：`build_test` 无 test target，逐 TU 外部编译（`-fno-access-control` + gtest/gmock include + `-lgcov` + `-std=c++17 -fPIC`），链接刚构建出的 `build/lib/libtorch_serving.so` + `libloguru.so` + `libpython3.10.so` + `build_test/lib/libgtest*.a`，跑测前 `export PYTHONPATH=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages`、`GCOV_PREFIX=<scratch>`。

| target | 结果 | 覆盖的 A9 项 / 判据 |
|--------|------|--------------------|
| `pd_v2_kv_dispatcher_topology_test` | **4/4 PASS** | A9-7（T15(a)/(b) 两个新例）+ 前置 `AppendBlockPtrs` override 修复 |
| `pd_v2_split_fuse_transfer_fake_test` | **13/13 PASS** | A9-6（T14 改写例 `SwaPtrMismatchFailsRequestKeepsFaAttempt`）+ T16 的 `SwaPairsByFaOffsetAndFailsOnMissing`（rebase 新增，历轮从未运行，本轮**首次实跑通过**） |
| `global_cache_query_hook_test` | **22/22 PASS**（3 suite） | T12(2)：master 既有用例全绿，`QueryHookSlotClampTest` 已不在用例列表（全仓 grep 零命中） |
| `inflight_resource_test` | **31/31 PASS** | A9-8 时间门限无回归 |
| `pd_v2_decode_hook_test` | **32/32 PASS** | A9-2（T13 `SubmitDsv4ReportsPrefixHintsAsIs` 等），且 rev6 的 mock 修复未回归 |

补充静态判据（T12）：
- `git diff aea19294 -- 'csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook*'` → **输出为空**（A9-1 闭合）。
- `grep -rn state_slot_usable_capacity csrc/` → **零命中**。
- `grep -rn ModelUsesDsv4Attention csrc/` → 仅 `pd_v2_decode_hook.cpp:247` 的历史说明**注释**，无代码引用。

> ⚠️ 这一节**不能替代**容器侧的权威编译与全量单测。容器 verify 必须自己从零重新编译并跑满 18 个 target（T18）。本地只跑了 5 个直接相关 target，**另外 13 个 target 本轮未跑**。

### 增量单测范围（unit_test_targets）

18 个 target 全量（T18 要求逐 target 对账用例名集合）。`*` = 本轮核心：

`global_cache_query_hook_test` *、`pd_v2_kv_dispatcher_topology_test` *、`pd_v2_split_fuse_transfer_fake_test` *、`pd_v2_decode_hook_test` *、`inflight_resource_test` *、`pd_v2_engine_connector_fake_test` *、`schedule_output_test` *、`pd_v2_connector_interface_test`、`pd_v2_decode_topology_sync_test`、`pd_v2_prefill_completion_test`、`pd_v2_peer_selector_test`、`pd_v2_wire_test`、`pd_v2_kv_dispatcher_epoch_test`、`pd_v2_kv_dispatcher_routing_test`、`pd_v2_kv_barrier_test`、`pd_v2_prefill_endpoint_test`、`event_driven_schedule_processor_test`、`engine_test`、`ipc_test`

（后 3 个带 `*` 的核心 target 是 rebase 冲突消解中被改却从未运行的文件，本地未覆盖：`pd_v2_engine_connector_fake_test`（`DecodeTarget[]`→`DecodeTopology` 改写）与 `schedule_output_test`（`swa_block_idx_offsets` 往返断言）。）

### 覆盖缺口对照（§E 测试要点逐条）

| 测试点 | 覆盖状态 |
|--------|---------|
| T12（A9-1 撤回闭合，3 条二元判据） | ✅ 三条全部本地核实（静态 diff 空 + 22/22 target 绿 + grep 零命中）。判据按上文勘误 1 收窄为 glob。 |
| T13（A9-2 `SubmitDsv4ReportsPrefixHintsAsIs`） | ✅ `pd_v2_decode_hook_test` 32/32 本地通过 |
| T14（A9-6 长度不一致 → FA 照常 + SWA 不写 + 请求失败） | ✅ `SwaPtrMismatchFailsRequestKeepsFaAttempt` 本地通过 |
| T15（A9-7 层区间 gate 行为断言 (a)+(b)） | ✅ 两个新例本地通过 |
| T16（`SwaPairsByFaOffsetAndFailsOnMissing` 实跑 + `schedule_output_test` + `pd_v2_engine_connector_fake_test`） | 🟡 **部分**。前者本地首次实跑通过；后两个 target 本地未编译未跑 → **容器侧必跑**。 |
| T17（integration，A9-2 的唯一端到端证据） | ❌ **未覆盖，本地不可能覆盖**。需 skill `pd-pp2-test`：SWA 模型（DeepSeek-V4 系）全量 43 层、tp=4 pp=2 双节点，同 prompt 连发两次（第二次必然命中 D 侧 prefix cache），断言第二次输出连贯不乱码。乱码/重复 = A9-2 跳过链路有洞。 |
| T18（回归，18 target 全量，`compile=pass` 必须有实际 Building/Linking 动作） | 🟡 **部分**。生产侧全量编译本地已 PASS（有实际 Linking 动作）；单测侧本地只 5/18 → 容器侧必须跑满 18 并逐 target 对账用例名集合，预期总数 ≈ 504。 |

### 是否需要集成测试：**是**（`pending_integration_decision`，见 F7）

`integration_test_requested = true`。T17 是 revision 3 的**强制项**，A9-2 改的是"哪些块被跳过不写"，只有真机 PD + prefix 命中才能证伪，单测无法覆盖。自动化程度：**需人工触发**（多机拉起 prefill/decode PD 服务，走 `pd-pp2-test` skill），结果可自动断言（输出连贯性 + 完成条数 + 可选 `KLLM_PD_KVCHK`）；环境拉起与对端机可达性需人工确认。

> 前轮阻塞项仍在：`meta.yaml.artifacts.verify-report.integration.blocked_by` 记录对端机 `29.226.50.79` sshd/decode 端口不可达。**若本轮仍不可达，integration 必须记 `not_run` + `blocked_by`，不得降级为 3 层裁剪模型冒充通过。**

### 已知不确定项（供容器侧失败归因参考）

1. **【可能导致测试失败】`pd_v2_engine_connector_fake_test` / `schedule_output_test` 本地未跑**。这两个文件在 rebase 冲突消解中被改写（`DecodeTarget[]`→`DecodeTopology`、`swa_block_idx_offsets` 往返）且历轮从未运行。若在此处失败，归因倾向 **rebase 冲突消解遗留**，而非 A9-1..A9-8。
2. **【可能导致测试失败】A9-2 新暴露的失败面**：P 侧 SWA 集合可能因自身滑窗有效性截断而缺少 D 侧 `d_want` 窗口内的某个 FA 索引 → `missing>0 → any_failed → kFailed`（可见失败，非静默乱码）。触发条件：P/D 两侧 prefix 命中长度差异大，或 `SwaWindowBlockNum()` 的 W 口径两端不一致（`sliding_window_size` 与 `block_token_num` 必须两端相同）。A9-5 的 ERROR 行已带齐 `p_offsets/d_offsets/W/swa_cached` 足以现场定位。**若 T17 大量触发该失败，说明路线 (b) 在本仓 W 口径下不成立 → 按 §F 回到用户定夺，不得自行改走路线 (a)。**
3. **【证据失效，禁止引用】** memory `pd-v2-pp-swa-rebase` 里"V4 cross-stage compressor c4/c128 KV byte-equality VERIFIED (`KLLM_PD_KVCHK`)"是在"D 关 prefix cache、全量传输"下取得的。A9-2 之后传输是**部分**的（跳过共享前缀块），比较基准已变。**T17 通过前，不得在任何产出物里声称 SWA/compressor 跨 stage 路径已验证。**
4. **【禁止重复归因】** `engine_test::ModelDriverTest.ConvertMultimodalEmbeddingWithPyObjects` 是既有 `test_infra_issue`（嵌入式解释器需 `PYTHONPATH` 指向 env-3.10 site-packages 才能 `import torch`），与本轮零交集，**不得归因 code_bug，不得消耗 verify_attempts**。
5. **【禁止记为回归】** state slot 过量准入（`max_pp_batch_num == 1` 下 in-flight cap `2 * max_batch_size` > slot 池 `max_batch_size * max_pp_batch_num`）：A9-1 撤回后本分支行为与 master 同等，用户 2026-09-14 明确另开基线 master 的非 PP MR 解决。
6. **【版本核对提示】** 本轮 11 个 csrc 改动已于 2026-09-14 commit，`produced_by_commit = 9e120ea5`，`working_tree_dirty = false`。本地全量编译与 5 个 target 的单测证据取自与 `9e120ea5` 在 `csrc/` 下逐字节相同的工作区快照。同一次整理另落了 `4471d651`（纯 clang-format 回退，16 文件，仅空白，零行为变化，位于 `46b56199` 与 `9e120ea5` 之间），验证对象为 `9e120ea5` 整树。分支现有提交序列：`aea19294`(master 基线) → `cb3a322a`(PP 本体) → `46b56199`(tmp) → `4471d651`(style) → `9e120ea5`(A9)。
7. **【范围声明】** 本 MR 只做 PP 并行（用户 2026-09-14 指示）；`0-clarification.md` / `1-change-plan.md` 的 TAPD 同步在上一轮因脚本凭证失败（F2）未完成，记录在 `meta.yaml.tapd_sync.last_attempt`，与本轮代码无关。

---

## §B-A9 施工对照

| 项 | 优先级 / finding | 状态 | 落地文件:行 | 本地验证 |
|----|----------------|------|------------|---------|
| A9-1 `GlobalCacheQueryHook` 撤回 master（5 步） | P0 / F-3 | ✅ 完成 | `global_cache_query_hook.h`、`global_cache_query_hook_test.cpp`（−77）、`inference_engine.cpp:525-536`、`mooncake_engine_connector.cpp:511-534`、`base_model_config.h:122-140` | ✅ T12 三判据 + `global_cache_query_hook_test` 22/22 |
| A9-2 采纳上游 D 端自查 prefix cache，删 DSv4 清零 | P0 / F-4(b) | ✅ 完成 | `pd_v2_decode_hook.cpp:246-255` | 🟡 编译 PASS + `pd_v2_decode_hook_test` 32/32；**行为闭环待 T17** |
| A9-3 补记 SWA FA-全局索引配对机制 | minor / SR-1 | ✅ 完成（文档） | `1-change-plan.md §B-A9`、`0-context-snapshot.md §D` | n/a |
| A9-4 放宽「wire 与 Lite 字段一致」表述 | minor / SR-2 | ✅ 完成（文档） | `0-context-snapshot.md §D` | n/a |
| A9-5 SWA `missing` ERROR 行补定位字段 | P2 / F-6 | ✅ 完成 | `pd_v2_kv_dispatcher.cpp:513-527` | ✅ 编译 PASS（纯日志，无行为变更） |
| A9-6 `swa_block_ptrs` 清空 → 显式失败 | P2 / F-7 | ✅ 完成 | `pd_v2_kv_dispatcher.h:127-132`、`.cpp:199-222`、`.cpp:619-641` | ✅ T14 `SwaPtrMismatchFailsRequestKeepsFaAttempt` |
| A9-7 层区间 gate 的 `any_failed` 行为断言 | P1 / F-2 | ✅ 完成 | `pd_v2_kv_dispatcher_topology_test.cpp`（+173） | ✅ T15(a)/(b) 均 PASS（4/4） |
| A9-8 `WarnPlainCompressorAlloc` 时间门限 | P2 / F-9 | ✅ 完成 | `inflight_resource.cpp:42-82` | ✅ `inflight_resource_test` 31/31 |
| F-5 流程约束（A′ 落地后必须重跑全量 verify） | P1 | 🟡 移交容器侧 | 无代码改动 | T18：18 target 全量，逐 target 对账用例名集合，预期 ≈ 504 |

> revision 1~6 的 §B-A1..A8 历史已汇总到当前 `2-coding-snapshot.md` 与 `meta.yaml.status_history`；按精简策略不再保留逐轮归档文件。本轮全部保留，未回退任何一项。
