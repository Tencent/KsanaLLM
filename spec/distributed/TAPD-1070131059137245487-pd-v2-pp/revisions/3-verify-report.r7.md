---
spec_version: "1"
spec_type: verify-report
id: "1070131059137245487"
revision: 7
produced_at: 2026-09-14T15:45:00+08:00
produced_by_env: container
consumes_handoff: 2-handoff-manifest.json
handoff_produced_by_commit: 9e120ea5
verified_at_commit: 5717b7b9
---

## 0. Summary Card【必读】

- **compile: result=pass** — 权威重编，**433 次 Building/Linking 实际动作**，exit 0，0 error，`libtorch_serving.so` 重新链接（mtime 15:08，4.1 GB）。满足 manifest `unit_test_pass_criteria.compile_pass_requires_real_work`。
- **unit: pass=577 / fail=0 / result=pass** — `unit_test_targets` **19 条全部构建成功、全部通过**，含两个"从未运行过"的最高风险 target（`pd_v2_engine_connector_fake_test` 23/23、`schedule_output_test` 21/21）。
- **integration: not_run** — 归因 `test_infra_issue`（环境阻塞，非代码缺陷）。对端机 `29.226.50.79` sshd(9753) 拒连、decode 端口 8089/8189 closed；本机 ssh 客户端自身 `OpenSSL version mismatch. Built against 30000050, you have 30400010` 不可用。**T17 仍无行为证据**。
- **静态判据 T12-1 / T12-3a / T12-3b：全过**。
- **归因**：无 `compile_error`、无 `code_bug`、无 `spec_drift`。唯一 `test_infra_issue` 是 integration 的环境阻塞。**verify_attempts 不消耗，保持 2。**
- **发现 1 个文档缺陷（非代码）**：manifest `unit_test_pass_criteria` 的"预期总数 ≈504"与"差异只允许出现在 3 个 target"两条判据本身不成立，基线取错。已在 §B.3 用**对 master `aea19294` 的逐 target 用例名集合对账**替代，并给出可复算的 549 + 33 − 5 = 577 全量分解。
- **建议下一步**：compile+unit 双 pass → `status: pending_verification → verifying`，可跑 `ai-review --mode=verify_informed`。**F-2（A9-6/A9-7 的 `any_failed` 端到端行为）在单测层已闭环、在集成层仍 open**，须继续显式标注。

---

## A. Compile 结果【必填，前置于 Unit】

- **是否通过：是**

### A.1 执行方式（为什么这次不是空转增量构建）

rev6 的 compile 证据失效的原因是"增量构建零动作"。本轮先把**本分支相对 master `aea19294` 有差异的 83 个 `csrc/` 文件全部 `touch`**，再跑全量 `make -C build -j`，强制这批 TU 及其头文件依赖方真实重编 + 全库重链：

```
$ git diff --name-only aea19294 HEAD -- csrc/ | wc -l
83
$ xargs -a /tmp/v7_changed.txt touch && make -C build -j
...
[100%] Linking CXX shared library ../../lib/libtorch_serving.so
[100%] Built target torch_serving
EXIT=0
```

| 指标 | 值 |
|------|-----|
| exit code | **0** |
| `Building` / `Linking` 行数 | **433**（非零动作，真实构建） |
| `Built target` 行数 | 257 |
| `error:` / `Error` 命中 | **0** |
| `libtorch_serving.so` | 重新链接，mtime **15:08**，4 125 939 480 B |
| 全量日志 | `/tmp/verify_compile.log`（1968 行） |

### A.2 /ai-review 20260914-1055 报的两个 P0 硬编译错误：确认已消除

| review 编号 | 断言 | 本轮结论 |
|---|---|---|
| F-3 | `GlobalCacheQueryHook` .cpp 取 master 4 参构造定义、.h 留 5 参声明 → no declaration matches | **证伪/已修**：A9-1 把 .h 回退到 master，编译零 error |
| F-4 | `ModelUsesDsv4Attention()` 在 `pd_v2_decode_hook.cpp` 被调用但上游无定义 | **证伪/已修**：A9-2 删调用点，全树仅剩一条历史注释（见 §B.4 T12-3b） |

### A.3 工具链/环境标识

- 编译：`build/` 树（`WITH_TESTING=OFF`），`make -C build -j`，g++ / nvcc 走 CMakeCache 既有配置。
- 未做非 CUDA 后端编译：manifest `extra_build_requested.non_cuda_backend_compile=false`（A9-1..A9-8 无新的 CUDA 作用域改动），遵从。

---

## B. Unit 测试结果【必填】

- 前置条件：Compile=pass，已满足。
- 构建方式：按 memory `ksanallm-unit-test-external-build` 逐 TU 外部编译 + 链接**本轮刚重链的** `build/lib/libtorch_serving.so`。驱动脚本 `/tmp/vbuild.py`，产物 `/tmp/vt/<target>/`，结果日志 `/tmp/vt/res/<target>.log`。
- 运行环境：`PYTHONPATH=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages`、`GCOV_PREFIX=/tmp/vt/gcov`。

### B.1 逐 target 结果（19/19 构建成功，19/19 全绿）

| # | target | 构建 | 结果 | 备注 |
|---|--------|------|------|------|
| 1 | `ipc_test` | OK | **211/211 pass** | 34 suites，含 `pd_v2_compressor_slot_test` |
| 2 | `event_driven_schedule_processor_test` | OK | **82/82 pass** | |
| 3 | `pd_v2_decode_hook_test` ★primary | OK | **32/32 pass** | A9-2 / T13 |
| 4 | `inflight_resource_test` ★primary | OK | **31/31 pass** | A9-8 时间门限告警 + FIX-2/FIX-3 |
| 5 | `engine_test` | OK | **28/28 pass** | `ConvertMultimodalEmbeddingWithPyObjects` **OK (694 ms)**，设 PYTHONPATH 后通过；**仍记 `test_infra_issue`，不消耗 attempts** |
| 6 | `pd_v2_engine_connector_fake_test` ★primary | OK | **23/23 pass** | **rebase 改写后首次实跑**（`DecodeTarget[]`→`DecodeTopology`） |
| 7 | `global_cache_query_hook_test` ★primary | OK | **22/22 pass** | **T12-2 闭环**，见 §B.4 |
| 8 | `schedule_output_test` ★primary | OK | **21/21 pass** | **rebase 改写后首次实跑**（`swa_block_idx_offsets` / DecodeTopology 往返） |
| 9 | `pd_v2_wire_test` | OK | **18/18 pass** | |
| 10 | `pd_v2_prefill_completion_test` | OK | **18/18 pass** | rev3 的 kv_done/overall 超时用例仍绿 |
| 11 | `pd_v2_peer_selector_test` | OK | **17/17 pass** | 含 PP group 4 例 |
| 12 | `pd_v2_kv_dispatcher_routing_test` | OK | **16/16 pass** | |
| 13 | `pd_v2_split_fuse_transfer_fake_test` ★primary | OK | **13/13 pass** | A9-6 改写的 `SwaPtrMismatchFailsRequestKeepsFaAttempt` |
| 14 | `pd_v2_prefill_endpoint_test` | OK | **11/11 pass** | |
| 15 | `pd_v2_connector_interface_test` | OK | **11/11 pass** | 延后项 FIX-9 的 `:139` 既有断言仍绿 |
| 16 | `pd_v2_kv_barrier_test` | OK | **8/8 pass** | |
| 17 | `pd_v2_kv_dispatcher_epoch_test` | OK | **6/6 pass** | |
| 18 | `pd_v2_decode_topology_sync_test` | OK | **5/5 pass** | |
| 19 | `pd_v2_kv_dispatcher_topology_test` ★primary | OK | **4/4 pass** | A9-7 的两个 T15 新例，见 §B.2 |
| | **合计** | **19/19** | **577 pass / 0 fail** | |

失败详情：**无**。

### B.2 F-2（层区间 gate 的 `any_failed` 行为）在单测层闭环

`pd_v2_kv_dispatcher_topology_test` 4 例全绿，其中 A9-7 新增两例正是 20260909-1740 结转、rev6 仍"零行为证据"的那条 gate：

- `PdV2KvDispatcherTopology.SwaWithoutLayerRangeMatchDropsStateAndFailsRequest` — 层区间不匹配 ⇒ 零 SWA 写 + 请求失败
- `PdV2KvDispatcherTopology.SwaWithMatchingLayerRangeWritesAndSucceeds` — 对称切分对照组 ⇒ 1 次 SWA 写 + 请求成功

**单测层 F-2 关闭；集成层（T17，对称切分下不误触发的真机确认）仍 open**，见 §C。

### B.3 T18 对账：manifest 的判据基线取错，已用 master 基线替代

manifest `unit_test_pass_criteria` 写"预期总数 ≈504，差异只允许出现在 `global_cache_query_hook_test`(−4) / `pd_v2_kv_dispatcher_topology_test`(+2) / `pd_v2_kv_dispatcher_split_fuse_fake_test`(重命名 1)"。这条判据**本身不成立**，两个独立原因：

1. **基线树不同**：≈504 是从 rev6 的 506 推的，而 506 绑定的是 **rebase 前**的树（`136c6675`）。manifest 自己的 `prior_failure_summary` 也承认 rev6 两项证据 `stale=true`。rebase 引入的**上游 master 新增用例**完全没被计入。
2. **target 集合不同**：rev6 是 18 条、含 `pd_v2_executor_connector_fake_test`(17)；本 manifest 是 19 条、去掉了它，加进了 `global_cache_query_hook_test` 与 `pd_v2_engine_connector_fake_test`。两个总数不可直接相减。

**替代判据（本轮实际执行）**：对这 19 个 target 的每个测试文件，用正则抽 `TEST/TEST_F/TEST_P` 的 `Suite.Case` 名集合，与 `git show aea19294:<同路径>` 的集合逐名对账。结果**完全可解释、可复算**：

| 项 | 用例数 |
|---|---|
| master `aea19294` 同 19 target 基线 | **549** |
| 本分支净新增（branch-only） | **+33** |
| 本分支替换掉的 master 用例（重命名/语义替换） | **−5** |
| **合计（= 实测运行数）** | **577** ✅ |

**逐 target 差异明细（其余 12 个 target 与 master 逐名完全一致，零差异）**：

| target | now / master | branch-only | 替换掉的 master 用例 | 归属 |
|---|---|---|---|---|
| `inflight_resource_test` | 31 / 19 | +13（`AllocWithSlot*` 7 例、`ExhaustPool{ParksOnDegradedSlot,RefusesTryAlloc}`、`FreeDoesNotRecycleDegradedSlot`、`InitReservesDegradedSlot`、`AdoptConflictFallsBackWithoutThrowing`、`ProcessAdoptsChiefAdvertisedSlot`） | −1 `ExhaustPoolTriggersCheck` | rev5 FIX-2/FIX-3（领养校验 + 不抛异常改停靠降级 slot）+ A9-8。`ExhaustPoolTriggersCheck` 被 `ExhaustPoolParksOnDegradedSlot` 取代，正是 FIX-3 的语义变更 |
| `pd_v2_decode_topology_sync_test` | 5 / 0 | +5（文件本分支净新增） | — | rev4 F-1/F-2 |
| `pd_v2_kv_dispatcher_topology_test` | 4 / 0 | +4（文件本分支净新增，含 A9-7 两例） | — | **manifest 只允许 +2，实际 +2 是相对 rev6 的 2 例；相对 master 该文件整体是新的** |
| `pd_v2_peer_selector_test` | 17 / 13 | +4（`PpGroup*` / `DistinctPpGroupIds*`） | — | PP group 选路本体 |
| `pd_v2_prefill_completion_test` | 18 / 15 | +3（`KvDoneTimeoutMeasuredFromComputeFinishNotAdmit` / `OverallBackstopFiresWhenComputeNeverFinishes` / `WorkerKvDoneFailureSendsKFailed`） | — | rev3 P1-4 超时拆分 |
| `pd_v2_wire_test` | 18 / 18 | +3（`*MultiStageTopology` / `*DecodeRankStateTarget*` 2 例） | −3（`*MultiTarget` / `*DecodeTarget*` 2 例） | PP 的 `DecodeTarget[]`→多 stage topology 线格式改写，1:1 替换 |
| `schedule_output_test` | 21 / 21 | +1 `SerializePdV2DecodeTopologyRoundTrip` | −1 `SerializePdV2DecodeTargetsRoundTrip` | 同上，1:1 替换 |
| `pd_v2_split_fuse_transfer_fake_test` | 13 / 13 | +1 `SwaPtrMismatchFailsRequestKeepsFaAttempt` | −1 `SwaPtrMismatchDropsSwaKeepsFa` | **A9-6**（丢弃改 `any_failed`），manifest 唯一说对的那条 |
| `global_cache_query_hook_test` | 22 / **22** | **0** | **0** | **A9-1 逐名回到 master** |
| `event_driven_schedule_processor_test` | 82 / 82 | 0 | 0 | rev6 的 65 是 rebase 前基线 |
| `engine_test` | 28 / 28 | 0 | 0 | rev6 的 16 是 rebase 前基线 |
| `pd_v2_decode_hook_test` | 32 / 32 | 0 | 0 | rev6 的 28 是 rebase 前基线 |
| `ipc_test` | 211 / 211 | 0 | 0 | rev6 的 209 是 rebase 前基线 |

**结论**：19 个 target 的用例名集合与 master 的差异，逐条都能映射到本需求（PP 本体 / rev3~rev5 修复 / A9）的已记录改动，**没有一条无主的用例增减**。

> 建议 `ai-go` 下一轮把 manifest 的 T18 判据改成"对 master `aea19294` 逐 target 名集合对账"，删掉"≈504"这个绑定在 stale 树上的数字。

### B.4 静态判据（manifest `static_criteria`）

| id | 命令 | 期望 | 实测 | 判定 |
|---|---|---|---|---|
| T12-1 | `git diff aea19294 -- 'csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook*'` | 空输出 | **空输出** | ✅ |
| T12-3a | `grep -rn state_slot_usable_capacity csrc/` | 零命中 | **零命中（rc=1）** | ✅ |
| T12-3b | `grep -rn ModelUsesDsv4Attention csrc/` | 只剩 `pd_v2_decode_hook.cpp:247` 的历史说明注释 | **仅 1 命中，正是 `csrc/pd_v2/decode/pd_v2_decode_hook.cpp:247` 的注释行** | ✅ |
| T12-2 | 跑 `global_cache_query_hook_test` | master 时代用例全过 且 `QueryHookSlotClampTest` 不在列表 | **22/22 pass，3 suites；用例名集合与 master 逐名相同（§B.3），`QueryHookSlotClampTest` 不存在** | ✅ |

T12-1 用的是 manifest 指定的**窄 glob**。已复核 manifest 的告警成立：整目录形式 `-- csrc/batch_scheduler/` 确有 4 个 PP 本体文件合法分叉，会给出假失败。

---

## C. Integration 测试结果

**integration: not_run**，归因 **`test_infra_issue`**（环境阻塞，非代码缺陷）。

manifest `integration_test_requested=true`，T17 是 change-plan revision 3 的强制项、也是 **A9-2 的唯一端到端证据**。本轮无法执行，阻塞点实测如下：

| 检查 | 实测 |
|---|---|
| 对端机 `29.226.50.79` ICMP | **可达**（2/2，rtt 0.23 ms） |
| 对端 sshd `9753` | **CLOSED/REFUSED** |
| 对端 `22` | 端口 OPEN，但本机 ssh 客户端**自身不可用**：`OpenSSL version mismatch. Built against 30000050, you have 30400010` |
| 对端 decode `8089` / `8189` | **CLOSED** |
| 本机 prefill `8090` / `8190` | CLOSED（上轮遗留的 prefill group 已退出） |
| 本机 8 卡显存 | 全部 1 MiB（空闲） |

即：对端机与 rev6 时的阻塞状态相同（sshd 9753 拒连、decode 端口关闭），**且本轮新增一个阻塞面——本机 ssh 客户端 OpenSSL 版本不匹配，连 22 端口也走不通**。

**未做降级替代**，遵守 manifest 与用户红线：3 层裁剪单机模型**不得**冒充 T17 通过。本机 8 卡也不足以同时承载 prefill(tp=4 pp=2 = 8 卡) 与 decode 两个 group，单机路径在物理上也不成立。

**因此 F-2 的集成层证据、A9-2 的端到端证据都仍然缺失**。闭环步骤（需人工）：

1. 修本机 ssh 客户端（OpenSSL 版本不匹配）或换一台跳板机；
2. 恢复对端 `29.226.50.79` 的 sshd(9753)；
3. 跑 skill `pd-pp2-test`，**全量 43 层 V4-Flash，两机 tp=4 pp=2**，方案1 与方案2 各一遍（走不同 transport，不可互相代表），prefill **不得**开 `ENABLE_LAYER_TRACKER`；
4. 同一 prompt 连发两次，第二次必然命中 D 侧 prefix cache — 二值判据：第二次回复连贯 ⇒ 共享前缀块未被覆写；乱码/复读 ⇒ A9-2 的跳过路径有洞；
5. 重点确认 A9-6/A9-7 的 `any_failed` 在**对称切分**下不误触发。

按 skill Phase 4 / F7，integration 未跑**不阻塞** compile+unit 双 pass 的状态推进。

---

## D. 环境信息

- 执行 commit：`5717b7b9`。manifest `produced_by_commit` = `9e120ea5`。
- **版本核对（F5）判定：通过，不按 F5 拒绝执行。** 理由：`git diff --name-only 9e120ea5 HEAD -- . ':(exclude)spec/'` **输出为空** —— 两个 commit 之间的差异**只有本需求目录自己的 spec 文档**（`5717b7b9` 就是 revision 7 的 spec 落盘 commit），`csrc/` / `cmake/` / `docs/` 逐字节相同，验证对象与 manifest 描述完全对应。工作区 `git status` **clean**，与 manifest `working_tree_dirty=false` 一致。
- 分支提交序列：`aea19294`(master 基线) → `cb3a322a`(PP 本体) → `46b56199`(tmp) → `4471d651`(style，纯空白) → `9e120ea5`(A9) → `5717b7b9`(spec 文档)。manifest `working_tree_note` 已声明 `4471d651` 属验证对象，本轮全量重编覆盖了它。
- 编译树：`build/`（`WITH_TESTING=OFF`）；测试 TU 的编译 flag 克隆自 `build_test/compile_commands.json`（`build_test` 仍是 NFS 挂载 + 遗留 `WITH_STANDALONE_TEST=ON` 的 CMakeCache，**不可用于 `make`**，本轮仅读它的 `compile_commands.json` 与 `lib/*.a`）。
- 本轮外部编译新踩两个坑并纠正（补充 memory `ksanallm-unit-test-external-build`）：
  1. `engine_test` 需额外链接 torch：`-L<site-packages>/torch/lib -lc10 -ltorch_cpu -ltorch_python -ltorch`。否则先报 `undefined reference to symbol '_ZN3c104impl23ExcludeDispatchKeyGuardD1Ev'` / `libc10.so: DSO missing from command line`，补 `-lc10 -ltorch_cpu` 后再报 `_Z16THPVariable_WrapRKN2at10TensorBaseE` / `libtorch_python.so: DSO missing`。
  2. `ipc_test` 的 `tests/test.cpp` 在 `compile_commands.json` 里没有同目录条目，需借用 `csrc/ipc/core/` 的 flag。
- `do_not_reattribute` 全部遵守：
  - `engine_test::ModelDriverTest.ConvertMultimodalEmbeddingWithPyObjects` **本轮通过**（OK, 694 ms），归因史保持 `test_infra_issue`，**未消耗 verify_attempts**；
  - state slot 过量准入**未记为回归**（A9-1 撤回后与 master 同等，另开基线 master 的非 PP MR）；
  - **未**声称 SWA/compressor 跨 stage 路径已验证——T17 未跑（§C）。
- `verify_attempts` 保持 **2**（无 `compile_error`、无 `code_bug`）。
