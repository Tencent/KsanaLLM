---
spec_version: "1"
spec_type: verify-report
id: "1070131059137245487"
revision: 8
produced_at: 2026-09-14T17:35:00+08:00
produced_by_env: container
consumes_handoff: 2-handoff-manifest.json
handoff_produced_by_commit: 5717b7b9
verified_at_commit: 5717b7b9+dirty
---

## 0. Summary Card【必读】

- **compile: result=pass** — 权威重编（不采信编码侧自检），**428 次 Building/Linking 实际动作**，exit 0，0 个编译 error，`libtorch_serving.so` 重新链接（mtime **17:07:45**）。满足 manifest `unit_test_pass_criteria.compile_pass_requires_real_work`。
- **unit: pass=579 / fail=0 / result=pass** — `unit_test_targets` **19 条全部从零构建成功、全部通过**。与 manifest 判据预期总数 **579** 逐一吻合。
- **integration: not_run** — 归因 `test_infra_issue`（环境阻塞，非代码缺陷）。对端 `29.226.50.79` sshd(9753) 拒连、decode 8089/8189 closed；本机 ssh 客户端自身 `OpenSSL version mismatch. Built against 30000050, you have 30400010`。**T17 仍无行为证据**，未做降级替代。
- **静态判据 6 条**：T12-1 / T12-3a / T12-3b / T12-2 / A10-3-static **全过**；**T21-static** 字面 grep 有 1 命中，但该命中是 `pd_v2_kv_dispatcher_topology_test.cpp:335` 引述旧写法的**说明注释**，非断言代码 → 实质满足（见 §B.5）。
- **§B-A10 七项逐条证据**：A10-1（T19/T20 两个新例首跑 `[ OK ]`）、A10-4（T22 31/31）、A10-6（T21 4/4 + 静态）有行为/静态证据；A10-5 有**运行日志实证**（`pd_v2_kv_dispatcher.cpp:667 ERR|`）；A10-2 / A10-3 仅编译 + 邻域回归（A10-2 按设计无独立断言面，verify 阶段**未**自行加测试）；A10-7 为文档项，本轮已按新判据执行。
- **归因**：无 `compile_error`、无 `code_bug`、无 `spec_drift`。唯一 `test_infra_issue` 是 integration 的环境阻塞。**verify_attempts 不消耗，保持 2。**
- **发现 1 个文档缺陷（非代码，不计 finding 归因）**：manifest 的 `expected_decomposition` 聚合子项 `+35 / −5` 与其自身 14 行逐 target 明细不自洽；实测正确分解为 **549 + 36 − 6 = 579**，总数不变。见 §B.4。
- **建议下一步**：compile+unit 双 pass → `status: pending_verification → verifying`，跑 `ai-review --mode=verify_informed`，并用 `--reconcile` 收口 SR-1（A10-5 的 ERROR 与 `0-context-snapshot.md §D` 第 11 条 WARNING 措辞的暂态不一致，**本轮按记账不记为 `spec_drift`**）。

---

## A. Compile 结果【必填，前置于 Unit】

- **是否通过：是**

### A.1 执行方式（为什么不是空转增量构建）

rev6 的 compile 证据曾因"增量构建零动作"失效。本轮沿用 rev7 的做法：先把本分支相对 master `aea19294` **或** 相对 HEAD 有差异的 `csrc/` 文件全部 `touch`（83 个，含本轮 4 个未 commit 的脏文件），再跑全量构建，强制这批 TU 及其头文件依赖方真实重编 + 全库重链。

```
$ git diff --name-only aea19294 -- csrc/ > /tmp/v8_touch.txt   # 83 个
$ xargs -a /tmp/v8_touch.txt touch && make -C build -j 2>&1 | tee /tmp/v8_build.log
...
[100%] Linking CXX shared library ../../lib/libtorch_serving.so
[100%] Built target torch_serving
EXIT_CODE=0
```

| 指标 | 值 | 复算命令 |
|------|-----|---------|
| exit code | **0** | `tail -1 /tmp/v8_build.log` |
| `Building` / `Linking` 行数 | **428**（非零动作，真实构建） | `grep -cE '^\[ *[0-9]+%\] (Building\|Linking)' /tmp/v8_build.log` |
| `Built target` 行数 | 257 | `grep -c 'Built target' /tmp/v8_build.log` |
| 真实编译 `error:` 命中 | **0** | 见 A.2 |
| `make ... Error` 命中 | **0** | |
| `libtorch_serving.so` | 重新链接，mtime **2026-09-14 17:07:45**，4 125 926 888 B | `ls -l --time-style=full-iso build/lib/libtorch_serving.so` |
| 全量日志 | `/tmp/v8_build.log`（4645 行） | |

被改的 4 个文件全部在重编范围内：`pd_v2_kv_dispatcher.cpp` 与 `inflight_resource.cpp` 属 `torch_serving` 的 TU（生产库重编 + 重链），两个测试 TU 在 §B 的外部编译里从零重编。

### A.2 日志里的 `error: patch failed` 是第三方 submodule 噪声，非本轮编译错误

日志含 3 条 `error:` 形态的行，全部来自 cmake configure 阶段重复施加**已应用**的第三方补丁：

- `include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp:333`（cutlass c4x 补丁）
- `csrc/params.h:61`、`csrc/sm90/decode/sparse_fp8/splitkv_mla.cuh:87`（FlashMLA 补丁）

判定依据：三条都是 `git apply` 的 "patch failed / already applied" 语义，不带任何 TU 上下文；构建 exit code **0**；`make ... Error` 零命中；`Built target` 257 条全部完成；`torch_serving` 成功链接。**结论：与本轮 4 个改动无关，不构成 `compile_error`。**

### A.3 工具链/环境标识

- 编译树：`build/`（`WITH_TESTING=OFF`），`make -C build -j`，g++ 12.2.0 / CUDA 12.8（SM 90a）走 CMakeCache 既有配置，`nproc=384`。
- 未做非 CUDA 后端编译：manifest `extra_build_requested.non_cuda_backend_compile=false`（A10-1..A10-7 无新的 CUDA 作用域改动），遵从。

---

## B. Unit 测试结果【必填】

- 前置条件：Compile=pass，已满足（skill 的 compile → unit 强制顺序）。
- 构建方式：按 memory `ksanallm-unit-test-external-build` 逐 TU 外部编译 + 链接**本轮刚重链的** `build/lib/libtorch_serving.so`。驱动 `/tmp/vbuild.py`，`/tmp/vt` **本轮先整体清空**，19 个 target 全部从零构建（`/tmp/vt/build_rc.txt`：19 × rc=0）。
- 运行环境：`PYTHONPATH=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages`、`GCOV_PREFIX=/tmp/vt/gcov`。日志 `/tmp/vt/<target>.build.log` / `.run.log`。

### B.1 逐 target 结果（19/19 构建成功，19/19 全绿）

| # | target | 构建 | 结果 | 备注 |
|---|--------|------|------|------|
| 1 | `ipc_test` | OK | **211/211 pass** | 34 suites，含 `pd_v2_compressor_slot_test` |
| 2 | `event_driven_schedule_processor_test` | OK | **82/82 pass** | |
| 3 | `pd_v2_decode_hook_test` | OK | **32/32 pass** | |
| 4 | `inflight_resource_test` ★primary | OK | **31/31 pass** | **A10-4 / T22**：时间门限播种后零回归 |
| 5 | `engine_test` | OK | **28/28 pass** | `ModelDriverTest.ConvertMultimodalEmbeddingWithPyObjects` **OK (687 ms)**；归因史保持 `test_infra_issue`，**不消耗 attempts** |
| 6 | `pd_v2_engine_connector_fake_test` | OK | **23/23 pass** | |
| 7 | `global_cache_query_hook_test` | OK | **22/22 pass** | T12-2 保持闭环，见 §B.5 |
| 8 | `schedule_output_test` | OK | **21/21 pass** | |
| 9 | `pd_v2_wire_test` | OK | **18/18 pass** | |
| 10 | `pd_v2_prefill_completion_test` | OK | **18/18 pass** | |
| 11 | `pd_v2_peer_selector_test` | OK | **17/17 pass** | 含 PP group 4 例 |
| 12 | `pd_v2_kv_dispatcher_routing_test` | OK | **16/16 pass** | dispatcher 邻域回归 |
| 13 | `pd_v2_split_fuse_transfer_fake_test` ★primary | OK | **15/15 pass**（rev7 为 13） | **A10-1 / T19 + T20 两个新例首跑通过**，见 §B.2 |
| 14 | `pd_v2_prefill_endpoint_test` | OK | **11/11 pass** | |
| 15 | `pd_v2_connector_interface_test` | OK | **11/11 pass** | |
| 16 | `pd_v2_kv_barrier_test` | OK | **8/8 pass** | dispatcher 邻域回归 |
| 17 | `pd_v2_kv_dispatcher_epoch_test` | OK | **6/6 pass** | dispatcher 邻域回归 |
| 18 | `pd_v2_decode_topology_sync_test` | OK | **5/5 pass** | |
| 19 | `pd_v2_kv_dispatcher_topology_test` ★primary | OK | **4/4 pass** | **A10-6 / T21** 去耦后仍绿；运行日志实证 A10-5，见 §B.3 |
| | **合计** | **19/19** | **579 pass / 0 fail** | 无 FAILED、无 SKIPPED |

失败详情：**无**。未出现 manifest `known_uncertainties` 第 3 条预告的 `ScopedSwaWindowConfig` 单例还原类偶发失败（该 target 15/15 全绿，默认顺序执行）。

### B.2 A10-1：T19 / T20 两个新例的行为证据

`/tmp/vt/pd_v2_split_fuse_transfer_fake_test.run.log` 实测：

```
[ RUN      ] SplitFuseTransferFakeTest.SwaCachedBlockCountSkipsSharedPrefixHead
[       OK ] SplitFuseTransferFakeTest.SwaCachedBlockCountSkipsSharedPrefixHead (1 ms)
[ RUN      ] SplitFuseTransferFakeTest.SwaWindowTruncationSendsOnlyNewestBlocks
[       OK ] SplitFuseTransferFakeTest.SwaWindowTruncationSendsOnlyNewestBlocks (1 ms)
```

两例覆盖 `d_begin > 0`（`swa_cached_block_count = 1` 跳共享前缀头块）与 `d_want = min(d_writable, W)` 的窗口截断半边，是 A9-2 使 `d_begin`/`d_want` 算术成为活路径后的首个单测覆盖。已按 manifest `local_self_check.why_T19_T20_are_not_tautologies` 核对**非恒真性**：两例都断言 D 块 0 逐字节为 0 **且** D 块 1/2 等于 P 侧独特填充字节（`0xB1`/`0xB2`），既排除"忽略跳头/不截断"（块 0 被写成 `0xB0`），也排除"根本没发 SWA，全零蒙过"（块 1/2 非零断言）。`W` 经文件局部 `ScopedSwaWindowConfig` 显式注入，非依赖默认配置。

> **不构成 T17 证据**：这是单机 fake 行为，不是真机 P/D prefix 命中。

### B.3 A10-5：ERROR 级别提升的运行日志实证

`/tmp/vt/pd_v2_kv_dispatcher_topology_test.run.log` 第 15 行（ANSI 红）：

```
pd_v2_kv_dispatcher.cpp:667    ERR| PdV2KvDispatcher: no decode stage matches this prefill node's
layer range req=8 prefill=[0,8] decode_stages=[0,2][3,5][6,8] — SWA + compressor state dropped,
marking the request failed...
```

级别为 `ERR`（不再是 `WARN`），与另两条同样导致请求 `kFailed` 的 `any_failed` 源一致 → A10-5 生效。

### B.4 T18 对账（manifest 新判据：逐 target 对 master `aea19294` 用例名集合对账）

按 manifest `unit_test_pass_criteria.mode = per_target_test_name_set_reconciliation_against_master_aea19294` 执行：对 19 个 target 的每个测试文件正则抽 `TEST/TEST_F/TEST_P` 的 `Suite.Case` 名集合，与 `git show aea19294:<同路径>` 的集合逐名对账（脚本 `/tmp/v8_reconcile.py`，结果 `/tmp/v8_recon.json`）。

| 项 | 用例数 |
|---|---|
| master `aea19294` 同 19 target 基线 | **549** |
| 本分支净新增（branch-only） | **+36** |
| 本分支替换掉的 master 用例（重命名/语义替换） | **−6** |
| **合计（= 实测运行数 579）** | **579** ✅ |

**逐 target 差异明细（其余 10 个 target 与 master 逐名完全一致，零差异）**：

| target | now / master | branch-only | 替换掉的 master 用例 | 归属 |
|---|---|---|---|---|
| `inflight_resource_test` | 31 / 19 | +13（`AllocWithSlot*` 7 例、`ExhaustPool{ParksOnDegradedSlot,RefusesTryAlloc}`、`FreeDoesNotRecycleDegradedSlot`、`InitReservesDegradedSlot`、`AdoptConflictFallsBackWithoutThrowing`、`ProcessAdoptsChiefAdvertisedSlot`） | −1 `ExhaustPoolTriggersCheck` | rev5 FIX-2/FIX-3 + A9-8；`ExhaustPoolTriggersCheck` → `ExhaustPoolParksOnDegradedSlot` 正是 FIX-3 的语义变更。A10-4 **按设计不新增用例** |
| `pd_v2_decode_topology_sync_test` | 5 / 0 | +5（文件本分支净新增） | — | rev4 F-1/F-2 |
| `pd_v2_kv_dispatcher_topology_test` | 4 / 0 | +4（文件本分支净新增，含 A9-7 两例 T15） | — | A10-6 只改断言实现，不增减用例名 |
| `pd_v2_peer_selector_test` | 17 / 13 | +4（`PpGroup*` / `DistinctPpGroupIds*`） | — | PP group 选路本体 |
| `pd_v2_split_fuse_transfer_fake_test` | 15 / 13 | +3（`SwaPtrMismatchFailsRequestKeepsFaAttempt`、**`SwaCachedBlockCountSkipsSharedPrefixHead`**、**`SwaWindowTruncationSendsOnlyNewestBlocks`**） | −1 `SwaPtrMismatchDropsSwaKeepsFa` | A9-6 + **本轮 A10-1 两例**。增量正好落在 manifest 允许的唯一 target（13 → 15）✅ |
| `pd_v2_prefill_completion_test` | 18 / 15 | +3（`KvDoneTimeoutMeasuredFromComputeFinishNotAdmit` / `OverallBackstopFiresWhenComputeNeverFinishes` / `WorkerKvDoneFailureSendsKFailed`） | — | rev3 P1-4 超时拆分 |
| `pd_v2_wire_test` | 18 / 18 | +3（`RoundTripPrefillRequestMultiStageTopology` / `RoundTripDecodeRankStateTargetSwaC128Fields` / `SchemaEvolutionDecodeRankStateTargetMissingKeys`） | −3（`RoundTripPrefillRequestMultiTarget` / `RoundTripDecodeTargetSwaC128Fields` / `SchemaEvolutionDecodeTargetMissingSwaC128`） | `DecodeTarget[]` → 多 stage topology 线格式改写，1:1 替换 |
| `schedule_output_test` | 21 / 21 | +1 `SerializePdV2DecodeTopologyRoundTrip` | −1 `SerializePdV2DecodeTargetsRoundTrip` | 同上，1:1 替换 |
| `global_cache_query_hook_test` | 22 / 22 | 0 | 0 | A9-1 逐名回到 master |
| `ipc_test` / `event_driven_schedule_processor_test` / `engine_test` / `pd_v2_decode_hook_test` / `pd_v2_engine_connector_fake_test` / `pd_v2_connector_interface_test` / `pd_v2_kv_barrier_test` / `pd_v2_kv_dispatcher_epoch_test` / `pd_v2_kv_dispatcher_routing_test` / `pd_v2_prefill_endpoint_test` | 逐名一致 | 0 | 0 | — |

**判定：T18 通过。** 19 个 target 的用例名差异逐条都能映射到本需求（PP 本体 / rev3~rev5 修复 / A9 / **A10-1**）的已记录改动，**没有一条无主的用例增减**；增量只出现在 manifest 允许的 `pd_v2_split_fuse_transfer_fake_test`。

> **文档缺陷（非代码）**：manifest `expected_decomposition` 的聚合子项写 `branch_only: +35` / `replaced: −5`，实测为 **+36 / −6**。总数 `579` 两者一致（±1 相互抵消），且 manifest 自带的 14 行逐 target 明细本身加总就是 +36/−6 —— 该 ±1 是从 rev7 继承下来的记账笔误（rev7 声明 +33/−5，其自身明细亦为 +34/−6）。**不影响判据结论，也不是 `spec_drift`**（实现与 spec 无偏离，只是 manifest 的派生汇总数字写错）。建议下一轮 `ai-go` 把 manifest 这两个子项改成 36 / 6。

### B.5 静态判据（manifest `static_criteria`，6 条）

| id | 命令 | 期望 | 实测 | 判定 |
|---|---|---|---|---|
| T12-1 | `git diff aea19294 -- 'csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook*'` | 空输出 | **空输出** | ✅ |
| T12-3a | `grep -rn state_slot_usable_capacity csrc/` | 零命中 | **零命中（rc=1）** | ✅ |
| T12-3b | `grep -rn ModelUsesDsv4Attention csrc/` | 只剩 `pd_v2_decode_hook.cpp:247` 的历史说明注释 | **仅 1 命中，正是 `csrc/pd_v2/decode/pd_v2_decode_hook.cpp:247` 的注释行** | ✅ |
| T12-2 | 跑 `global_cache_query_hook_test` | master 时代用例全过 且 `QueryHookSlotClamp*` 不在列表 | **22/22 pass；用例名集合与 master 逐名相同（§B.4）；`QueryHookSlotClamp` 全树/全测试列表零命中** | ✅ |
| A10-3-static | `git diff HEAD -- csrc/utils/string_utils.h` | 空输出（不得改共享 `Vector2Str`） | **空输出**；对 `aea19294` 亦为空 → 共享工具逐字节未动，`VectorHeadTailStr` 确在 `pd_v2_kv_dispatcher.cpp` 匿名 namespace 内 | ✅ |
| T21-static | `grep -n 'target_va < kSwaBaseVa' pd_v2_kv_dispatcher_topology_test.cpp` | 零命中（旧魔数耦合断言已去除） | 字面 **1 命中**，位于 `:335`，是 A10-6 新写注释里引述旧写法的文字（`... rather than "target_va < kSwaBaseVa":`）。**非注释代码中 0 命中**，断言已改为逐 stage 区间重叠判定（`:338-345`） | ✅ 实质满足（字面 vs 实质的差异在此显式记录，非 finding） |

T12-1 用的是 manifest 指定的**窄 glob**；manifest 的告警成立：整目录形式 `-- csrc/batch_scheduler/` 有 4 个 PP 本体文件合法分叉，会给假失败。

### B.6 生产 diff 逐行审阅（只读，未改代码）

对 `git diff HEAD -- csrc/` 的 4 个文件逐行对照 `1-change-plan.md §B-A10`：

| 项 | 落点 | 审阅结论 |
|---|---|---|
| A10-2 | `pd_v2_kv_dispatcher.cpp` `has_state_to_send` 增 `\|\| p.swa_broken` | 与设计一致。未动 A9-6 在 gate 之后的独立检查（`swa_broken && matched_layer_range && peer_expects_swa`），两条覆盖互斥的层区间情形，无重复触发 |
| A10-3 | 新增 `kLogArrayEdgeEntries = 8` + `VectorHeadTailStr<T>`（匿名 namespace），3 处调用点替换；补 `<sstream>` / `<vector>` | 边界正确：size ≤ 16 直接委托 `Vector2Str`；size 17 → 输出 head 0..7 + `...(17 total)` + tail 9..16，索引 8 被省略，**无重叠、无越界**。共享 `Vector2Str` 未动（A10-3-static 证） |
| A10-4 | `inflight_resource.cpp` 无条件打印分支也 `last_log_us.store(now_us)` | 修实现而非改注释，与设计一致；`now_us` 上提到分支外，两分支共用，无重复取时 |
| A10-5 | gate 那条 `KLLM_LOG_WARNING` → `KLLM_LOG_ERROR` | 只改这一条；`:488` / `:534` 两条"降级但不失败"的 WARNING 保留，符合设计 |
| A10-1 / A10-6 | 两个测试 TU | 与 §B-A10 描述一致；`ScopedSwaWindowConfig` 文件局部、RAII 还原 |

**无设计外新增改动，无 `code_bug`。** 本阶段未对 A10-2 补测试（manifest `escalation_rules` 明确：verify 不得自行添加，需回 `ai-design` 补 §B）。

### B.7 §E 测试要点覆盖对照

| 测试点 | 容器侧判定 |
|--------|-----------|
| T19（A10-1 跳共享头块） | ✅ **PASS**（行为证据，§B.2） |
| T20（A10-1 `W` 截断只发最新块） | ✅ **PASS**（行为证据，§B.2） |
| T21（A10-6 T15(a) 去耦后仍绿） | ✅ **PASS**（4/4 + T21-static，§B.5） |
| T22（A10-4 `inflight_resource_test` 31 例不回归） | ✅ **PASS**（31/31） |
| T18（19 target 全量逐名对账，预期 579） | ✅ **PASS**（§B.4） |
| A10-5 | ✅ 有运行日志实证（§B.3） |
| A10-2 / A10-3 | 🟡 **仅编译 + 邻域回归覆盖**（dispatcher 系 4 个 target 共 43 例全绿）。A10-2 按设计无独立断言面；A10-3 为纯日志格式 |
| T17（integration，A9-2 唯一端到端证据） | ❌ **not_run**，环境阻塞，见 §C |

---

## C. Integration 测试结果

**integration: not_run**，归因 **`test_infra_issue`**（环境阻塞，非代码缺陷）。

manifest `integration_test_requested=true`，T17 是 change-plan 的强制项、也是 **A9-2 的唯一端到端证据**。本轮阻塞点实测：

| 检查 | 实测 |
|---|---|
| 对端机 `29.226.50.79` ICMP | **可达**（rtt avg 0.205 ms） |
| 对端 sshd `9753` | **CLOSED / REFUSED** |
| 对端 `22` | 端口 OPEN，但本机 ssh 客户端**自身不可用**：`OpenSSL version mismatch. Built against 30000050, you have 30400010` |
| 对端 decode `8089` / `8189` | **CLOSED / REFUSED** |
| 本机健康端点 `8090` / `8089` / `8189` | curl 全 000（无服务） |
| 本机 8 卡显存 | 全部空闲 |

与 rev7 阻塞状态**完全相同**，两个阻塞面（对端 sshd 9753 拒连 + 本机 ssh 客户端 OpenSSL 版本不匹配）均未修复。

**未做降级替代**，遵守 manifest 红线与用户指示：3 层裁剪单机模型**不得**冒充 T17 通过。本机 8 卡也不足以同时承载 prefill(tp=4 pp=2 = 8 卡) 与 decode 两个 group，单机路径在物理上亦不成立。

**因此：A9-2 的端到端证据、A9-6/A9-7 的集成层证据仍然缺失；本报告不声称 SWA/compressor 跨 stage 路径已验证。** 闭环步骤（需人工）：

1. 修本机 ssh 客户端（OpenSSL 版本不匹配）或换跳板机；
2. 恢复对端 `29.226.50.79` 的 sshd(9753) 与 decode 服务；
3. 跑 skill `pd-pp2-test`：**全量 43 层 V4-Flash，两机 tp=4 pp=2**，方案1 与方案2 各一遍（走不同 transport，不可互相代表），prefill **不得**开 `ENABLE_LAYER_TRACKER`；
4. 同一 prompt 连发两次，第二次必命中 D 侧 prefix cache — 二值判据：第二次回复连贯 ⇒ 共享前缀块未被覆写（A10-1 的单测算术在真机成立）；乱码/复读 ⇒ A9-2 的跳过路径有洞；
5. 重点确认 A9-6/A9-7/A10-2 的 `any_failed` 在**对称切分**下不误触发（A10-2 新增了 `swa_broken` 触发源，真机是它唯一的行为观测面）。

按 skill Phase 4 / F7，integration 未跑**不阻塞** compile+unit 双 pass 的状态推进。

---

## D. 环境信息

- **版本核对（F5）判定：通过，不按 F5 拒绝执行。**
  - `git rev-parse HEAD` = `5717b7b933862ba825283d6b0a7ad24acf3ef843`（短 `5717b7b9`）= manifest `produced_by_commit` ✅
  - manifest `working_tree_dirty = true`；`git status --porcelain` 与 `dirty_files` **12 条逐条相符**（4 个 csrc + 5 个 spec 已跟踪 + 3 个 spec 未跟踪）✅
  - 同一工作区（`/data1/shawnding/KsanaLLM_pd2`，host `TENCENT64.site`），命中 manifest `working_tree_note` 的情形 (a) → F5 语义为"`HEAD` 相符 **且** `dirty_files` 逐条相符"，两条均满足。若为独立 checkout 则应按情形 (b) 拒绝（`5717b7b9` 不含本轮 4 个 csrc 改动）。
  - `meta.yaml.handoff.pending = true` ✅（有待消费交接包）
  - 因此 `verified_at_commit` 记为 `5717b7b9+dirty`：**验证对象含未提交的工作区改动**。这批改动提交后若 hash 变化，本报告的 compile/unit 结论仍对同一份内容成立，但下游引用需知情。
- 分支提交序列：`aea19294`(master 基线) → `cb3a322a`(PP 本体) → `46b56199`(tmp) → `4471d651`(style，纯空白) → `9e120ea5`(A9) → `5717b7b9`(rev7 spec 文档) → **工作区 4 个 csrc 改动（A10，未 commit，`+279/−17`）**。
- 编译树：`build/`（`WITH_TESTING=OFF`）；测试 TU 的编译 flag 克隆自 `build_test/compile_commands.json`（`build_test` 为 NFS 挂载 + 遗留 `WITH_STANDALONE_TEST=ON` 的 CMakeCache，**不可用于 `make <test-target>`**，本轮仅读其 `compile_commands.json` 与 `lib/*.a`）。
- 主机：`TENCENT64.site`，GCC 12.2.0 / CUDA 12.8（SM 90a），`nproc=384`。
- `do_not_reattribute` 全部遵守：
  - `engine_test::ModelDriverTest.ConvertMultimodalEmbeddingWithPyObjects` **本轮通过**（OK, 687 ms），归因史保持 `test_infra_issue`，**未消耗 verify_attempts**；
  - state slot 过量准入**未记为回归**（A9-1 撤回后与 master 同等，用户已定另开基线 master 的非 PP MR）；
  - A10-5 的 ERROR 与 `0-context-snapshot.md §D` 第 11 条 WARNING 的口径差 **未记为 `spec_drift`**（SR-1 已分流 `ai-review --reconcile`）；
  - **未**声称 SWA/compressor 跨 stage 路径已验证 —— T17 未跑（§C）。
- `verify_attempts` 保持 **2**（无 `compile_error`、无 `code_bug`、无新增 `test_infra_issue`）。
- 旧 revision 7 报告归档于 `revisions/3-verify-report.r7.md`。
