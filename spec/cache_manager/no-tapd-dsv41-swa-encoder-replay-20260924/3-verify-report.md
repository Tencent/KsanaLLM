## 0. Summary Card【必读】
- compile: result=**pass**（`models` / `cache_manager` / `configure` / `runtime` / `engine` / `layers` / `torch_serving` 全部构建成功，0 个 `error:`；9 个单测目标全部产出可执行文件）
- unit: pass=**132** / fail=**0** / result=**pass**（评审修复后于 rebase 到最新 master 的 head 重跑：8 目标全绿）（9/9 目标：8 个 CPU 目标 75 用例 + GPU `module_compressor_v41_test` 3 用例）；**attempt 3 追加 11 个用例后仍全绿**（含 GPU 真实 kernel 的不覆写验证，见 §B.2）
- integration: **fail（已真机跑；归因 `test_infra_issue`，非本单代码）** —— 4×H20 上服务可启动、本功能代码路径被执行并符合设计几何，但端到端生成被**既有** DeepGEMM/indexer 版本不匹配阻断（`off` 档对照实验同样崩）
- 归因（若 fail）：unit 侧无失败；integration 侧 `test_infra_issue`（本地 build 的 DeepGEMM `sm90_fp8_paged_mqa_logits` 要求 `BLOCK_KV == 64`，而 V4.1 ratio-2 indexer 页为 128；`off` 档同样崩溃，证明与本单无关）
- 建议下一步：`/ai-review --mode=verify_informed`（消费本报告）；集成测试由人工触发

## A. Compile 结果【必填，前置于 Unit】
- 是否通过：**是**。`cmake` configure 成功；`make -j` 构建 `models`、`cache_manager`、`configure`、`runtime`、`engine`、`layers`、`torch_serving` 等 100%；本轮编译的 9 个单测目标全部链接成功，`error:` 计数 0。
- 工具链/编译环境标识：`/usr/bin/c++`（gcc 12）、CUDA 12.8、`SM_LIST=90a`、构建目录 `/data1/zakwang/git/llm/dpv3_mn_test`（`WITH_TESTING=ON`，`-fprofile-arcs -ftest-coverage`）；GPU：4× NVIDIA H20。
- 构建日志：`/tmp/verify_build1.log`、`/tmp/verify_build2.log`（`MAKE_EXIT=0`）、`/tmp/verify_build3.log`（`MAKE_EXIT=0`，含 GPU 目标）、`/tmp/verify_build4.log`（`MAKE_EXIT=0`，rev2 测试夹具）。
- **环境偏差（必须随结论传播）**：本机 `dpv3_mn_test` 以原配置无法 configure —— vendored Mooncake 子构建失败（`third_party/build/mooncake_store/CMakeCache.txt` 由 `dpv3_mn_build` 复制而来导致源目录不匹配；重建时 `mooncake-store` 编译失败），与本次改动无关。本轮验证做了两处可逆操作以取得权威编译/单测结果：
  1. `mv dpv3_mn_test/third_party/build/mooncake_store/{CMakeCache.txt,CMakeFiles}{,.from_mn_build.bak}`；
  2. 以 `-DENABLE_PD_V2_MOONCAKE=OFF -DUSE_MOONCAKE_REAL_STORE=OFF` 重新 configure（原 `CMakeCache.txt` 备份于 `/tmp/mn_test_CMakeCache.orig.txt`）。
  - 影响：**Mooncake 真实后端相关目标未编译/未覆盖**（`global_cache_connector` real-store 后端、pd_v2 mooncake connector）；其余代码路径的编译与单测结论有效。
  - 验证结束后已把 `CMakeCache.txt` 还原为原始文件（见 §D），构建目录恢复为验证前状态（产物与二进制保留）。

## B. Unit 测试结果【必填；若 A 失败则本节仅写 skipped 状态】
- 前置条件：Compile=pass → 执行。命令：`./bin/<target> --gtest_filter=<filter>`，`LD_LIBRARY_PATH=/data1/zakwang/git/llm/dpv3_mn_test/lib`；汇总脚本 `/tmp/verify_final.sh`。

| # | 目标（rev2 修正后） | filter | 结果 | 与本单改动的关系 |
|---|---|---|---|---|
| 1 | `deepseek_v41_compressor_builder_test` | `*` | **3 pass / 0 fail** | T04/T09：`ResolveV41StoreLoc` 过滤 `<fa_cached` 槽位、`fa_cached=0` 回归、奇偶边界 |
| 2 | `deepseek_v41_mqa_builder_test` | `*` | **3 pass / 0 fail** | T05：`V41SwaPoolTokenPos` floor = 首个绑定块 |
| 3 | `cache_manager_test` | `*EncoderReplay*:*Swa*` | **34 pass / 0 fail** | T02/T03/T11/T11b：`PrefixCacheManagerEncoderReplayTest` 5 个（含新增 `ReplayWindowBindsSharedTailBlock`、`DropUnbackedSwaBlocksKeepsReplayWindow`）+ `PrefixCacheManagerSWATest` 6 个 → **Phase 2b 绑定/共享获取/幂等/drop 保护全部通过** |
| 4 | `schedule_config_parser_test` | `*SwaEncoderReplay*` | **5 pass / 0 fail** | T07/T07b：V4.1 非连续 SWA → 强制关；V4 对照 → 保持开；既有两近似互斥与缺 prefix 用例（签名已同步） |
| 5 | `infer_request_test` | `*SwaEncoderReplay*:*FaCached*` | **4 pass / 0 fail** | `fa_cached` 生命周期 |
| 6 | `executor_infer_request_test` | `*ForwardDynamic*` | **1 pass / 0 fail** | T06：`kDecode → fa_cached_token_num == 0`（DSpark draft 契约） |
| 7 | `global_cache_fetcher_test` | `*Swa*:*Encoder*` | **18 pass / 0 fail** | T08：全局只 FA（含 `EncoderReplayFetcherTest`） |
| 8 | `global_cache_put_worker_test` | `*Swa*:*Encoder*` | **7 pass / 0 fail** | T08：开关开时不 Put SWA |
| 9 | `module_compressor_v41_test`（GPU，H20） | `*` | **3 pass / 0 fail**（16.2 s） | 真实 C1/C2 kernel 走新的槽位解析路径（`fa_cached=0`）无回归 |
| — | **合计** | — | **78 pass / 0 fail** | — |

- 失败详情：无。
- 未覆盖（仍存缺口，供 `ai-review` 记录）：`T11b①` 绑定资源不足 → OOM（需构造「尾块绑定已被淘汰 + 池被活跃请求占满」的专用夹具）、`T11b②` merge 路径 `AcquireSWABlock` 分支（需构造 merge 场景）、`T01` 的 V4.1 参数化（沿用既有 `PrefixCacheManagerSWATest` 用例，未单独新增）。

### B.2 追加覆盖（attempt 3：在 attempt 2 通过后补测，**未改产品代码**）

| 目标 | 结果 | 新增用例（本单扩测） |
|---|---|---|
| `deepseek_v41_compressor_builder_test` | **5/5** | `StoreLocFiltersWholeExtend`（fa_cached 覆盖整个 extend → 全 -1）、`StoreLocBlockBoundariesAndInvalidPos`（块边界 255/256/512、负位置） |
| `deepseek_v41_mqa_builder_test` | **5/5** | `MultiBlockWindowMapsEachBlock`（窗口跨 3 个块，逐块映射 + floor + 越界 -1）、`SmallerBlockTokenNum`（block=16，验证映射随 block 大小而非硬编码 256） |
| `schedule_config_parser_test`（filter `*SwaEncoderReplay*`） | **7/7** | `SwaEncoderReplayKeptForV41WithEvenBlock`（V4.1 偶数块 + 连续 SWA → 保持开启，防「V4.1 一律关」）、`SwaEncoderReplayForcedOffForV41WithOddBlockTokenNum`（注入奇数 `block_token_num` 直调 Finalize → 强制关） |
| `cache_manager_test` | **`PrefixCacheManagerEncoderReplayTest` 6/6**、**`PrefixCacheManagerEncoderReplaySmallBlockTest` 1/1（新夹具）**、**`PrefixCacheManagerSWATest` 19/19** | `FreshRequestBindsNoReplayWindow`（无命中请求不触发绑定，`replay_tail_swa_bound=false` 且正常从块 0 起绑）、`ReplayWindowSpansMultipleBlocks`（**block=16 / window=128 → 绑定 `[skip_block, skip_block+8)` 共 8 个块且严格升序**，覆盖多块窗口路径）、`SwitchOffSkipsReplayWindowBinding`（开关关 → 绑定步骤完全不执行）、`SwitchOffDropUnbackedStillTrimsWindow`（开关关时 `DropUnbackedSwaBlocks` 仍按原语义裁剪，验证 early-return 被开关正确门控） |
| `module_compressor_v41_test`（**GPU / 真实 C1 kernel**） | **4/4** | `EncoderReplaySkipsCachedStoreRows` — 哨兵字节铺满 KV cache 行，`fa_cached=16` 跑真实 compressor：`[0,16)` 行**逐字节保持哨兵**（未被覆写）、`[16,32)` 行被写入；再用 `fa_cached=0` 对照跑证明同一区域确实会被写（排除「没写」造成的假通过） |

- 追加覆盖合计 **11 个新用例**，全部通过；`attempt 2` 的 78 pass / 0 fail 结论不变（本阶段未改产品代码，仅新增测试）。

### B.3 评审修复后的复验（attempt 4，验证对象 = manifest.verified_commit）

| 目标 | 结果 |
|---|---|
| `cache_manager_test`（`PrefixCacheManagerEncoderReplayTest` 8、`...SmallBlockTest` 2、`...SWATest` 19） | **29/29** |
| `deepseek_v41_compressor_builder_test` | **6/6** |
| `deepseek_v41_mqa_builder_test` | **6/6** |
| `schedule_config_parser_test`（`*SwaEncoderReplay*`） | **8/8** |
| `infer_request_test` | **27/27** |
| `global_cache_query_hook_test` | **23/23** |
| `executor_infer_request_test` | **29/29** |
| `module_compressor_v41_test`（GPU） | **4/4** |

- 新增/改名用例见 `2-coding-snapshot.md` revision 4；其中 `SwaEncoderReplayForcedOffForV41WhenNonContiguousForcedByEnv`
  与 `ReplayWindowMergeKeepsAscendingOffsets` 在修复前会失败（分别对应"校验读 yaml"与"前插产生 `(3,3,4)`"）。
- 仍未覆盖：`T11b②`（merge 路径 dst 判据，缺构型）、绑定**中途**失败的 rollback 分支（单线程夹具下
  `GetAvailableBlockCount` 预检查必然先拦下，只能测到"失败即关闭"的预检查路径；回滚循环与已覆盖路径共用同一套
  `SetReclaimable`/`FreeSWABlock` 顺序）。
- e2e 脚本已按评审修复（显式 export / 计数与失败退出 / pkill 范围），真机结论见 §C。

## C. Integration 测试结果【视方案而定，未启用则整节写"本次未触发"】
**本次已触发（真机 4×H20），结果 = fail，归因 `test_infra_issue`（与本单代码无关）。**

### C.1 执行内容
- 用**含本单改动**的 serving 重建：`build_dpv3.sh --rebuild` → `libtorch_serving.so`（09-29 09:34，464s，`MAKE_EXIT=0`）
- 新 e2e 项目 `scripts/e2e/dsv41_encoder_replay/`：`start.sh <off|on|dspark>`（派生 V4.1 yaml：TP=4/EP=4、`enable_auto_prefix_cache: true`、按档位写 `enable_swa_encoder_replay`、parser 用 `deepseek_v41`）→ `run_hit_probe.sh`（3 条同前缀非流式请求 + 日志断言 + `hit_report.md`）
- 档位：`on`（开关开，MTP=0）与 `off`（开关关基线）各跑一轮

### C.2 观测结果

| 断言 | `on` | `off` | 说明 |
|---|---|---|---|
| 服务就绪（4 executor + `/health` 200） | ✅ | ✅ | 4×H20，模型 `/data1/models/DeepSeek-V4.1-Flash` |
| `disable swa encoder replay` | **0** | 0 | 本单 V4.1 启动校验通过，开关被接受 |
| `encoder replay prefix query ... encoder_replay=1` | **3** | 0 | 本功能确实被触发（`off` 档为 0 ✓ 符合预期） |
| **`encoder replay swa window bound`（本单核心）** | **1** | 0 | `req=182829568 fa_tokens=1024 skip=768 skip_block=3 bound_blocks=1 window_size=3` ⇒ 与设计完全一致（block=256、window=128、FA 命中 4 块 → skip=768、尾块下标 3） |
| `set SWA content-fixed` | **0** | 0 | 近似 SWA 未进共享池（I2/I8） |
| 端到端生成 + 输出可读 | ❌ 崩 | ❌ 崩 | 见 C.3 |

### C.3 阻断项（既有环境缺陷，已用对照实验归因）
- 现象：首个长 prompt 请求触发 `deep_gemm::DGException` @ `…/DeepGEMM/csrc/jit/compiler.hpp:228`；打开 `DG_JIT_DEBUG=1` + 非缓冲 stdout 后拿到 nvcc 明细：`sm90_fp8_paged_mqa_logits.cuh: static assertion failed "Invalid \`SPLIT_KV\`"` / `"Invalid block size"`。
- 失败实例化（tmp 目录 `~/.deep_gemm/tmp/<pid>-*/kernel.cu`）：
  `sm90_fp8_paged_mqa_logits<1, 32, 128, 128(BLOCK_KV), true, false, 3, 3, 256(SPLIT_KV), 128, 512, float>`
  → 该 kernel 要求 `BLOCK_KV == 64`；调用方 `csrc/layers/nvidia/paged_sparse_mla_indexer_layer.cpp` 传入的 `block_size` 在 V4.1 ratio-2 下是 **128**（`block_token_num(256)/2`），而 wrapper `csrc/kernels/nvidia/deepseek_deepgemm_wrapper.cpp` 的 `split_kv` 固定 256。
- **对照实验（关键）**：`off` 档（`enable_swa_encoder_replay: false`，本单代码完全不生效）**在同一个 kernel、同一组模板参数上崩溃**（`jit_fail=4`）⇒ 属本地 build 的既有不匹配（DeepGEMM 版本 vs V4.1 indexer 页大小），**不是本单引入**。
- 影响：本机无法完成"输出可读性"验收；需在匹配的 V4.1 参考环境补跑，或先修该 kernel（`BLOCK_KV=64` 支持 / indexer 页配置）。
- 附带发现并已在 e2e 脚本内修掉的启动环境项：`KSANA_TRITON_KERNEL_PATH`（V4.1 专用 triton kernel 树）、`DEEPGEMM_INCLUDE_DIR` + `DG_JIT_NVCC_COMPILER`（flock 串行化并发 JIT，附 `warm_deepgemm_cache.sh`）、`/health` 存活复检、服务模型名自动发现（`/models`）、TP=4 时 `expert_para_size` 同步、四卡显存（`reserved_device_memory_ratio` / `max_step_tokens`）。详见 `scripts/e2e/dsv41_encoder_replay/NOTES.md`「实机运行记录」。

## D. 环境信息【必填，供失败归因参考】
- 容器/环境标识：本机验证环境（`/data1/zakwang/git/llm/dpv3_mn_test`，gcc 12 + CUDA 12.8 + SM=90a + 4×H20）
- 执行的 commit：`5056b13e1edca2840e369ca8e5a2cea15f99b9ad`（与 `2-handoff-manifest.json.produced_by_commit` 一致 ✓；工作区含本单未提交改动）
- 环境改动清单（已还原/可逆）：
  - `dpv3_mn_test/CMakeCache.txt`：验证期间为 `ENABLE_PD_V2_MOONCAKE=OFF` / `USE_MOONCAKE_REAL_STORE=OFF`，**验证结束后已从 `/tmp/mn_test_CMakeCache.orig.txt` 还原**
  - `dpv3_mn_test/third_party/build/mooncake_store/{CMakeCache.txt,CMakeFiles}` → `*.from_mn_build.bak`（保留旁路文件，未删除）
- 待人工确认（F11 相邻）：该构建目录以原配置无法 configure（vendored Mooncake 子构建）；如需把 Mooncake 相关目标纳入本机增量验证，需先修该环境。

## E. 前次验证（attempt 1）与修复闭环
- attempt 1（`verify_attempts=1`）：compile **pass**；unit **72 pass / 3 fail** → 归因 `code_bug`（新增测试夹具 `kBlockIds` 按「请求内块偏移」而非**全局 FA 块下标**索引，`pos=768..1281` 越界读到垃圾），并发现 2 个 handoff 目标名缺陷（`prefix_cache_manager_test` → 实为 `cache_manager_test`；`compressor_v41_test` → 实为 `module_compressor_v41_test`）→ status 回 `developing`。
- 重入修复（`ai-go --redo`，`2-coding-snapshot.md` revision 2，旧版归档 `revisions/2-coding-snapshot-r1-20260928T1310.md`）：修夹具（identity 向量 + 修正 `pos == fa_cached` 的边界期望，**未改被测实现**）+ 修 manifest 目标名 → 重新交接（`prior_failure_summary` 已写入 manifest）。
- attempt 2（本轮）：compile **pass**、unit **78 pass / 0 fail** → 本报告即 attempt 2 结论。
