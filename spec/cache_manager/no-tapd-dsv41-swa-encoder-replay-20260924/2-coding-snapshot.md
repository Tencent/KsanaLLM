## Summary Card【必读】

- 改动范围（implementation_scope）：`1-change-plan.md §B` 的 Phase 1 / 2 / 2b / 3 / 4 全部落地，Phase 5 复用确认（未改代码），Phase 6 e2e 脚本新建。共 **11 个文件修改（+327 −23）+ 2 个新测试文件 + 1 个新 e2e 项目目录**：
  - Phase 1 配置：`csrc/configure/schedule_config_parser.{h,cpp}`（签名带 `model_config` + V4.1 两条校验）、`schedule_config_parser_test.cpp`（调用点同步 + 2 个新用例）
  - Phase 2 槽位过滤：`csrc/models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.{h,cpp}`（`ResolveV41StoreLoc`）、新增 `deepseek_v41_compressor_builder_test.cpp`
  - Phase 2b 窗口绑定：`csrc/cache_manager/prefix_cache_manager.{h,cpp}`（`replay_tail_swa_bound` + allocate-or-acquire 绑定 + merge `AcquireSWABlock` + `DropUnbackedSwaBlocks` early-return）、`prefix_cache_manager_test.cpp`（T11/T11b）
  - Phase 3 契约固化：`csrc/models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.{h,cpp}`（`V41SwaPoolTokenPos` 提升为头文件内联）、新增 `deepseek_v41_mqa_builder_test.cpp`
  - Phase 4：**无代码改动**（查实既有机制已覆盖，见下）
  - 构建/脚本：`csrc/models/CMakeLists.txt`（注册 2 个新测试）、`scripts/e2e/dsv41_encoder_replay/`（`config.env`/`start.sh`/`stop.sh`/`run_hit_probe.sh`/`run_all_profiles.sh`/`NOTES.md`）
- 调用链摘要（call_chain_summary）：
  1. 槽位过滤：`ForwardRequest::fa_cached_token_num` → `PrepareV41Tokens` → `ResolveV41StoreLoc` → `c1_out_loc_tensor` / `c2_out_loc_tensor` →（同一组张量同时供 `sparse_mla_indexer.cpp::ForwardIndexerStore`）→ C1/C2 kernel：`out_loc<0` 只跳 store，latent 发布与 ring parking 不变。
  2. 窗口绑定：`AllocateRequestBlocksInternal`（`[skip_block, shared_block_num)` 逐块 `GetSWAMemoryBlockId>=0 ? Acquire : Allocate`）→ 前插 `swa_window_fa_block_ids/_block_idxs` → `AllocateRequestBlocks` 出参 → `req->swa_kv_cache_blocks` → `ForwardRequest` → `V41SwaPoolTokenPos`（floor = replay 起点）→ MQA kernel 读/写窗口。
  3. 校验：`ScheduleConfigParser::UpdateModelConfig` → `FinalizeSwaEncoderReplayConfig(model_config)` → V4.1（`dsv41_attn != nullptr`）时校验 `block_token_num` 偶数、非连续 SWA 关闭，失败 WARNING + 关功能（不 abort）。
- 兼容风险（compat_risks）：开关默认 `false`（不改 yaml 行为不变）；新增校验分支只在 `dsv41_attn != nullptr` 生效，V4 路径不受影响；窗口绑定永不 `content-fixed`（跨请求仍不构成 SWA 命中）；已接受偏差 **I15**（同一尾块被「创建者 floor」与「replay floor」先后写入，merge 采纳最后写入者）；`DropUnbackedSwaBlocks` 在开关开时改为 no-op。
- 测试前置（test_prep）：容器侧先重配置再编译（本机 `dpv3_mn_test` 无法重配置，见 Verification Handoff）；跑单测前无需 GPU 的目标优先（`deepseek_v41_compressor_builder_test`、`deepseek_v41_mqa_builder_test`、`schedule_config_parser_test`、`infer_request_test`、`executor_infer_request_test`）；`compressor_v41_test` 与 e2e 需要 GPU/真机。
- 需回源（needs_reread）：`0-clarification.md §E I13/I14/I15`（窗口绑定与纪律）、`1-change-plan.md §B Phase 2b`（绑定步骤与两处守卫）、`§G`（共享绑定纪律与已接受偏差）。

## Verification Handoff【必填，本项目新增】

- **本地自检能力：部分自检（未编译、未链接、未运行单测）。**（rev2 补充：本轮修复已由**容器侧** attempt 2 完整编译并跑通 —— compile pass、unit 78 pass / 0 fail，见 `3-verify-report.md`；下述"本地"指编码环境。）
  - 原因：`/data1/zakwang/git/llm/dpv3_mn_test` 无法重配置 —— `cmake .` 在 vendor 阶段失败：
    - `CMake Error: The source "/data1/zakwang/git/llm/dpv3_mn_test/third_party/install/mooncake_pd_v2/CMakeLists.txt" does not match the source "/data1/zakwang/git/llm/dpv3_mn_build/third_party/install/mooncake_pd_v2/CMakeLists.txt" used to generate cache`（子构建 cache 路径不匹配）
    - `patch does not apply`（`cutlass/.../sm90_tile_scheduler_stream_k.hpp`、`csrc/params.h`）
    - 结果：`make` 的 `cmake_check_build_system` 直接失败（`Makefile:7018`），且该目录的 Makefile 里**没有** `prefix_cache_manager_test` / `deepseek_v41_*_test` 目标（配置早于这些测试注册），新增目标必须重配置后才能构建。
  - 已做的替代自检：用仓库已记录的 compile_commands（`dpv3_mn_build/compile_commands.json`、`dpv3_mn_test/compile_commands.json`）原样命令改 `-fsyntax-only`，对 8 个文件做语法/类型级检查，**全部 exit=0、`error:` 计数 0**：
    `prefix_cache_manager.cpp`、`schedule_config_parser.cpp`、`deepseek_v41_compressor_builder.cpp`、`deepseek_v41_mqa_builder.cpp`、`prefix_cache_manager_test.cpp`、`schedule_config_parser_test.cpp`、`deepseek_v41_compressor_builder_test.cpp`、`deepseek_v41_mqa_builder_test.cpp`
    （日志：`/tmp/aigo_syntax_logs/{0..4,t0,new0,new1}.log`；未产出任何构建产物）
  - **未做**：链接、CMake 目标构建、任何单测运行。**不得**据此认为"已编译通过/已验证通过"；容器侧必须自己重配置 + 编译。
  - 环境副作用说明：仅 `touch /data1/zakwang/git/llm/dpv3_mn_test/CMakeFiles/Makefile.cmake`（尝试跳过重配置），未删除/移动任何构建产物。
- 增量单测范围（unit_test_targets）：`deepseek_v41_compressor_builder_test`、`deepseek_v41_mqa_builder_test`、`cache_manager_test`（**rev2 修正**：cache_manager 的测试按 GLOB `csrc/cache_manager/*test.cpp` 聚合在此目标下，不存在 `prefix_cache_manager_test`）、`schedule_config_parser_test`、`infer_request_test`、`executor_infer_request_test`、`global_cache_fetcher_test`、`global_cache_put_worker_test`（GPU：`module_compressor_v41_test`，**rev2 修正**：原名 `compressor_v41_test` 不存在）
- 覆盖缺口对照（change-plan §E 逐条）：
  | 测试点 | 状态 | 说明 |
  |---|---|---|
  | T01 关开关现网截断 | ✅ 既有 | `PrefixCacheManagerSWATest.EncoderReplayOffKeepsSwaAlignedSkip` / `...InvalidSwaEndpointDropsSkipToZero` |
  | T02 开开关命中长度 | ✅ 既有 | `PrefixCacheManagerEncoderReplayTest.SkipIsOneBlockLessThanFaHit` |
  | T03 A→B FA 命中、SWA 不命中 | ✅ 既有 | `...SuccessorHitsFaWithoutPersistedSwa` / `...EmptyPersistMaskDoesNotFixSwa` |
  | T04 compressor 槽位过滤 | ✅ 新增 | `deepseek_v41_compressor_builder_test`（`StoreLocSkipsFaCachedRows` / `...WithoutFaCachedMatchesPlainMapping`） |
  | T05 MQA floor | ✅ 新增 | `deepseek_v41_mqa_builder_test`（`ReplayWindowFloorFollowsFirstBoundBlock` 等 3 个） |
  | T06 DSpark `fa_cached==0` | ✅ 既有（无需新代码） | `ExecutorInferRequestTest.ForwardDynamicFieldsRefreshEveryCall` 已断言 `kDecode` → `fa_cached==0`；draft 走 decode 快照的链路由 `schedule_output.h:108`（`is_decode ? kDecode : ...`）+ `dspark_decoder.cpp` 复用同一步 `schedule_output` 查实 |
  | T07 parser 既有校验 | ✅ 既有 + 同步签名 | `SwaEncoderReplayAndApproxAltBothForcedOff` 等已改为传 `*model_config` |
  | T07b V4.1 校验 | ✅ 新增 | `SwaEncoderReplayForcedOffForV41WithNonContiguousSwa` + 对照组 `SwaEncoderReplayKeptForV4WithNonContiguousSwa` |
  | T08 全局只 FA | ✅ 既有 | `global_cache_fetcher_test` / `global_cache_put_worker_test`（未改动） |
  | T09 奇偶边界 | ✅ 新增 | `deepseek_v41_compressor_builder_test.StoreLocOddFaCachedBoundary` |
  | T10 真机三档 | ⏳ 脚本已建，**未运行** | `scripts/e2e/dsv41_encoder_replay/`（需真机四卡；人工判定输出） |
  | T11 尾块绑定 | ✅ 新增 | `PrefixCacheManagerEncoderReplayTest.ReplayWindowBindsSharedTailBlock` |
  | T11b drop 保护 | ✅ 新增 | `...DropUnbackedSwaBlocksKeepsReplayWindow` |
  | T11b① 绑定资源不足→OOM | ❌ **缺口** | 需一个 SWA 池极小/耗尽的专用夹具（现有 fixture 池 50 块，构造 OOM 需新夹具或大量占位请求），本轮未实现；代码路径为显式 `RET_OUT_OF_DEVICE_MEMORY` 返回 |
  | T11b② merge 走 `AcquireSWABlock` | ❌ **缺口** | 需构造「新块 merge 进已有 SWA 绑定的 dst」场景；实现已加开关内分支，但缺用例 |
- 是否需要集成测试：**是**；`pending_integration_decision`（脚本可自动跑完三档并断言日志，结论需人工判定）
- 已知不确定项（供容器侧失败归因参考）：
  - 可能**编译失败**：无已知项（8 文件 `-fsyntax-only` 通过）；但**链接期**未验证，若出现重复定义/缺失定义，优先怀疑 `ResolveV41StoreLoc`（匿名命名空间外定义 + 头文件声明）与 `V41SwaPoolTokenPos`（头文件内联、多 TU 使用）。
  - 可能**测试失败**：
    - `ReplayWindowBindsSharedTailBlock` 依赖 faked token generator 在 600 token 下产生 ≥1 个可共享 FA 块（既有用例同样依赖）；`expected_skip_block` 与实现用同一公式（`fa<=window ? 0 : sb-1`）推导。
    - `SwaEncoderReplayForcedOffForV41WithNonContiguousSwa` 依赖 `CreateTempYamlConfig` 新增参数写出的 `setting.cache_manager.enable_non_contiguous_swa_mode` 能被 `ParseScheduleConfig` 读出（同 key 在既有 `CreateTempYamlConfigWithSwa` 中已在用）。
    - `compressor_v41_test` 未做任何改动，但它会执行新的 `ResolveV41StoreLoc` 路径（`fa_cached=0` → 与改动前逐元素一致），若失败优先核对 `fa_cached` 默认值。
    - `prefix_cache_manager_test` 的 T11 对 `swa_off` 升序有断言：若既有 `new_swa_fa_offsets` 顺序与预期不同（历史行为），可能失败——但这正是需要确认的契约。

## 修复历史

- **revision 2**：针对 `3-verify-report.md`（revision 1，attempt 1）的 **unit 侧 `code_bug`** 归因，做两处修复：
  1. `csrc/models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder_test.cpp` — 夹具 `kBlockIds` 之前按「请求内块偏移」理解，实际 `atb_kv_cache_base_blk_ids` 按**全局 FA 块下标**索引（`pos / block_token_num`），导致 pos=768..1281 越界读到垃圾（实测 8796 等）。改为覆盖全部触及下标的 identity 向量 `{0,1,2,3,4,5}` 并同步期望值；同时修正 `StoreLocOddFaCachedBoundary` 的边界期望（`pos == fa_cached` 是**新 token**，不应被过滤 → 期望 `1023` 而非 `-1`，与被测实现的 `pos < fa_cached` 语义一致）。被测实现未改动。
  2. `2-handoff-manifest.json` — 修正两个不存在的目标名：`prefix_cache_manager_test` → `cache_manager_test`；`compressor_v41_test` → `module_compressor_v41_test`。
  - 复验结果（attempt 2）：compile pass；unit **78 pass / 0 fail**（9 个目标，含 GPU `module_compressor_v41_test` 3/3）；`integration: not_run`。

- **revision 1**：首次交接（无 `--redo` 重入）。本地仅 `-fsyntax-only` 自检（构建目录无法重配置）。

- **revision 3**（尝试 3，追加覆盖，**未改产品代码**）：在 attempt 2 全绿后补 11 个用例以覆盖边界与失败路径 ——
  `deepseek_v41_compressor_builder_test` +2（fa_cached 覆盖整个 extend；块边界/负位置）、
  `deepseek_v41_mqa_builder_test` +2（多块窗口；block_token_num=16）、
  `schedule_config_parser_test` +2（V4.1 偶数块保持开启；注入奇数块强制关）、
  `prefix_cache_manager_test` +4（无命中不绑定；block=16/window=128 多块绑定新夹具；开关关不绑定；开关关 drop 仍裁剪）、
  `module_compressor_v41_test`(GPU) +1（哨兵字节 + 对照跑，验证 `fa_cached` 以下 KV 行在真实 C1 kernel 上不被覆写）。
  复验：上述目标全部通过（5/5、5/5、7/7、6+19+1、4/4）；产品代码零改动，attempt 2 的 compile/unit 结论不变。

- **revision 4**（尝试 4，评审修复，**改了产品代码**）：按 MR !2103 评审意见修复 11 处，验证对象 commit 见 manifest
  `verified_commit`：
  ① 绑定幂等改为按窗口内容判定 + 按下标归并插入 + 插入后 `KLLM_CHECK` 严格升序连续（实机日志 `(3,3,4)` 已证实
  旧前插会重复）；② `replay_tail_swa_bound` 在 4 处窗口清空点同步复位，并在头文件写明置位/复位/不变量；
  ③ 回滚路径 `allocated_ids` 先 `SetReclaimable` 再 `FreeSWABlock`；④ `DropUnbackedSwaBlocks` 只保护 replay
  窗口内条目（`idx >= skip_block`），其余恢复原裁剪语义；⑤ merge 分支按 `IsSWABlockValid(dst)` 选
  `Reuse`/`Acquire`；⑥ 启动校验改读 `runtime_config_.enable_non_contiguous_swa_mode`（覆盖
  `FORCE_NON_CONTIGUOUS_SWA=1`）；⑦ `fa_cached` 跨 prefill 步沿用、仅在离开 prefill 后清零；⑧ 非连续 SWA 校验
  下沉到 `PrepareV41OutLoc`（flash/paged 共用）；⑨ `ResolveV41C2StoreLoc` 抽出 ratio-2 偶位闸门以便单测；
  ⑩ `deepseek_v41_compressor_builder.h` 补 `<cstdint>`、GPU 用例注释与常量对齐、测试文件补尾换行；
  ⑪ e2e 脚本：`start.sh` 显式 export（原续行被注释打断导致 KLLM_LOG_FILE/限块/日志级别静默失效）、
  `stop.sh` 按 PID 文件 + 端口限定、`run_hit_probe.sh` 计数不依赖 `grep -c` 退出码并对断言失败非零退出。
  新增用例 7 个：`ReplayWindowMergeKeepsAscendingOffsets`、`ReplayWindowRebindsAfterWindowReset`、
  `ReplayWindowOomKeepsWindowUnbound`（T11b① 的"失败即关闭"路径）、`C2StoreLocPairGateAndReplayFilter`、
  `NonContiguousOffsetsShiftMapping`、`SwaEncoderReplayForcedOffForV41WhenNonContiguousForcedByEnv`、
  `ApplySwaEncoderReplayKeepsFaCachedAcrossPrefillSteps`（原 `...SetsFaCachedOnFirstPrefill` 按新语义改名）。
  复验见 `3-verify-report.md` §B.3。
- **T11b②（merge 路径 dst 判据）仍未覆盖**：修改后的判据是 `IsSWABlockValid(dst)`，但要构造"dst 为 replay 绑定块
  且发生 merge"需要把 merge 的 filled 块对齐到被绑定的尾块，现有夹具不具备该构型；本轮以"按 dst 状态判据"替代
  "按全局开关判据"（等价于恢复正常 dst 的 hit_count/LFU 语义），缺口保留待补。

