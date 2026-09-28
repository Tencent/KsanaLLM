## Summary Card【必读】
- 改动范围（implementation_scope）：`1-change-plan.md` §B Phase 1–6。配置 `enable_swa_encoder_replay` / 占位 `enable_swa_approx_alt`；PrefixCacheManager skip=`align_down(FA−window,block)`、FA 块保留、persist 全 0 不入库 SWA；请求链路 `fa_cached_token_num` 只过滤 compressor write_plan；全局 Query/Put/Fetcher 关 SWA 相位。未改 MQA `cu_extend_lens`、indexer meta、PD v2、decoder bounded replay、`swa_cache_manager` 驱逐公式、`mooncake_connector.cpp`。
- 调用链摘要（call_chain_summary）：`GetRequestPrefixBlockNumber`（need_swa_align）→ skip=`shared_token_num`、分配=`shared_block_num` → Allocate → `InferRequest::ApplySwaEncoderReplayAfterAllocate`（persist 全 0 + 首次 prefill `fa_cached=FA_tokens`）→ fused forward：attention/SWA/`GetInputIdsLength()` 仍用 `kv_cached`；`PreparePrefillPlan` 在 `fa_cached>0` 时 host 建 write_plan 并 `shape[2]=1`；`PrepareTailIndices` 首步跳过 tail-READ。后续 `LaunchPlanningTask` 在 `kv_cached>0` 时清 `fa_cached`。全局：Fetcher `swa_enabled` 要求未开 replay；IPC Query `use_swa=false`；PutWorker 跳过 `PutRequestSwaCache`。
- 兼容风险（compat_risks）：yaml 缺省 false。`schedule_output` / InferRequestPatch 在 `kv_cached_token_num` 后插入 `fa_cached_token_num`（同版本 Engine/Executor 必须一起升）。开启后 SWA 不进 prefix 树、不 Put 全局 SWA。启动校验失败只 WARNING + 强制关开关，不 abort。
- 测试前置（test_prep）：增量目标见 Handoff。`prefix_cache_manager_test.cpp` 编进 **`cache_manager_test`**（无独立 `prefix_cache_manager_test` target）。T04 packing 在 `deepseek_v4_attention_meta_test` 走 host `AppendPrefillPlans`，不需要 GPU。本机 `dpv3_mn_test` cmake 曾因 Mooncake `v0.3.14-rc1` 重配卡住。
- 需回源（needs_reread）：clarification §E I4/I5、§J `prefix_cache_len`/`CopyTailToState`/`extend_lens`；change-plan §G Fetcher 半开关、c4 短 suffix、`fa_cached` 后续 chunk 必须回 0。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：有编译条件（`dpv3_mn_test`、`WITH_TESTING=ON`），**未验证**。增量 `make` 触发 cmake 重配：FetchContent 要把 Mooncake 从 `v0.3.11` 升到 `v0.3.14-rc1`（源码树已从 `dpv3_mn_build` 本地 fetch tag，未删 `_deps`）。configure 阶段 `kllm_vendor_run` 编 `mooncake_store` 卡住/失败（vendor_dep FATAL_ERROR 吞掉子 make 输出），业务 `.cpp` 未进入编译。容器侧必须自己重新 cmake+make，**不能把本字段当成已通过**。
- 增量单测范围（unit_test_targets）：
  - cache_manager_test
  - schedule_config_parser_test
  - global_cache_fetcher_test
  - global_cache_put_worker_test
  - global_cache_connector_test
  - infer_request_test
  - executor_infer_request_test
  - deepseek_v4_attention_meta_test
- 覆盖缺口对照：
  - T01 → `PrefixCacheManagerSWATest.EncoderReplayOffInvalidSwaEndpointDropsSkipToZero`：关开关、驱逐全部已匹配 SWA 后 `shared_token_num==0`。`EncoderReplayOffKeepsSwaAlignedSkip` 覆盖 SWA 有效时的成比例 skip。
  - T02 → `PrefixCacheManagerEncoderReplayTest.SkipIsOneBlockLessThanFaHit`：256/128，`shared_token_num==(shared_block_num-1)*256`。
  - T03 → `SuccessorHitsFaWithoutPersistedSwa`：persist=0 后 `IsSWABlockValid==false`，后继仍 FA 命中。
  - T04 → `CompressorPrefillPlanTest.C4ShortSuffixWritePlanSkipsFaCached`（`deepseek_v4_attention_meta_test`）：c4 overlap 短 suffix，`fa_cached=1024` 时 write_plan 全部 `position≥fa_cached`，compress 仍覆盖 replay 窗；`fa_cached=0` 会写出 FA 末段。`ShouldSkipCompressorTailRead` 首步 true。
  - T05 → `EncoderReplayFetcherTest.FaOnlyHitAdoptedWhenSwaPhaseDisabled`（`swa_aligned_hit_len=0` 仍采纳 FA）；`PutWorkerSwaTest.EncoderReplaySkipsPutSwaBlocks`。
  - T06 → `SwaEncoderReplayAndApproxAltBothForcedOff`（parse 后再置 `enable_swa_approx_alt` 调 `FinalizeSwaEncoderReplayConfig`）。
  - T07 → prefix 关 / `dsv4_attn==nullptr`（window=0）强制关开关。
  - T08 → EDS 仍把 `prefill_start_offset=shared_token_num`（既有路径）；`ApplySwaEncoderReplayAfterAllocate` 单测覆盖首次 `fa_cached`。无独立 EDS 调度单测。
  - T09 → 未改 `MockConnectorSwaTest`；请跑 `global_cache_connector_test` 回归。
- 是否需要集成测试：是；`pending_integration_decision`（人工触发 DSv4 serving 单请求：开关开时 prefix 命中变长、末窗不写坏共享 FA；PD 不测）
- 已知不确定项（供容器侧失败归因参考）：
  - cmake 可能因 Mooncake `v0.3.14-rc1` vendor 重建失败（可能导致编译失败）。`dpv3_mn_build` 已有该 tag 的源码/产物，可 `FETCHCONTENT` 复用，禁止 `rm -rf` `_deps`。
  - `schedule_output` 序列化插入 `fa_cached_token_num`：若容器只编了部分 IPC 单测，旧 payload 会对不齐（可能导致测试失败）。
  - T06 依赖 `SetCacheManagerConfig` 后再次 `Finalize`；真实启动路径是 `UpdateModelConfig` 里 `enable_swa_approx_alt` 仍为 false（yaml 不上该键），双开只能测 Finalize 本身。
  - EncoderReplay 夹具直接写 `cached_requests_` / `swa_cache_manager_`（测试友元/同文件可见性）；若头文件可见性变化可能导致编译失败。
  - `LaunchPlanningTask` 用 `kv_cached_token_num>0` 清 `fa_cached`：首步若调度提前 `SetKvCachedTokenNum(skip)` 再 launch，会误清 write skip（可能导致测试/语义失败）。设计约定清零挂在首步完成之后；当前实现挂在「后续 launch」。

## 实现要点（容器/评审对照 §B）

### Phase 1
- `CacheManagerConfig::enable_swa_encoder_replay` 默认 false；`enable_swa_approx_alt` 不上 yaml。
- `FinalizeSwaEncoderReplayConfig()`：缺 prefix / `sliding_window_size==0` / `block_token_num==0` / 两开关同时 true → WARNING，强制关；不 abort。
- `examples/ksana_llm.yaml` 注释项默认 false。

### Phase 2
- `AlignDownSwaEncoderReplaySkip`；encoder replay + `need_swa_align`：不 resize FA、不 `is_remote_loading`、不 `IncrementHitCount`；`shared_block_num=last_fa`，`shared_token_num=align_down(FA−window)`。
- `SetSwaBlockPersist`；`AppendFilledCachedBlock` 仅 persist 真才 `SetSWABlockContentFixed`。
- `swa_cache_manager.cpp` 未改。

### Phase 3
- `fa_cached_token_num`：InferRequest / ForwardRequest / ExecutorInferRequest / InferRequestPatch / schedule_output 快照与序列化。
- `ApplySwaEncoderReplayAfterAllocate`：EDS / hook / V1 在 Allocate 成功后调用；hook 路径 `prepared_by_hook` 时 backend 不再打一遍。
- `GetInputIdsLength()` 未改。`ResetPrefillingTokens` / retract 清 `fa_cached`。decode 的 `GetForwardRequest` 强制 `fa_cached=0`。

### Phase 4
- `deepseek_v4_compressor_builder.cpp`：`fa_cached>0` host `AppendPrefillPlans`/`UploadPrefillPlan`（`shape[2]=1`）；tail-READ skip；tail-WRITE 不变；extend 仍 `GetInputIdsLength()`。
- MQA / indexer builder **不改**。`compressor.cpp` 仅注释 `shape[2]!=0` 含 host 过滤后的 write_plan。

### Phase 5
- Fetcher：`pending.swa_enabled = has_swa && sizes_match && !IsSwaEncoderReplayEnabled()`。
- Query：`use_swa` 要求 `!enable_swa_encoder_replay`。
- Put：`enable_swa_encoder_replay` 时 `PutRequestSwaCache` 返回 0。
- `mooncake_connector.cpp` 未改。

### 未列入 §B 的文件
- 无新生产文件。测试加在已有 `*test.cpp`：`infer_request_test.cpp`、`executor_infer_request_test.cpp`（T08/decode `fa_cached` 生命周期），未新增 test 二进制 CMake 条目。
