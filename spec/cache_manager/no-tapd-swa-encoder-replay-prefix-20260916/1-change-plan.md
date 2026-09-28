---
spec_version: "1"
spec_type: change-plan
id: "1070131059138320742"
status: designing
subdomain: cache_manager
work_type: feature
---

### A. 问题分析与方案总述【必填】

- 问题分析：`PrefixCacheManager::GetRequestPrefixBlockNumberInternal` 在 `need_swa_align=true`（本地调度入口）把 `cached_blocks` 截到 `last_swa_valid_idx`，`shared_token_num = last_swa_valid_idx * block_token_num`。SWA 窗口在 FA 复用终点无效时 `last_swa_valid_idx` 可为 0，整段 FA 作废。远程路径已有 `need_swa_align=false` 保住 `last_fa_valid_idx`，但随后 `GlobalCacheFetcher` 在 `pending.swa_enabled`（由 `!req->swa_kv_cache_blocks.empty()` 推断）时要求各卡 `swa_aligned_hit_len` 与 FA 连续前缀一致，否则再把全局 FA 清掉。`AppendFilledCachedBlock` 无条件 `SetSWABlockContentFixed`，近似 SWA 会污染 LFU。DSv4 启动已把 `block_token_num` 写成 256，`kSwaSize=128`，单 block FA 命中已大于 window。`ForwardRequest` 只有一个 `kv_cached_token_num`，attention / SWA / compressor 都经 `GetInputIdsLength()` 共用这一套 prefix/extend。公开 `plan_prefill_compress` 与 `PrepareDsv4MqaMeta` 都没有第二套 cached 长度；compressor 与 SWA store 却是**两次独立 launch**，可以只让 compressor 少写，不必拆 `cu_extend_lens`、也不必两次完整模型前向。官方 V4.1 语义是末窗与未缓存 suffix **同一次** forward：末窗只再生 SWA、不覆盖 global KV。
- 方案总体思路：加独立开关 `enable_swa_encoder_replay`（默认 false）。开且启动校验通过后：本地查询保全部 FA 命中，调度 skip = `align_down(FA − sliding_window, block_token_num)`；SWA 块仍分配但全标不 persist。请求上保留 `fa_cached_token_num`，**只给 compressor / indexer 的 write_plan 过滤**（默认 0 = 不额外过滤）；attention / SWA / `GetInputIdsLength()` / compressor `extend_lens` 仍只用 `kv_cached`。同一次 fused forward：末窗进 Q 写 SWA；compressor 不切 packed `kv_score`，丢掉 `position < fa_cached` 的 write 条目。`fa_cached` 仅在新请求（或 retract 后）第一次 prefill 与 `kv_cached` 不同，后续 chunk/decode 必须回退对齐。全局 Query/Put/Fetcher 关掉 SWA 相位，只认 FA。不实现 decoder bounded replay，不新增 CUDA 算子，不改 PD v2。

### B. 代码定位【必填】

Phase 1 配置（无依赖）
- `csrc/configure/schedule_config_parser.h` — `CacheManagerConfig` 增加 `enable_swa_encoder_replay`（默认 false）与预留 `enable_swa_approx_alt`（默认 false，不上 yaml）— 字段：`bool enable_swa_encoder_replay = false;`
- `csrc/configure/schedule_config_parser.cpp` — 读 `setting.batch_scheduler.enable_swa_encoder_replay`；在 `sliding_window_size` 从 `dsv4_attn->sliding_window` 写回之后调用 `FinalizeSwaEncoderReplayConfig()`：prefix 未开 / `sliding_window_size==0` / `block_token_num==0` / 两个近似开关同时 true → 打 WARNING 并强制 `enable_swa_encoder_replay=false`，进程不 abort
- `examples/ksana_llm.yaml` — 在 `enable_auto_prefix_cache` 旁加注释项，默认 false

Phase 2 cache 命中与 persist（依赖 Phase 1）
- `csrc/cache_manager/prefix_cache_manager.cpp` — `GetRequestPrefixBlockNumberInternal`：开关开时不按 SWA 截断 `cached_blocks`（行为对齐 `need_swa_align=false` 的 FA 保留），**不**置 `is_remote_loading`；`shared_block_num`/`unique_block_num` 按 `last_fa_valid_idx`；对外 `shared_token_num = align_down(last_fa_tokens − sliding_window_size, block_token_num)`（与 `shared_block_num * block_token_num` **不再相等**，调用方必须用 token 做 skip、用 block 做分配）；禁止 `IncrementHitCount`；`request->shared_block_num` 仍用 `last_fa_valid_idx`，避免 `UpdateRequestTokens` 把已在树上的末窗 FA 再 `AppendFilled`
- `csrc/cache_manager/prefix_cache_manager.cpp` — `AppendFilledCachedBlock`：仅当该 FA block persist 为真时 `SetSWABlockContentFixed`；encoder replay 下 persist 全假
- `csrc/cache_manager/prefix_cache_manager.h` / `PrefixCachedRequest` — 增加 `std::vector<uint8_t> swa_block_persist`（按下标与 FA `cached_blocks` 对齐，长度 `max(kv_cache_blocks, swa_kv_cache_blocks)`；越界不入库。空掩码=现网全入库，encoder replay 空掩码一律不入库）
- `csrc/cache_manager/cache_manager_interface.h` — 增加 `SetSwaBlockPersist(int64_t req_id, const std::vector<uint8_t>& persist)`；Direct 空实现
- `csrc/cache_manager/swa_cache_manager.cpp` — 不改驱逐公式；只保证 persist=0 的块永不 `is_content_fixed`

Phase 3 调度（依赖 Phase 2）
- `csrc/runtime/infer_request.h` / `csrc/runtime/forward_request.h` / `csrc/runtime/executor_infer_request.h` / `schedule_output` 序列化 — 增加 `fa_cached_token_num`（默认 0 = 与 `kv_cached_token_num` 相同）。`swa_block_persist` 按下标与 FA `cached_blocks` 对齐，长度 `max(kv_cache_blocks, swa_kv_cache_blocks)`；越界不得入库。InferRequest→ForwardRequest→ExecutorInferRequest 三处拷贝。禁止改 `GetInputIdsLength()` / `prefix_cache_len` 来表达 FA 长度
- `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp` — `ProcessPrefillingQueue`：`prefill_start_offset = shared_token_num`（skip）；分配仍按 FA `shared_block_num`；Allocate 成功后若开关开则 `swa_block_persist` 全 0 并 `SetSwaBlockPersist`；**第一次** prefill 置 `fa_cached_token_num = shared_block_num * block_token_num`。`SetKvCachedTokenNum` 会同步 `prefix_cache_len`：两者都必须等于 skip，禁止把 `prefix_cache_len` 写成 FA 长度（`GetInputIdsLength()` 取 max，会把末窗从 Q/SWA 里裁掉）。`LaunchPlanningTask`：若 `kv_cached_token_num>0` 则清 `fa_cached`（首步 Allocate 时 kv 仍为 0，write skip 保留；后续 chunk/decode launch 清零）。retract 路径同步清零
- `csrc/runtime/infer_request.cpp` — `SetKvCachedTokenNum` 不改语义；`fa_cached` 清零挂在后续 `LaunchPlanningTask`（`kv_cached>0`）与 retract，不挂这个 setter（避免首步还没跑就把 FA write skip 清掉）
- `csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.cpp` — 同上：hook 里 skip 走 `shared_token_num`；`prefix_cache_hit_tokens` 记 skip；Allocate 后打 persist 并写 `fa_cached`
- `csrc/batch_scheduler/strategy/continuous_batching.cpp` — V1 路径同样用 skip token，禁止把 `shared_block_num * block_token_num` 当成 skip

Phase 4 DSv4 接线（依赖 Phase 3，**不是新 CUDA 算子**）
- `csrc/models/deepseek_v4/attention_meta/deepseek_v4_mqa_builder.cpp` — **不改** `cu_extend_lens` / `ComputeSwaCacheBufferRange` 的输入：仍用 `kv_cached_token_num` 与 `GetInputIdsLength()`。末窗落在 extend 内，SWA store 写这段；c128 索引给这些 Q 去**读**已缓存 FA，不负责写
- `csrc/models/base/attention_meta/indexer_attention_meta_builder.cpp` / `c4_indexer_attention_meta_builder.cpp` — **不改**；indexer 的 Q/chunk 仍按 `GetInputIdsLength()`（replay 段的 Q 要查已缓存 FA）
- `csrc/models/deepseek_v4/attention_meta/deepseek_v4_compressor_builder.cpp` — `fa_cached` **只约束 write**，默认**不**改 `extend_lens`、不切 packed `kv_score`（`ragged_id` 必须与 attention 拼接一致）。`PreparePrefillPlan` 计数与 `ForwardPrefillC4` 之后丢掉 `position < fa_cached` 的 write_plan 条目（c4 短 suffix 时 kernel 的 `start_write_pos = seq/4*4-4` 会覆盖已缓存 FA 末 4 token）。`PrepareTailIndices` 拆开：tail-WRITE 仍用 `kv_cached`（replay 段要写 SWA tail）；encoder-replay 首步 **跳过 tail-READ**（`CopyTailToState` 读 SWA tail，skip 前缀此时无效）。`dp_tokens` / `extend_lens_host` 保持 `GetInputIdsLength()`
- `csrc/modules/attention/compressor.cpp` — 继续按 `flash_compressor.dp_tokens == sum(GetInputIdsLength())` 切 `kv_score` view；write 条数用过滤后的 `write_plan.shape[0]`。不改 CUDA `plan_prefill_compress`
- 禁止只改 `extend_lens` 不切 buffer。不实现 decoder SWA bounded replay；仅当确认必须改 CUDA 才回 clarify 升档

Phase 5 全局 cache（可与 Phase 4 并行，依赖 Phase 1）
- `csrc/batch_scheduler/global_cache_fetcher.cpp` — `pending.swa_enabled` 改为：请求有 SWA 块 **且** 未开 encoder replay；开则只聚合 FA `matched_ranges`，禁止因 `swa_aligned_hit_len==0` 丢掉 FA
- `csrc/ipc/functions/global_cache_query.cpp` — encoder replay 时 `use_swa=false`，不传 `GlobalCacheSwaContext`
- `csrc/executor/global_cache_put_worker.cpp` — `SubmitBatchPut` 跳过 `PutRequestSwaCache`
- `csrc/global_cache_connector/mooncake_connector.cpp` — Query 路径保持可被 `swa_ctx==nullptr` 走纯 FA（已有）；不删 `AlignHitBoundaryBySwa`，关开关仍走现网

Phase 6 单测（依赖对应 Phase）
- `csrc/cache_manager/prefix_cache_manager_test.cpp` — T01/T02/T03
- `csrc/configure/schedule_config_parser_test.cpp` — T06/T07
- `csrc/batch_scheduler/global_cache_fetcher_test.cpp` / `csrc/global_cache_connector/global_cache_connector_test.cpp` / `csrc/executor/global_cache_put_worker_test.cpp` — T05
- `csrc/models/deepseek_v4/attention_meta/` compressor builder 单测 — T04（`AppendPrefillPlans` host packing：write_plan 不含 `position < fa_cached`；extend 仍含末窗；`ShouldSkipCompressorTailRead` 首步为 true；`fa_cached==0` 时不过滤）

### C. 调用链影响【必填】

- `CacheManagerInterface::GetRequestPrefixBlockNumber` — 调用方：`continuous_batching_backend.cpp:567`、`global_cache_query_hook.cpp:129`、`continuous_batching.cpp:813`、`model_perf_backend.cpp:625`。skip 改走 `shared_token_num`，分配仍看 `shared_block_num`/`unique_block_num`。所有 mock 要允许两者不再成比例。
- `CacheManagerInterface::SetSwaBlockPersist` — 调用方：上述 Allocate 成功之后；`UpdateRequestTokens` → `AppendFilledCachedBlock` 读 persist。
- `GlobalCacheFetcher::Submit` / `FinalizePendingLocked` — 调用方：`GlobalCacheQueryHook` 异步完成。`swa_enabled` 误判会把纯 FA 命中打成 0（现网 PP 对齐逻辑）。
- `GlobalCacheQuery` IPC — 调用方：executor long-task。`use_swa` 必须跟 fetcher 同一开关，禁止半开。
- `GlobalCachePutWorker::PutRequestSwaCache` — 调用方：`SubmitBatchPut`。开 replay 时不得再 Put SWA。
- `ForwardRequest::kv_cached_token_num` — 调度 skip / MQA / SWA / `GetInputIdsLength()`。新增 `fa_cached_token_num` — **仅** compressor/indexer **write_plan 过滤**、三处请求拷贝 / `schedule_output`。MQA builder 与 indexer attention meta **不得**读 `fa_cached` 去改 `cu_extend_lens` / Q chunk。
- `InferRequest::SetKvCachedTokenNum` — 现网同时写 `prefix_cache_len`。encoder replay 首步两者 = skip；retract 清 kv 时必须清 `fa_cached`。
- PD v2 hook / `pd_v2_decode_hook.cpp` — **不改**（clarification 非目标）。

### D. 数据兼容

- yaml 新键缺省 false，旧配置行为不变
- Mooncake 里已有 `skv_` key 不删不读；关开关后现网 SWA Get/Put 仍可用
- 不迁移 prefix 树；开启后新请求的 SWA 不入库，旧树上已 `is_content_fixed` 的 SWA 本功能也不再查询

### E. 测试要点【必填】

- T01 → `PrefixCacheManager`：开关关，FA 命中但终点 SWA 无效 → `shared_token_num` 等于现网 `last_swa_valid_idx * block_token_num`（可为 0）
- T02 → 开关开，`block_token_num=256`、`sliding_window=128`、FA 命中 ≥1 block → `shared_block_num == last_fa`，`shared_token_num == (last_fa-1)*256`；`cached_blocks.size()==last_fa`；末窗 FA 块仍在树上
- T03 → 开关开，A 跑完 `UpdateRequestTokens` 后 B 查同前缀 → B 可 FA 命中；A 写过的 FA id `IsSWABlockValid==false`
- T04 → 首步 fused forward：MQA `cu_extend` 覆盖 `[kv_cached, seq)`；compressor `extend_lens` 仍等于 `GetInputIdsLength()`；write_plan 的 `position` 均 `≥ fa_cached`。c4 且新 suffix 少于 4 时未过滤会写出 FA 末 4 位，由 `CompressorPrefillPlanTest.C4ShortSuffixWritePlanSkipsFaCached` 拦住。`fa_cached==0` 时不过滤；`ShouldSkipCompressorTailRead` 覆盖首步 skip tail-READ
- T05 → fetcher：encoder replay 开、各卡只回报 FA ranges、`swa_aligned_hit_len=0` → 仍采纳 FA 连续前缀；PutWorker 0 次 `PutSwaBlocks`
- T06 → parser：`enable_swa_encoder_replay` 与 `enable_swa_approx_alt` 同时 true → 两者强制 false，服务可继续 parse
- T07 → parser：开关 true 但 prefix 关或 `sliding_window_size==0` → 强制 false，不抛异常
- T08 → `shared_token_num != shared_block_num * block_token_num` 时 EDS `prefill_start_offset` 取 token 而非 block 乘积；并置上 `fa_cached_token_num`
- T09 → 关开关回归：`MockConnectorSwaTest` 现网 `AlignHitBoundaryBySwa` 用例仍过

### F. 灰度回滚

- 运行时：yaml `enable_swa_encoder_replay: false` 重启即回现网
- 启动校验失败等同关闭，不需要另发版本
- 全局 cache：回滚后重新走 SWA Get/Put；残留 `skv_` 可继续用

### G. 风险待办【必填】

- `shared_token_num` 与 `shared_block_num * block_token_num` 脱钩后，任何仍用乘法还原 skip 的调用方会少跳 window、把共享 FA 再算一遍甚至写坏树节点。§C 列出的 mock/V1/EDS/hook 必须同 PR 改完。
- Fetcher 今日用「有 SWA 块 ⇒ swa_enabled」。encoder replay 仍会给请求分配空 SWA 块；若不改判定，FA 全局命中会被 `swa_aligned_hit_len==0` 清零——半开关。
- compressor packed `kv_score` 的 `num_tokens` 等于 `sum(extend_lens)`。默认保持 `extend_lens = GetInputIdsLength()`，只用 `fa_cached` 过滤 write_plan；禁止只改 `extend_lens`。
- `CopyTailToState` 读 SWA tail 不是 FA。encoder-replay 首步 skip 前缀没有有效 SWA，末窗 SWA 要等本层 `CopyKvScoreToTail`（compressor **之后**）才写入，故首步必须跳过 tail-READ。c4 在 skip 边界的 overlap 靠 replay 段 256 token 热身；不写入的 FA 末块允许近似。
- c4 短 suffix：`plan_prefill_compress` 的 `start_write_pos = seq/4*4-4` 会覆盖已缓存 FA 末 4 token，必须按 `position >= fa_cached` 过滤。c128 在 FA 256 对齐且 suffix 大于 0 时通常已不会写 replay，仍用同一过滤以免漏。
- `fa_cached` 若在第二 chunk / decode 忘了清，write 过滤会继续挡住真实新 token。调度必须在首步 `SetKvCachedTokenNum` 推进之后回退。retract 清 kv 时一起清。
- `prefix_cache_len` 若被写成 FA 长度，`GetInputIdsLength()` 取 max 后末窗不进 Q，SWA replay 失效。必须与 `kv_cached` 同为 skip。
- `enable_non_contiguous_swa_mode` 已只给尾部 FA 绑 SWA，与 persist 抽象重叠但语义不同（一个管分配，一个管入库）；禁止复用该 bool 代替 encoder replay。
- DSpark/MTP 本单不改 draft SWA 池；decode 步的 `ForwardRequest` 必须已是 `fa_cached==0`。decoder bounded replay（V4.1 CED 只跑 decoder 尾窗）非目标。

### Env 执行环境提示【必填】

- 本次改动能否在编码环境内做语法/类型级自检？能（`dpv3_mn_test` 编 C++ 单测；不需要真 GPU 跑通 T01/T03/T05–T09 的 CPU 侧断言）
- 是否涉及需要容器内才能验证的行为？是（T04 的 compressor/MQA meta 与 packing；T02 与 256 block 的数值对齐建议在有 DSv4 配置的测试夹具上跑）
- 建议的验证范围（增量单测目标）：`prefix_cache_manager_test`、`schedule_config_parser_test`、`global_cache_fetcher_test`、`global_cache_put_worker_test`、`global_cache_connector_test`、compressor/MQA builder 单测
- 是否预判需要集成测试：是；自动化程度：需人工触发（`scripts/e2e/fastpath_mtp/` 或 DSv4 serving 单请求，确认开关开时 prefix 命中长度变长、末窗不写坏共享 FA、输出可接受；PD 不测）
