---
spec_version: "1"
spec_type: change-plan
id: "1070131059138626460"
status: designing
subdomain: cache_manager
work_type: feature
---

### A. 问题分析与方案总述【必填】

> 本版按用户裁据「不确定项以 SGLang 为准，不以本仓库 V4 分支为准」复核后修订（2026-09-24 第 2 版：新增 Phase 2b；第 3 版：按用户选定「复用 manager」路线改写 Phase 2b，不再引入私有块概念），并把原「沿用 V4 窗口全 -1」的默认结论判定为**不等价**（见 §A 问题 6）。

- 问题分析（代码调研结论，业务背景见 `0-clarification.md §B`）：
  1. **V4.1 compressor 是无条件全 token 写**：`deepseek_v41_compressor_builder.cpp::PrepareV41Tokens` 从 `prefix_len = seq_len - GetInputIdsLength()` 起算，用 `atb_kv_cache_base_blk_ids` + `GetPhysicalTokenPos` 直接算物理槽位，没有 `fa_cached` 概念。开 encoder replay 后 replay 段（`[skip, fa_cached)`）会把 prefix 树共享块的已缓存 KV 行重写，破坏「共享块内容不可变」的既有假设（V4 靠 host `write_plan` 的 `position >= fa_cached` 过滤避免，V4.1 没有对应的 host 计划层）。
  2. **indexer K 与主 KV 共用同一组槽位张量**：`sparse_mla_indexer.cpp:191-194` 的 `ForwardIndexerStore` 按 `compress_ratio` 取 `c1_out_loc_tensor` / `c2_out_loc_tensor`，与 compressor 的 store 是同一份槽位。因此**过滤一处即可同时保护主 KV 与 indexer K**，不需要像 V4 那样分别过滤 compressor / indexer 计划。
  3. **置 -1 的副作用可控**：`c1.cu` 的 `kNorm` 主 store kernel 在 `out_loc < 0` 时仍发布 pre-RoPE latent（`c1.cu:155-186`），正是 index-source 层 wk 的数据来源；`c2.cu` 的 pooling / parking 只用 `positions` / `indices`，不读 out_loc，因此 ratio-2 的 ring 状态照常 ingest。即 **`out_loc = -1` 只跳 store，不破坏 replay 段的数据流与 state ring**，无需改 CUDA、不升 XL。
  4. **MQA 侧已有天然 floor**：`deepseek_v41_mqa_builder.cpp::GetSwaPoolTokenPos` 以 `swa_block_idx_offsets[0]` 为基准，越界返回 -1；而 encoder replay 下 `prefix_cache_manager.cpp:341` 的窗口收集被 `!encoder_replay` 跳过（`swa_window_fa_block_idxs` 为空），首个被绑 SWA 的 FA 块 = `fa_unique_block_num` 的首块（≥ FA 命中边界）。因此 `[skip, fa_cached)` 的 `raw_out_loc` / `swa_prefix_tail_block_indices` 全为 -1（显式无效，不是回收块脏数据），与 V4 语义一致。
  5. **V4.1 缺启动校验**：`FinalizeSwaEncoderReplayConfig()`（`schedule_config_parser.cpp:1462`）只校验 prefix / `sliding_window_size` / `block_token_num` / 两近似开关，且**拿不到 `model_config`**。V4.1 若同时启用 `enable_non_contiguous_swa_mode`，会在 `PrepareMqaV41Flash` 的 `KLLM_CHECK_WITH_INFO(!enable_non_contiguous_swa_mode)` 上 abort；`block_token_num` 为奇数时 ratio-2 配对边界（SGLang `end % 2` 等价约束）不成立。
  6. **V4 分支的 replay 窗口 SWA 槽位全 -1，与 SGLang 不等价**：encoder replay 下 `prefix_cache_manager.cpp:341` 跳过窗口收集（`swa_window_fa_block_idxs` 为空），`GetAllocatableSWACache` 的候选区间只有 `[cur_fa_block_num, new_fa_block_num)` → 只有跨过 FA 边界的新块绑到 SWA；`[skip, fa_cached)` 的 `raw_out_loc` / `swa_prefix_tail_block_indices` 全为 -1（**既不写也不读**）。SGLang 的 `run_encoder_swa_replay` 是「`window.reset(slot)` → 把缓存前缀末窗口 KV 写进请求局部窗口」，主 forward 与后续 decode 的窗口完整。V4 每层有压缩主 KV 兜底故 e2e 输出可读；**V4.1 的 late layers 21..39 无 compressor/indexer、注意力只吃 SWA 窗口**（`deepseek_v41_late_layer_tail.h`：只欠自己 `sliding_window` 的 KV），窗口空洞会让边界后约 127 个 token（含第一个生成 token）的窗口近乎全空 → 语义级差异，按「不确定以 SGLang 为准」必须补。
- 方案总体思路：**做三处实质改动，其余复用 V4 已合入的模型无关管道**（`fa_cached_token_num` 生产/传递/清零、`skip = align_down(FA − window, block)`、`swa_block_persist` 全 0、全局只 FA）。
  - Phase 1：把 `model_config` 传进 `FinalizeSwaEncoderReplayConfig()`，为 V4.1 追加两条启动校验（非连续 SWA 模式、`block_token_num` 偶数），失败仍走「WARNING + 强制关闭、不 abort」。
  - Phase 2：在 V4.1 compressor 的 host 槽位填充处按 `fa_cached` 过滤 —— `pos < fa_cached` → `c1_out_loc = c2_out_loc = -1`，`positions` / `indices` 保持全量。抽纯函数 `ResolveV41StoreLoc` 暴露给单测（对齐 V4 `AppendPrefillPlans` 被暴露给测试的做法）。
  - **Phase 2b（SGLang 对齐，本单新增；实现路线：复用 manager）**：把 replay 窗口 `[skip, fa_cached)` 所在的共享尾块也**绑上 SWA** —— 首个请求 `AllocateSWABlock`，同前缀并发请求 `AcquireSWABlock` 共享同一块（同前缀 + 同 FA 长度 ⇒ skip/floor 相同 ⇒ 写入值逐字节相同）；绑定进入 `swa_window_fa_block_ids` / `swa_window_block_idxs`（**按下标归并插入**），于是 `swa_kv_cache_blocks` / `swa_kv_cache_block_idx_offsets` 的首项下标 = `skip / block_token_num`，`GetSwaPoolTokenPos` 的 floor 自然落在 `skip`。**不变量与前提（评审后补充）**：窗口下标必须与数组等长、严格升序且连续（`offsets[i] == offsets[0] + i`，模型侧据此定位 SWA 行）；绑定本身按窗口内容幂等 —— `shared_block_num` 也会被不重算窗口的路径推进（prefill 后进入 decode 的那一步 fill），此时窗口里可能已含 replay 起点，必须跳过已存在下标（否则会多加一次 holder）并归并插入（无脑前插会产生重复/非升序 offsets，已由实机日志 `(3,3,4)` 证实），插入后以 `KLLM_CHECK` 兜底。**永不置 content-fixed** → 跨请求仍不构成 SWA 命中。代价与纪律：尾块是 shareable 节点，只能走引用计数（`SetReclaimable`），且 merge 路径需以 `AcquireSWABlock` 取代 `ReuseSWABlock` 以免非 content-fixed 块混进 LFU 列表；同一尾块会被「创建者 floor」与「replay floor」先后写入，属已接受的近似偏差。
  - MQA / late layer / DSpark 侧预期零逻辑改动，但必须用单测固化契约（Phase 3/4）：MQA 的 -1 floor、draft forward 的 `fa_cached == 0`。
  - 不新增 CUDA 算子、不改 `csrc/models/deepseek_v4/`、不裁 late layers 尾窗（SGLang 的 `late_layer_tail` 需收窄整条 prefill prepare 链且属算力优化，非语义差异）、不给 draft 新增 replay。

### B. 代码定位【必填】

**Phase 1 — V4.1 启动校验（无依赖）**
- `csrc/configure/schedule_config_parser.h:614` — `void FinalizeSwaEncoderReplayConfig();` → `void FinalizeSwaEncoderReplayConfig(const BaseModelConfig& model_config);`（需读 `model_config.dsv41_attn`）
- `csrc/configure/schedule_config_parser.cpp:1457` — 调用点传 `model_config`（该处已在 `UpdateModelConfig(BaseModelConfig&)` 内，且位于 `enable_non_contiguous_swa_mode` / `force_non_contiguous_swa_mode` 解析（:1419-1425）之后，环境变量绕过风险已被覆盖）
- `csrc/configure/schedule_config_parser.cpp:1462` — 函数体：`enable_swa_encoder_replay` 为 true 且 `model_config.dsv41_attn != nullptr` 时追加两条校验：`block_token_num % 2 != 0`、`cache_manager_config_.enable_non_contiguous_swa_mode == true` → `KLLM_LOG_WARNING` + 置 `false`（沿用现有「不开功能、进程不 abort」语义）
- `csrc/configure/schedule_config_parser_test.cpp` — 新增 V4.1 校验用例（见 §E T07b/T09）

**Phase 2 — V4.1 compressor 槽位过滤（依赖 Phase 1 的开关语义，核心改动）**
- `csrc/models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.h` — 新增测试可见的纯函数声明（头文件注释写清「只过滤 store 槽位；latent 发布与 ring parking 不受影响」）：
  ```cpp
  // encoder replay: returns -1 for pos < fa_cached (never overwrite a shared/cached FA row),
  // otherwise the physical slot. Pure host helper, shared with unit tests.
  int32_t ResolveV41StoreLoc(const std::vector<int32_t>& block_ids, int pos, int compress_ratio, int block_token_num,
                             uint32_t fa_cached);
  ```
- `csrc/models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.cpp:23-30,32-66` — `GetPhysicalTokenPos` 保留为 `ResolveV41StoreLoc` 的内部实现（`fa_cached == 0` 分支与现网逐元素一致）；`PrepareV41Tokens` 内取 `const uint32_t fa_cached = static_cast<uint32_t>(req->fa_cached_token_num);`，`c1_out_loc` 用 `ResolveV41StoreLoc(block_ids, pos, 1, block_token_num, fa_cached)`，`c2_out_loc` 用 `(pos & 1) == 1 ? ResolveV41StoreLoc(block_ids, pos, 2, block_token_num, fa_cached) : -1`；`positions_host` / `indices_host` 仍逐 token push（kernel 行对齐、C2 parking 依赖）
- `csrc/models/CMakeLists.txt:105` 之后 — 注册新测试目标 `deepseek_v41_compressor_builder_test`（照抄 `deepseek_v41_late_layer_tail_test` 的 `cpp_test(... DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})` 形态）

**Phase 2b — replay 窗口 SWA 绑定（复用 `SWACacheManager`，SGLang 对齐，依赖 Phase 2 的 skip 语义）**
- `csrc/cache_manager/prefix_cache_manager.h` — `PrefixCachedRequest` 只新增幂等标记 `bool replay_tail_swa_bound = false;`；**不新增任何块持有字段** —— 绑定直接进既有 `swa_window_fa_block_ids` / `swa_window_block_idxs`，出参组装与释放路径自动覆盖
- `csrc/cache_manager/prefix_cache_manager.cpp::AllocateRequestBlocksInternal` — 在既有「SWA 资源预检查」之后、FA 块 pop 之前插入绑定步骤（顺序理由：此处失败只需回滚自己，不动 FA 块）：
  ```cpp
  // encoder replay：replay 窗口 [skip, fa_cached) 落在共享 FA 块里，没有任何新 FA 块覆盖它。
  // 把这段窗口所在的尾块也绑上 SWA（复用 manager，不置 content-fixed）：
  // 首个请求 AllocateSWABlock，同前缀并发请求 AcquireSWABlock 共享同一块
  // （同一前缀 + 同一 FA 长度 ⇒ skip 相同 ⇒ floor 相同 ⇒ 写入值逐字节相同）。
  if (encoder_replay_ && !cached_request->replay_tail_swa_bound) {
    skip_block   = AlignDownSwaEncoderReplaySkip(shared_block_num * block_token_num, sliding_window_size,
                                                 block_token_num) / block_token_num;
    bind_range   = [skip_block, shared_block_num);                 // V4.1 配置下恰好 1 个块
    missing_cnt  = count(i in bind_range where GetSWAMemoryBlockId(fa_id(i)) < 0);
    if (missing_cnt > swa_cache_manager_->GetAvailableBlockCount(cached_request->swa_window_fa_block_ids))
      return Status(RET_OUT_OF_DEVICE_MEMORY, "...");              // 先检查后分配，避免半分配
    for (i in bind_range) {                                        // 已有 → Acquire；否则 Allocate
      mem = GetSWAMemoryBlockId(fa_id(i));
      if (mem >= 0) AcquireSWABlock(req_id, fa_id(i));
      else if ((mem = AllocateSWABlock(req_id, fa_id(i), i)) < 0) { /* 回滚本次已绑的，再返回 OOM */ }
    }
    prepend (i, fa_id(i)) 到 swa_window_fa_block_ids / swa_window_block_idxs;   // 保持下标升序
    cached_request->replay_tail_swa_bound = true;
  }
  ```
- `csrc/cache_manager/prefix_cache_manager.cpp:1024-1053` — **出参组装不改**：既有循环按 `swa_window_fa_block_ids` 取 `GetSWAMemoryBlockId` 生成 `swa_req_block_ids` / `swa_block_idx_offsets`，前导尾块自然成为首项 → `offsets[0] == skip_block` → `GetSwaPoolTokenPos` 对 `pos ≥ skip` 返回有效槽位、`pos < skip` 返回 -1（floor = replay 起点）
- `csrc/cache_manager/prefix_cache_manager.cpp`（`MergeFilledCachedBlocks` 的「dst 已有 SWA」分支）— 开关开时把 `ReuseSWABlock(req, dst_fa_block_id)` 换成 `AcquireSWABlock(req, dst_fa_block_id)`：`ReuseSWABlock → IncrementHitCount` 会把 reclaimable 块插进 **content-fixed 的 LFU 列表**，而本绑定永不 content-fixed，之后 `AcquireSWABlock` 只清 `reclaimable_non_content_fixed_`、清不掉该 LFU 表项 → 存在被 `EvictOneSWABlock` 强放仍在使用的块的风险
- `csrc/cache_manager/prefix_cache_manager.cpp:1606`（`DropUnbackedSwaBlocks`，唯一调用点 `global_cache_fetcher.cpp:420`）— 开关开时 early-return（replay 下 `swa_enabled=false` 本就不该走到，双保险）
- 释放路径**零改动**：`DestroyFinishedRequest` 的 `SetReclaimable` 循环与窗口滑动逻辑已覆盖 `swa_window_fa_block_ids`，引用计数负责到底；绑定对象是树上 shareable 块，`TruncateRequestBlocks` 的非 shareable 分支不会 Free 它
- 日志：绑定步骤加 `KLLM_LOG_DEBUG`（req_id / fa_tokens / skip / tail_block_idx / allocate_or_acquire），供 e2e 断言与排障
- 模型侧零改动：`deepseek_v41_mqa_builder.cpp::GetSwaPoolTokenPos` 因 `offsets[0]` 前移到 `skip_block` 而自动把 floor 落在 `skip`（低于 skip → -1），`raw_out_loc` / `swa_prefix_tail_block_indices` 无需任何新参数
- 已知并接受的偏差：同一尾块可能先后被「尾块创建者」（floor = 尾块起点 − 一个块）与「replay 请求」（floor = 尾块起点）写入，后写覆盖先写；同前缀并发写入值相同；merge 采纳以最后写入者为准（见 §G）

**Phase 3 — MQA / meta 契约固化（预期零逻辑改动）**
- `csrc/models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.cpp:21-29` — `GetSwaPoolTokenPos` 由 TU-local 提升为头文件可见的内联函数（如 `V41SwaPoolTokenPos`，签名不变），供单测固化 -1 floor 契约；`PrepareV41OutLoc` / `PrepareV41BlockIndices` 逻辑不改
- `csrc/models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.h` — 声明上述内联函数
- `csrc/models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.{h,cpp}` — 不改（无需新增张量；`kSwaSize`、`cu_prefix_lens`、`swa_prefix_tail_block_indices` 复用）

**Phase 4 — DSpark / MTP 清零与 draft 窗口（依赖 Phase 2）**
- `csrc/runtime/executor_infer_request.cpp:188-190` — 既有 `infer_stage == kDecode → fa_cached_token_num = 0`，不改；补测试证明 draft forward 命中该分支
- `csrc/runtime/schedule_output.h:108` — `snap.infer_stage = is_decode ? InferStage::kDecode : req->infer_stage`：go 阶段必须查实 DSpark draft 走的是 decode 快照（`csrc/runtime/speculative/dspark/dspark_decoder.cpp:71-80` 组装 `forwarding_tokens`，`model_builder->BuildModelInput(schedule_output, model_input)`）；若该路径复用的是 prefill 快照，则在 `dspark_decoder.cpp` 组装 draft 前显式 `infer_req->fa_cached_token_num = 0`（与 `infer_request.cpp:273,481` 的 retract/planning 清零点同类）
- `csrc/runtime/infer_request.{h,cpp}` — 不改（`fa_cached` 生命周期沿用：仅首段 prefill 置 `shared_block_num * block_token_num`）

**Phase 5 — 调度 / 全局 cache / 运行时管道（复用确认，不改代码）**
- `csrc/runtime/infer_request.cpp:193-211`（`ApplySwaEncoderReplayAfterAllocate`：persist 全 0 + `fa_cached`）、`csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp:688`、`global_cache_query_hook.cpp:164`、`strategy/continuous_batching.cpp:905`（skip 用 token，分配用 block）
- `csrc/batch_scheduler/global_cache_fetcher.cpp:124`（`swa_enabled` 开关分叉）、`csrc/ipc/functions/global_cache_query.cpp:219`、`csrc/executor/global_cache_put_worker.cpp:99`
- `csrc/cache_manager/prefix_cache_manager.cpp:25-30,309-390`（skip 公式与 persist 门控）、`swa_cache_manager.cpp`（不改驱逐）
- 以上均为模型无关实现，V4.1 直接复用；本阶段只补 V4.1 参数下的回归断言（`sliding_window=128`、`block_token_num=256`）

**Phase 6 — e2e 项目（依赖 Phase 1~5）**
- 新建 `scripts/e2e/dsv41_encoder_replay/`：`NOTES.md`、`config.env`、`start.sh`、`stop.sh`、`run_hit_probe.sh`（命中探测，产出 `runs/<id>/hit_report.md`，形态对齐 `scripts/e2e/dpv4_flash_tp4/runs/flash_chat_hit_20260916_192630/hit_report.md`）
- 结构参照 `scripts/e2e/dpv4_flash_tp4/{config.env,start.sh,stop.sh}`（GPU/端口/日志软链/MPS 复位约定）；yaml 从 `/data1/winminkong/support_dsv41-flash/ksana_llm_dsv4_fp4_chunk.yaml` 派生三份到 `/tmp`：A 开关关、B 开关开、C 开关开 + DSpark/MTP 开一档；`model_dir=/data1/models/DeepSeek-V4.1-Flash`、TP=4、`enable_auto_prefix_cache: true`、`enable_async: false`、`KLLM_LOG_LEVEL=DEBUG`

### C. 调用链影响【必填】

- `FinalizeSwaEncoderReplayConfig` — 调用方唯一：`ScheduleConfigParser::UpdateModelConfig`（`schedule_config_parser.cpp:1457`）；签名加参数不影响其它调用点。新增分支仅 `dsv41_attn != nullptr` 生效，V4 路径行为不变
- `ResolveV41StoreLoc`（新公开纯函数） — 调用方：`PrepareV41Tokens`（`deepseek_v41_compressor_builder.cpp`，TU 内）+ 新单测
- `PrepareV41Tokens`（TU-local） — 调用方：`PrepareCompressorV41`（同文件:87,97）→ `DeepSeekV41AttentionMetaCreator::BuildAttentionMetas`（`deepseek_v41_attention_meta_creator.cpp:63`，每步 forward 都走）
- `V41SwaPoolTokenPos`（TU-local → 头文件内联） — 调用方：`PrepareV41OutLoc`、`PrepareV41BlockIndices`（`deepseek_v41_mqa_builder.cpp:41,86`）+ 新单测；语义不变，仅可见性变化
- `ForwardRequest::fa_cached_token_num` — 生产者：`InferRequest::ApplySwaEncoderReplayAfterAllocate`（`infer_request.cpp:208`）、`executor_infer_request.cpp:189`（decode 清 0）、`event_driven_schedule_processor.cpp:354`（清 0）、`schedule_output.cpp` 序列化/快照拷贝；本次新增消费方：`PrepareV41Tokens`
- `CacheManagerInterface::SetSwaBlockPersist` / `GetRequestStepBlockNumber` / `AllocateRequestBlocks` — 调用方（`continuous_batching_backend.cpp:688`、`global_cache_query_hook.cpp:164`、`strategy/continuous_batching.cpp:905`）不变；`GetRequestStepBlockNumber` 返回 `total_required − cached_blocks.size()`，encoder replay 下即 `fa_unique_block_num`，SWA 只绑新块 —— 这是 Phase 3 floor 契约的前提，改 `prefix_cache_manager` 前必须先看这里
- `AllocateRequestBlocks` 的出参 `swa_req_block_ids` / `swa_block_idx_offsets`（首项为 replay 尾块，下标 = `skip_block`） — 消费方：调度侧写入 `req->swa_kv_cache_blocks` / `req->swa_kv_cache_block_idx_offsets` → `ForwardRequest` 快照 → V4.1 MQA builder 的 `GetSwaPoolTokenPos`；`InferRequest::ApplySwaEncoderReplayAfterAllocate`（`infer_request.cpp:193-211`）按 `max(kv_cache_blocks.size(), swa_kv_cache_blocks.size())` 生成全 0 persist mask，长度随之增加（语义不变）
- 尾块绑定的消费/释放面：`DestroyFinishedRequest`（`SetReclaimable` 循环）、窗口滑动（`UpdateRequestTokens`）、`MergeFilledCachedBlocks`（dst 已有 SWA 分支，本单在开关内改用 `AcquireSWABlock`）、`DropUnbackedSwaBlocks`（本单在开关内 early-return）、`PutSwaBlocks`/snapshot（靠 encoder replay 开关短路，e2e 复核）
- `GlobalCacheFetcher::Submit` / `GlobalCacheQuery` / `GlobalCachePutWorker::PutRequestSwaCache` — 调用方不变，只做 V4.1 参数回归

### D. 数据兼容

- 复用既有 yaml 键 `setting.batch_scheduler.enable_swa_encoder_replay`（默认 `false`），**不新增配置字段**，无数据迁移
- 开启后新请求的 SWA 不再入共享池；全局 cache 中历史 `skv_` 残留不读不删，关闭开关即恢复现网 SWA Get/Put
- V4 与 V4.1 共用同一开关：单进程只服务一个模型，且 V4 分支代码零改动，不存在同进程双语义冲突

### E. 测试要点【必填】

- T01（clarification §G T01）→ `prefix_cache_manager_test`：V4.1 参数（`sliding_window=128`、`block_token_num=256`）下开关关，FA 命中但终点 SWA 无效 → `shared_token_num` 等于现网 `last_swa_valid_idx * block_token_num`
- T02 → `prefix_cache_manager_test`：开关开、FA 命中 4 个 block → `shared_block_num == 4`、`shared_token_num == 768`（`align_down(1024−128, 256)`）、末窗 FA 块仍在树上
- T03 → `prefix_cache_manager_test`：开关开，A 请求结束后 B 查同前缀 → B 可 FA 命中，A 写过的路径 `IsSWABlockValid == false`
- T04 → 新增 `deepseek_v41_compressor_builder_test`（纯 CPU，无需 device）：
  - `fa_cached=1024, kv_cached=768, seq=1100, block_token_num=256, block_ids={3,4}` → `c1_out_loc[pos] == -1`（pos<1024）、`c1_out_loc[1024] == block_ids[0]*256`；`c2_out_loc` 在 `pos<1024` 全 -1、`pos>=1024` 仅奇数位非 -1
  - `fa_cached=0` → 与改动前逐元素一致（回归）
  - `positions` 连续覆盖 `[768, 1100)`，`indices` 长度与 positions 相同（parking 不被过滤）
- T05 → 新增 `deepseek_v41_mqa_builder_test`（纯 CPU）：`block_ids={7,8}, offsets={4,5}, block_token_num=256` → `V41SwaPoolTokenPos(..., 1023, ...) == -1`、`(..., 1024, ...) == 7*256`、`(..., 1279, ...) == 7*256+255`、`(..., 1280, ...) == 8*256`（固化 floor = 首个 SWA 绑定块）
- T06 → `infer_request_test` / `executor_infer_request_test`：`infer_stage == kDecode` 时 `ForwardRequest::fa_cached_token_num == 0`（覆盖 DSpark draft 形态）；`kContext` 时保留
- T07 → `schedule_config_parser_test`：开关 true 但 prefix 关 / `sliding_window_size == 0` / 与 `enable_swa_approx_alt` 同开 → 强制 false 且不抛异常（沿用 V4 用例）
- T07b → `schedule_config_parser_test`（新增）：V4.1 配置 + 开关 on + `enable_non_contiguous_swa_mode: true` → 开关被强制 false、进程不 abort；`block_token_num` 为奇数 → 同样强制 false
- T08 → `global_cache_fetcher_test` / `global_cache_put_worker_test`：开关开 → fetcher 只聚合 FA ranges、`swa_aligned_hit_len==0` 不清零 FA；PutWorker 0 次 `PutSwaBlocks`
- T09 → `deepseek_v41_compressor_builder_test`：`skip / fa_cached` 与奇偶的组合（`fa_cached=1023` 边界）→ 过滤按 position 判定，`pos=1022` 仍为 -1、`pos=1023` 过滤后 `c1_out_loc == -1`
- T10（真机，`manual`）→ `scripts/e2e/dsv41_encoder_replay/run_hit_probe.sh`：
  - A 档（开关关）基线：命中被 SWA 对齐截断
  - B 档（开关开，MTP=0）：`encoder replay prefix query` 日志出现 `encoder_replay=1`、`last_fa` 为全量、`skip_tokens == (last_fa−1)*256`、无 `set SWA content-fixed`、无 `disable swa encoder replay`、无 CUDA error，输出可读
  - C 档（开关开 + DSpark/MTP 开）：draft 正常产出、无 CUDA error、输出可读
  - 窗口重建专项：B/C 档用同一 prompt 对比「开关开 vs 关」的首 token logprob / 输出文本；窗口空洞未修时该对比会显著劣化（Phase 2b 的验收信号）
- T11 → `prefix_cache_manager_test`（新增，纯 CPU）：开关开、`block_token_num=256`、`sliding_window=128`、FA 命中 4 个块（`shared_block_num=4`、skip=768）→ 首个请求对尾块走 1 次 `AllocateSWABlock`；第二个同前缀请求走 `AcquireSWABlock`（0 次 Allocate）且**不返回 OOM**；`swa_window_fa_block_ids.front()` 为尾块、`swa_block_idx_offsets[0] == 3`、与 `swa_kv_cache_blocks` 等长且升序；`V41SwaPoolTokenPos` 对 768 非 -1、对 767 为 -1；该绑定 `IsSWABlockValid == false` 且 `SetSWABlockContentFixed` 调用 0 次；结束时 `SetReclaimable` 1 次、`FreeSWABlock` 0 次；重复 `AllocateRequestBlocks` 不重复绑定
- T11b → `prefix_cache_manager_test`（新增）：① 绑定阶段池空且无可驱逐块 → 返回 OOM，不出现「窗口行静默 -1」降级；② `MergeFilledCachedBlocks` 的「dst 已有 SWA」分支在开关开时走 `AcquireSWABlock`（`IncrementHitCount` 0 次、非 content-fixed 块不进 LFU 列表）；③ `DropUnbackedSwaBlocks` 在开关开时 early-return，绑定不被改动

### F. 灰度回滚

- 单开关回滚：`enable_swa_encoder_replay: false`（默认值）+ 重启 serving；启动校验失败等价关闭
- Phase 1（校验）与 Phase 2（槽位过滤）都在开关内，关闭后 V4.1 走现网 SWA 对齐截断，无需回退代码
- e2e 三档各自独立 yaml，回滚只切 yaml 文件；不影响 V4 线上配置（同一键，但 V4 分支代码未改动）

### G. 风险待办【必填】

- ~~**[决策点 D1] replay 窗口自身的 SWA 槽位**~~ → **已定：按 SGLang 实现（Phase 2b）**。V4 分支「窗口行全 -1」与 SGLang 不等价（SGLang 把窗口 KV 写进请求局部窗口），而 V4.1 的 late layers 21..39 无 compressor/indexer、注意力只吃 SWA 窗口 → 边界后首批 token 窗口近乎全空；修复路径不碰 `SWACacheManager` 键控、不改模型侧，复杂度仍 L，故按 SGLang 落地。用户裁据：本单不确定项一律以 SGLang 为准。
- **共享绑定的纪律（本单最大新增风险）**：尾块是树上 shareable 节点，绑定后只能走引用计数（`SetReclaimable`）；任何 `FreeSWABlock` 路径命中它都会把别人还在用的内存归还分配器 —— 需逐一核对 `TruncateRequestBlocks` 非 shareable 分支（不覆盖 shareable 块）、merge 的 src 分支（src 是新块）、`DropUnbackedSwaBlocks`（本单开关内 early-return）、`EvictOneSWABlock`（只动 reclaimable 块）。
- **非 content-fixed 块不得混进 LFU 列表**：`ReuseSWABlock → IncrementHitCount` 会把 reclaimable 块插入 content-fixed 的 LFU 列表；而本绑定永不 content-fixed，之后 `AcquireSWABlock` 只清 `reclaimable_non_content_fixed_`，清不掉该表项 → 该块可能被 `EvictOneSWABlock` 强放（`FreeSWABlock` 对仍有持有者的块只警告后强放）。故 merge 路径在开关开时必须改用 `AcquireSWABlock`（T11b② 覆盖）。
- 绑定失败**不得**静默退化成「窗口行 -1」：必须让该请求失败（或显式回退现网 SWA 对齐），否则无声重现 V4 的弱化语义（T11b① 覆盖）。
- **已接受的近似偏差**：同一尾块 X 会被「X 的创建者」（floor = X 起点 − 一个块）与「replay 请求」（floor = X 起点）先后写入，后写覆盖先写（replay 的近似覆盖创建者的较准值）；同前缀并发写入值相同（floor 相同）故撕裂无害；merge 采纳以最后写入者为准。不改变「窗口自 replay 起点起有效」的语义，但需在 review 与 e2e 中作为已知项说明。
- 内存：同前缀并发请求**共享**同一尾块，不随并发线性增长；但即使窗口不再读取该块，它也会作为 reclaimable 块留在池中直到被驱逐/换新，需在 e2e 观察 `swa_device_allocator` 余量。
- `FinalizeSwaEncoderReplayConfig` 签名变化虽只有 1 个调用点，但 `schedule_config_parser_test.cpp` 里存在直接构造 parser 的夹具；加参数后须确认 V4 既有用例不受影响（新增分支仅在 `dsv41_attn != nullptr` 生效）。
- `FORCE_NON_CONTIGUOUS_SWA=1` 环境变量（`schedule_config_parser.cpp:354`）会强制打开非连续 SWA；校验放在 `UpdateModelConfig`（:1419 之后）才能覆盖该路径 —— go 阶段不要提前到 `ParseScheduleConfig`。
- DSpark draft 的 `fa_cached` 清零**依赖 snapshot 的 `is_decode`**（`schedule_output.h:108`），不能假设：go 阶段必须用日志或单测查实 draft forward 的 `fa_cached` 实参；若走 prefill 快照，必须显式清零（Phase 4）。
- ratio-2 的 ring 状态跨 chunk 正确性：首段带 `fa_cached` 的 prefill 之后，第二 chunk / decode 的配对依赖首段 parking 的最后 `ring_size` 行；新增 GPU 用例（`compressor_v41_test`）验证「首段 replay + 后续 chunk」的输出与「无 replay 的同序列」在容差内一致。
- `raw_out_loc == -1` 的读侧语义：需确认 V4.1 的 sparse MLA / MQA kernel 不会把 -1 当合法槽位地址（V4 已依赖该语义，V4.1 需在 GPU 单测或 e2e 中确认，不允许只靠代码阅读下结论）。
- 多模态请求（MR !2091 的 `pad_value` 替换）与 replay 起点的交互未验证；本轮不做专项验收，但 e2e 若顺带覆盖到需记录现象。

### Env 执行环境提示【必填】

- 本次改动能否在编码环境内做语法/类型级自检？**能**。`ResolveV41StoreLoc` / `V41SwaPoolTokenPos` 是纯 host 函数；`prefix_cache_manager_test` 走 mock 块分配器（尾块绑定的 Allocate/Acquire、幂等、merge/drop 纪律、结束回收都可在 CPU 侧断言），`schedule_config_parser_test` / `infer_request_test` 亦为 CPU 侧。
- 是否涉及需要容器内才能验证的行为？**是**。`compressor_v41_test`（真实 C1/C2 kernel + 设备张量）、真实 SWA 块分配器下的窗口行写入与读回、以及 `scripts/e2e/dsv41_encoder_replay/` 四卡 serving（含窗口重建的输出对比）。
- 建议的验证范围（增量单测目标）：`prefix_cache_manager_test`（新增 T11/T11b replay 窗口绑定用例，另回归 T01–T03）、`deepseek_v41_compressor_builder_test`（新）、`deepseek_v41_mqa_builder_test`（新）、`schedule_config_parser_test`、`infer_request_test`、`executor_infer_request_test`、`global_cache_fetcher_test`、`global_cache_put_worker_test`、`compressor_v41_test`（GPU）
- 是否预判需要集成测试：**是**（需人工触发 + 人工判定输出可读性）。自动化程度：脚本可自动跑完三档并生成 `hit_report.md`（命中数/日志断言自动判定），但「输出是否可接受」需人工确认。
