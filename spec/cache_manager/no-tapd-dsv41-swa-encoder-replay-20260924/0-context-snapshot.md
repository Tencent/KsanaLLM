## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5
- 关键结论数：18；待确认缺口数：1（其余 3 条已由 design 查实）
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 子域匹配：主 `cache_manager`，跨 `models` + `scheduler`
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — Prefix / Direct / SWA 三管理器；`need_swa_align=true` 时按有效 SWA 截断 FA 共享
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` — SWA 块 LFU / `SetSWABlockContentFixed`；DeepSeek-V4 把 SWA 与压缩器状态拆成独立块池
- `ai_docs/code_wiki/9.2. 全局缓存与LinUCB路由.md` — 全局 Get 以本地 prefix 为起点，SWA 有独立 key / `swa_aligned_hit_len`
- `ai_docs/code_wiki/1.2. 核心特性与架构特点.md` — Prefix / Direct / 内嵌 SWA 的选型

未检索到 encoder replay 相关的 ai_docs（仓库内 hit 均为 CUDA graph replay）；也没有 DeepSeek-V4.1 专属文档，V4.1 知识只存在于 `spec/` 与代码。

## B. 关键结论（供 go 编码遵守）
- V4 版 encoder replay 已合入（MR !2075 / `86af6e5c8`）：`enable_swa_encoder_replay` + `fa_cached_token_num` + `swa_block_persist`；V4.1 复用这套管道，不新造一套
- V4.1 侧差异点：`deepseek_v41_compressor_builder.cpp` 是 C1/C2 token 级 kernel（无 packed write_plan）；MQA 走 `MqaV41SharedAttentionMeta` 的 `swa_prefix_tail_block_indices`；late layers 21..39 只有 SWA
- `sliding_window_size` 从 `dsv4_attn->sliding_window` 写入 `cache_manager_config`，V4.1 同样生效；窗口长度不得写死 128
- `block_token_num` 对任何 `dsv4_attn != nullptr` 的模型被强制为 256（`schedule_config_parser.cpp:550`），故 `skip = align_down(FA−128, 256)` 天然为偶数，配对边界结构性成立
- `fa_cached_token_num` 管道已全链路存在（InferRequest → ForwardRequest → ExecutorInferRequest → `schedule_output` 序列化），且 `executor_infer_request.cpp:189` 已对 decode 步自动置 0
- 现网 SWA 入库靠 `SetSWABlockContentFixed` / `IsSWABlockValid`；开启后禁止走这条共享路径（`swa_block_persist` 全 0）
- 全局 `AlignHitBoundaryBySwa` 不得删除；开本功能时 fetcher / IPC / PutWorker 必须同开关分叉，避免半开关
- SGLang 参考：`enable_encoder_swa_bounded_replay`；replay 只重放缓存前缀末 128 token 且要求偶数边界；目标 SWA 变请求局部窗口（不进 host cache）；DSpark draft 保留分页 SWA
- `[design 补充]` V4.1 indexer K store 与 compressor store 共用 `c1_out_loc_tensor` / `c2_out_loc_tensor`（`sparse_mla_indexer.cpp:191-194`）→ 只过滤槽位一处即可同时保护主 KV 与 indexer K
- `[design 补充]` `out_loc = -1` 只跳 store：C1 `kNorm` 分支仍发布 pre-RoPE latent（`c1.cu:155-186`，index-source 层 wk 的来源），C2 的 pooling/parking 不读 out_loc（`c2.cu`）→ 不改 CUDA、不升 XL
- `[design 补充]` MQA floor 天然存在：`GetSwaPoolTokenPos` 以 `swa_block_idx_offsets[0]` 为基准越界返回 -1，而 encoder replay 下 SWA 只绑 `fa_unique_block_num` 的新块（`prefix_cache_manager.cpp:341` 跳过窗口收集）→ `[skip, fa_cached)` 的槽位全 -1（显式无效）
- `[design 补充]` V4.1 若同时开 `enable_non_contiguous_swa_mode` 会在 `PrepareMqaV41Flash` 的 `KLLM_CHECK_WITH_INFO` 上 abort；`FinalizeSwaEncoderReplayConfig()` 当前拿不到 `model_config`，必须先补参数再追加校验
- `[design 补充·rev3]` V4 分支的 replay 窗口 SWA 槽位全 -1，与 SGLang **不等价**：SGLang 的 replay 把窗口 KV 写进请求局部窗口，V4 分支在 encoder replay 下不收集 `swa_window_fa_block_idxs` 且 `GetAllocatableSWACache` 只覆盖新块 → `[skip, fa_cached)` 既不写也不读。V4.1 late layers 21..39 注意力只吃 SWA 窗口，故必须补 replay 窗口的 SWA 绑定（Phase 2b，复用 manager）
- `[design 补充·rev3]` `SWACacheManager::AllocateSWABlock` 对**仍被其他请求持有**的 FA 块直接返回 -1（"refusing to replace it"）→ 尾块绑定必须写成「`GetSWAMemoryBlockId >= 0` 则 `AcquireSWABlock` 共享，否则 `AllocateSWABlock`」，否则同前缀并发请求会走回滚分支返回 OOM
- `[design 补充·rev4]` 共享尾块的代价（已接受）：同一尾块会被「创建者」（floor = 尾块起点 − 一个块）与「replay 请求」（floor = 尾块起点）先后写入，后写覆盖先写；同前缀并发 floor 相同 → 写入值逐字节相同
- `[design 补充·rev4]` 非 content-fixed 块**不得**混进 LFU 列表：`ReuseSWABlock → IncrementHitCount` 会把 reclaimable 块插进 `reclaimable_content_fixed_lfu_`，而 `AcquireSWABlock` 只清 `reclaimable_non_content_fixed_` → 表项残留 → 可能被 `EvictOneSWABlock` 强放仍在使用的块。故 merge 的「dst 已有 SWA」分支在开关开时改用 `AcquireSWABlock`

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- ~~V4.1 C1/C2 kernel 对 `*_out_loc = -1` 的处理粒度~~ → `[design 查实]` 只跳过 store：C1 保留 latent 发布、C2 ring parking 不依赖 out_loc（`c1.cu` / `c2.cu`）
- ~~未写过的 SWA 行取值~~ → `[design 查实]` 不是「零页」而是显式 -1：SWA 槽位映射以首个被绑 SWA 的 FA 块为基准，低于该块的位置一律 -1（无脏数据风险）；V4 e2e 日志 `last_swa=0 / skip=768` 佐证
- ~~V4.1 `block_token_num` 与 FA 命中边界~~ → `[design 查实]` DSv4 系模型统一 256（偶数），skip 结构性为偶数；校验仍需兜住人为改配置
- `[design 新增]` DSpark draft forward 的 `fa_cached` 实参是否确为 0 —— 假设：draft 走 `schedule_output.h:108` 的 decode 快照（`is_decode=true`）→ 为 0 —— 影响：若走 prefill 快照，draft 的 compressor 写过滤会用错的 fa_cached（需显式清零）

## D. 供 review 核对的约束清单
- 关开关 / 校验失败不得改变 `need_swa_align=true` 现网截断
- 开开关时不得把近似 SWA `SetSWABlockContentFixed` 进 manager；`swa_block_persist` 全 0
- 开开关时全局不得 Query/Report/Put SWA，且不得用缺 SWA 把 FA 命中打成 0
- compressor 写过滤不得改变 state ring 的 ingest；`fa_cached` 只在首段 prefill 有效，后续 chunk / decode / draft 必须为 0
- `prefix_cache_len` 必须等于 skip / `kv_cached`，禁止写成 FA 命中长度
- `csrc/models/deepseek_v4/` 零改动；共享管道改动不得改变 V4 行为
- late layers 不裁窗口；`enable_decoder_swa_bounded_replay` 保持 fail-fast
- `[design 补充]` `positions` / `indices` 必须逐 token 全量上传（只有 store 槽位可置 -1），否则 kernel 行错位、parking 丢行
- `[design 补充]` 启动校验必须在 `enable_non_contiguous_swa_mode` / `FORCE_NON_CONTIGUOUS_SWA` 解析之后执行（`UpdateModelConfig` 内），否则环境变量可绕过
- `[design 补充·rev4]` 尾块绑定必须进 `swa_window_fa_block_ids` / `swa_window_block_idxs`（复用既有出参组装与 `SetReclaimable` 释放），并保持下标升序、前置在首位（floor 全靠 `offsets[0]`）；绑定需幂等标记，重复 `AllocateRequestBlocks` 不重复绑
- `[design 补充·rev4]` 绑定失败必须返回 OOM（禁止静默退化为「窗口行 -1」）；`DropUnbackedSwaBlocks` 在开关开时 early-return
