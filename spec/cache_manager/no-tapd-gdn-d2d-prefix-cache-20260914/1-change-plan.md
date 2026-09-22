# 1-change-plan：GDN D2D 状态快照接入 prefix cache

> **反写说明**：本 plan 由 group 工作区 WIP 回溯映射（`refact/qwen35-forward`；该分支内容已于 9/8 被 squash 合入 master，MR !2025，本文件描述 **09-14 rebase 到新 master 后**的提交集：22 文件 +536/−26），§B 的改动点即**已落地代码**，供 `ai-review` 核对覆盖度与后续接力使用。

### A. 问题分析与方案总述【必填】

**问题分析（代码层面）**：

1. **GDN state 无法按块拼前缀**：FA 的前缀缓存靠「块 token 对齐 + 块内 KV 可独立寻址」成立；GDN 的 conv/recurrent state 是逐 token 递推的累积量，且 kernel 按 64-token chunk 物化 state（`kGdnChunkSize = 64`）。要给 PC 用，必须有「64 边界上的 state 快照」这一物。
2. **快照宿主没有现成容器**：`GdnBlockLayout` 描述的是**整池**（MTP 下 `GetBlockCacheSize()` = `L × num_slots × (conv + V×rec)`），不能当"单版本快照块"注册；而 SWA 块池那套（前缀树绑定 + 引用计数 + LFU 驱逐 + content-fixed 章）恰好是快照生命周期需要的全部机制。
3. **谁执行拷贝**：模型侧（builder）才知道 `prefix_cache` 树给出的槽绑定与 skip 位置，而 kernel 不能改（硬约束）⇒ 拷贝必须是 host 侧构造任务表、模型 prologue/epilogue 机械执行。
4. **清零契约与快照互斥**：原实现对 GDN prefill 恒清零（注释「不接 mamba prefix cache」）；接上快照后必须改成 `skip==0` 才清，否则命中恢复的 state 立刻被抹掉。
5. **MTP 与主 forward 共用 builder**：草稿步请求是照抄主请求构造的（`kv_cached=0`），builder 若无法区分就会走 fresh prefill 分支清零主请求的 conv 行。
6. **盖章判据要能表达「快照已就绪」**：SWA 的 content-fixed 章是「该块内容可用」的唯一凭据（`6.2` §4），而 GDN 一轮 prefill 只在末块发布快照，且 MTP 下提交长度会跨过块边界。

**方案总体思路**：

- **几何**：新增 `GdnSnapshotLayout`（"SWA-cache" 布局名）描述单版本快照块 —— 每 GDN 层 `[conv 行 | 单行 rec]`，内部复用 `GdnBlockLayout` 作为几何单源；只在 GDN 分支注册，非 GDN 的 dsv4 沿用原 `DeepSeekV4SwaWithTailCacheLayout`。
- **宿主**：快照池直接复用 SWA 块池（`swa_block_num_ratio` 建池、已有的分配/绑定/驱逐机制全接）。
- **执行**：host 侧（builder）填 `snapshot_restore_tasks` / `snapshot_publish_tasks`，模型 `LayerForward` 的 prologue/epilogue 调 `InvokeGdnSnapshotTasks` 逐层 D2D；kernel 恒见单 working 槽。
- **触发点**：prefill 发布末态、decode 每 64 边界发布；prefill 被调度侧截断到 64 边界以保证边界处一定物化过 state。
- **为什么选它**：① 不改 kernel 是硬约束，唯一可行路径；② 复用 SWA 池等于白拿「跨请求共享 / LFU 驱逐 / global cache 兼容 / 与 FA 块绑定」四件事；③ 备选「让 kernel 直接读写快照槽」被硬约束否掉，备选「给快照单独建池」要重写一套生命周期管理，收益不抵。

### B. 代码定位【必填】

> 代码已在树中；以下为 as-built 改动地图（文件 — 改动点 — 函数/接口）。按落地顺序分 Phase。

**Phase A：快照池几何与池创建**

- `csrc/cache_manager/cache_layout/gdn_block_layout.h` — 新增 `GdnSnapshotLayout`：`Initialize()` 内持 `GdnBlockLayout gdn_` 作几何单源；`GetBlockCacheSize()/SnapshotBlockBytes()` = `NumLayers() × (ConvSlotBytes() + RecSlotBytes())`；D2D 寻址 API `LayerStride()/ConvLayerOffset(l)/RecLayerOffset(l)`
- `csrc/cache_manager/cache_layout/mamba_cache_layout.h` — GDN 分支内追加 `RegisterBlockCacheLayout("SWA-cache", std::make_shared<GdnSnapshotLayout>(...))`（dsv4 用的是同名布局 `DeepSeekV4SwaWithTailCacheLayout`，两侧互斥）
- `csrc/configure/schedule_config_parser.cpp` —
  - `ParseScheduleConfig()`：`model_config.gdn != nullptr` ⇒ `block_token_num = 64`（FA 块 = 快照块）
  - KDA 的 PC 静默关闭分支已删除（09-16 review 决定放开）：`enable_prefix_caching` 对 KDA 同样生效
  - `UpdateModelConfig()`：`gdn != nullptr` ⇒ `sliding_window_size = 1`（无窗口语义，退化为"最右 1 个块 valid"= 最右有效快照）
- `csrc/engine/inference_engine.cpp` / `csrc/executor/inference_executor.cpp` — `Initialize()` 建 SWA 分配器的判据统一读 `CacheManagerConfig::sliding_window_size`（parser 已归一化：dsv4=滑窗值、GDN=1；engine 侧另加 `swa_block_size > 0` 防御）
- `csrc/executor/inference_executor.cpp` — 建/注册 SWA allocator manager 的判据加 `|| base_cfg->use_linear_attn`（manager 是模型侧拿 swa 绑定与 base 的入口，缺了会静默丢）
- `csrc/ipc/functions/create_block_manager.cpp` — mamba allocator manager 的 `Initialize` 加**同实例守卫**（GDN 下 mamba/swa 指向同一实例时，重复 Initialize 会覆盖 `allocator_groups_` 泄漏）

**Phase B：任务表构建与执行**

- `csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta.h` —
  - `Qwen35SharedAttentionMeta::GdnSnapshotTask {working_slot, swa_mem_id, src_row}`
  - 新增两张表 `snapshot_restore_tasks` / `snapshot_publish_tasks` + `snapshot_layout` + `swa_snapshot_base`
  - `InvokeGdnSnapshotTasks(shared, tasks, restore, stream)`：非 MTP 走「槽 layer 连续段 ↔ 快照层段」整段 memcpy；MTP 走「行/列错位」语义（发布取 `src_row` 行、conv 取列 `[src_row, src_row+KW-2]` 左移；恢复反之），MTP 布局按「层基址 + 层内偏移」现算（不能用 `SlotStride()`）
- `csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta_builder.cpp` —
  - `Qwen35FlashAttentionMetaBuilder::Build()`：`config_.run_mode == kNextN` 整体早退（paged 侧不 gate）
  - 匿名空间新增 `LookupSwaMemId(req, fa_block)`（查 `swa_kv_cache_block_idx_offsets` / `swa_kv_cache_blocks`）与 `FillGdnSnapshotTasks(shared, req, slot, end_state_pos, mtp_decode_rows)`（恢复 = `gdn_restore_pending && skip>0`；发布 = `pos % 64 == 0`）
  - `PrepareGdnPrefillMeta()`：清零契约改为 `needs_clear = (skip == 0)`；每请求调 `FillGdnSnapshotTasks(..., end_state_pos = skip + GetInputIdsLength(), mtp_decode_rows = 0)`
  - `Qwen35PagedAttentionMetaBuilder::PrepareGdnDecodeMeta()`：每请求调 `FillGdnSnapshotTasks(..., mtp_decode_rows = (StateVersions()>1 ? GetInputIdsLength() : 0))`
- `csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta_creator.cpp` —
  - `InitGdnStatePool()`：`IsBlockCacheTypeExist("SWA-cache")` ⇒ 取 `snapshot_layout`（无则保持 null = 特性关）
  - `BuildAttentionMetas()`：每步清空两张任务表（每步重建）
- `csrc/models/qwen3_5/qwen3_5_model.cpp` / `csrc/models/qwen3_5_moe/qwen3_5_moe_model.cpp` — `LayerForward()` 首尾加 prologue（restore）/ epilogue（publish），空表 no-op，走 `GetPrimaryComputeStream()`

**Phase C：prefix cache 生命周期与判据**

- `csrc/cache_manager/prefix_cache_manager.h` — `AppendFilledCachedBlock(..., bool& block_merged, size_t last_valid_block)` 签名扩展；新增成员 `use_linear_attn_`
- `csrc/cache_manager/prefix_cache_manager.cpp` —
  - 构造函数读 `Environment` 的 `BaseModelConfig` 定 `use_linear_attn_`
  - `AppendFilledCachedBlock()`：merge 时 dst 无 SWA 绑定的分支在 GDN 下改为「释放 src 快照、dst 保持无 SWA」（不做 Transfer+fixed），且该释放同样受 `defer_merged_block_recycle` 门控（**rebase 适配**：master 新增该参数，语义为「本步可能仍被缓存的 ForwardRequest 引用 ⇒ 不在本函数回收，交 `RecycleDeferredBlocks` 延迟释放」；master 自己的 `dst_mem_id>=0` 分支即此写法，GDN 分支对齐之）；盖章改为 `snapshot_ready = (last_valid_block == SIZE_MAX || block_index == last_valid_block)`
  - `UpdateRequestTokens()`：GDN 下传入 `last_valid_block = filled_block_num - 1`（`linear_attn_snapshot` 判据 = `use_linear_attn_ && swa_cache_manager_ != nullptr`），非 GDN 传 `SIZE_MAX`（恒盖，原语义）

**Phase D：调度侧 64 边界截断**

- `csrc/batch_scheduler/strategy/continuous_batching.{h,cpp}` — 新增 `gdn_boundary_truncation_`（ctor 内由 `base_cfg->gdn != nullptr && cache_manager_config.enable_prefix_caching` 决定）；`ProcessWaitingQueue()` 在 split-fuse 调整前插入截断：`seq_token_num % 64 != 0 && seq_token_num >= 64` 且 `boundary >= shared_token_num + 1` 时把本步截到 `boundary`，同步改 `planning_workload.prefill_token_num` 并置 `is_last_prefill_step = false`

**Phase E：run_mode 透传与恢复 latch**

- `csrc/runtime/speculative/mtp/mtp_decoder.cpp` — `ExecuteForward()` 里 `UpdateBeforeForward(..., RunMode::kMain, ...)` 改为 `RunMode::kNextN`（如实传，不再谎报）
- `csrc/models/base/model_input.cpp` — `ParseFromRequests()` 把本步 `run_mode` 写进 `builder_config_->run_mode`（builder 据此区分主 forward 与草稿步）
- `csrc/runtime/executor_infer_request.h` — 新增 `gdn_restore_attempted`（每对象一次性 latch；recompute 换对象 ⇒ 重新置 false）
- `csrc/runtime/forward_request.h` — 新增 `gdn_restore_pending`
- `csrc/runtime/executor_infer_request.{h,cpp}` — `GetForwardRequest()` 的 per-step 动态字段块内：`forward_request_->gdn_restore_pending = !gdn_restore_attempted; gdn_restore_attempted = true;`（**rebase 适配**：master 的 !1841 删除了原先承载该逻辑的 `ModelBuilder::BuildForwardRequestFromInferRequest`，改为「每请求缓存一份 ForwardRequest + `GetForwardRequest` 原地刷新」；故 `model_builder.cpp` 取 master 侧、这两行搬入本处。`GetForwardRequest` 生产路径唯一调用方 = `ModelBuilder::BuildForwardRequests`，每请求每步一次 ⇒ 语义与原实现等价）

**Phase F：测试**

- `csrc/models/qwen3_5/qwen3_5_test.cpp` — 新增 `Qwen35GdnSnapshotTaskTest.PublishRestoreBothLayouts`（+137 行；手工几何 + 图案化全池，publish/restore 逐段对拍，`#ifdef ENABLE_CUDA`）
- `csrc/cache_manager/prefix_cache_manager_test.cpp` — 新增 `PrefixCacheManagerGdnTest.CrossingBoundaryStampsLastFilledBlock`（+56 行；注入 `BaseModelConfig{use_linear_attn=true}` → 建 manager → 提交长度跨块边界 → 验最末新满块被盖章 **且非末块未被盖章**）。注：注入的是 `BaseModelConfig` 而非 `Qwen35Config`——manager 只消费 `use_linear_attn` 一个字段，用模型专属 config 既引入 cache_manager→models 反向依赖、又不会真的置位该字段（`use_linear_attn` 仅由 `qwen3_5_config_parser.cpp:161` 设置）

### C. 调用链影响【必填】

- `PrefixCacheManager::AppendFilledCachedBlock`（私有，新增参数）— 调用方：`PrefixCacheManager::UpdateRequestTokens`（同文件，唯一生产调用方）；测试直接调用
- `CacheManagerInterface::UpdateRequestTokens`（**签名未变**）— 调用方：`csrc/batch_scheduler/strategy/continuous_batching.cpp:495`、`csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp:166`、`csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.cpp:690`（均无需改动）
- `InvokeGdnSnapshotTasks`（新增）— 调用方：`Qwen35Model::LayerForward`、`Qwen35MoeModel::LayerForward`
- `FillGdnSnapshotTasks`（新增，匿名空间）— 调用方：`Qwen35FlashAttentionMetaBuilder::PrepareGdnPrefillMeta`、`Qwen35PagedAttentionMetaBuilder::PrepareGdnDecodeMeta`
- `ForwardRequest::gdn_restore_pending`（新增字段）— 生产者：`ExecutorInferRequest::GetForwardRequest`；消费者：`FillGdnSnapshotTasks`
- `ExecutorInferRequest::gdn_restore_attempted`（新增字段）— latch 真源，生命周期与请求对象绑定
- `ModelInput::ParseFromRequests` → `builder_config_->run_mode`（新增写入）— 消费者：`Qwen35FlashAttentionMetaBuilder::Build`（`config_.run_mode == kNextN` 早退）
- `"SWA-cache"` 布局（GDN 下换了实现类）— 消费方：`ScheduleConfigParser::InitializeKVCacheConfigs`（取 `swa_device_allocator_config.block_size`）、`Qwen35SharedAttentionMeta::InitGdnStatePool`（取 `snapshot_layout`）、`InferenceEngine::Initialize`（建组判据）
- `sliding_window_size`（GDN 被置 1）— 消费方：`SWACacheManager` 的窗口判定与 `PrefixCacheManager` 的 swa window/滑出列表
- `block_token_num = 64`（GDN 强制）— 消费方：调度 prefill 步长、FA 块粒度、前缀树块编号（`pos/64-1` 的槽绑定语义）

### D. 数据兼容【真实无变更时整节删除】

- **配置语义变更（无迁移，但需知会）**：
  - GDN 模型：yaml 中显式配置的 `block_token_num` 会被**强制覆盖为 64**（`KLLM_LOG_INFO` 有日志；FA 块即快照块，配别的值无意义）
  - GDN 模型：`sliding_window_size` 被覆盖为 `1`（GDN 下 SWA 块无窗口语义，最右 1 块 valid = 最右有效快照）
  - GDN 模型：`enable_prefix_caching` 不再被静默关闭（旧行为是警告并强制置 false）；KDA 同样不再静默关闭（无 state 快照，命中只复用 KV）
- **无持久化数据格式变更**：快照是显存内池，不落盘、不跨进程；PD 分离 / global cache 的 key 空间不变

### E. 测试要点【必填】

> 与 `0-clarification.md` §G 逐条对应；T01/T02/T03/T04/T05/T06 已在本轮实测通过。

- **T01 → 单测** `Qwen35GdnSnapshotTaskTest.PublishRestoreBothLayouts`：非 MTP 与 MTP 两套几何下 publish/restore 逐段对拍（非 MTP 整段相等；MTP rec 取 `src_row` 行、conv 列 `[src_row, src_row+KW-2]` 左移，restore 回行 0 / 列 0 起）
- **T02 → 单测** `PrefixCacheManagerGdnTest.CrossingBoundaryStampsLastFilledBlock`：提交长度跨过第 4 块末端（`4*block_token_num + 1`）时，最末新满块必须被盖 content-fixed 章
- **T03 → 单测回归**（实测全绿）：`cache_manager` 108 / `cache_layout` 68 / `continuous_batching` 16 / `schedule_config_parser` 86 / `qwen3_5` 6（含真 GDN + MTP 前向）；`model_input` 9 例为环境性失败（缺 `/model/llama-hf/7B` fixture，与本次改动无关）
- **T04 → 受控单发逐字节**（实测）：35B MTP-on vs MTP-off，16/16 token 逐字节一致
- **T05 → e2e 220（35B PC-on, conc 8）**（实测）：exact 35/220、lev 0.2963、rouge 0.6682 —— 优于此前 PC-on 的 31/0.3038/0.6631，与 MTP-off 参照（35）持平
- **T06 → e2e 220（27B PC-on）**（实测）：exact 51/220、lev 0.2292、rouge 0.7402（27B 历史最好）
- **T07 → 待补**：长 prompt 多 chunk 命中路径的 e2e 固化（会话内已验证冷热输出逐字节一致）
- **T08 → 待补**：dsv4 MTP 冒烟（`kNextN` 通道接上后其 C4 indexer / mqa `noncausal` gate 首次生效）
- **覆盖率**（单测口径，实测，**rebase 前口径**）：119/168 = **70.8%** ✓；未覆盖的 15 行为服务运行路径（engine 3 / executor 1 / create_block_manager 2 / model_builder 2 / mtp_decoder 1 / MoE 6），e2e 的 `.gcda` 未落盘

### F. 灰度回滚【真实无变更时整节删除】

- **Phase A~C（快照池 + 任务表 + 盖章）**：运行时开关 = `setting.cache_manager.enable_prefix_caching`；置 false ⇒ 任务表恒空、`InvokeGdnSnapshotTasks` no-op ⇒ 等价接入前（唯一残留是快照池仍按 ratio 建，见 §G）
- **Phase D（prefill 截断）**：开关同上（`gdn_boundary_truncation_` 由 `gdn != nullptr && enable_prefix_caching` 决定），PC 关即不截断，调度行为回到原样
- **Phase E（run_mode / latch）**：无独立开关，回滚 = 随本次 WIP 整体 revert；`kNextN` 透传本身是「如实传参」，对非 GDN 模型无害（MoE/其它模型的 builder 不读 `run_mode`）
- **整体**：WIP 未提交，放弃改动 = stash / checkout 回 HEAD

### G. 风险待办【必填，可为空】

- **快照池在 PC 关时仍建**：`"SWA-cache"` 布局随 GDN 模型注册即建池（engine 判据含 `use_linear_attn`），与 PC 开关无关 ⇒ PC 关时仍有按 `swa_block_num_ratio` 计的显存开销；是否要按 PC 门控待用户拍板（见 clarification §K）
- **槽池顶格 abort**：工作槽池 = `max_batch_size × max_pp_batch_num`，16 并发零余量时 `CompressorSlotResource: free_slot pool exhausted` 直接 abort 整服务（已知、非本次引入）—— 压测必须留余量
- **盖章判据的回归面**：本 WIP 内出现过 `<=` 版本（给无快照块盖章 ⇒ 假命中），已修回等值语义并由 T02 锁定；任何后续改判据必须同步 T02
- **MTP>1 未验证**：GDN 已知只支持 `mtp_step_num=1`（5 处硬编码），本次未扩展；填 mtp>1 无 guard 会静默 OOM + cubin 崩
- **长 prompt 多 chunk 命中无回归守护（T07）**、**dsv4 MTP 冒烟缺失（T08）**
- **跨后端可移植性（已知，暂留）**：`continuous_batching.cpp` 为取 `kGdnChunkSize` 引入了 `kernels/nvidia/gdn_kernel_wrapper.h`，而该头无条件 `#include <cuda_runtime.h>` ⇒ 无 CUDA 头的构建（Kunlun/NPU 镜像）可能编不过；本轮已在 NVIDIA 环境验证通过，**未在 Kunlun 环境验证**。缓解方向：把该常量挪到中立头，或直接用 `cache_manager_config.block_token_num`（parser 已保证 GDN 下 = 64）
- **恢复路径的隐式不变量**：`FillGdnSnapshotTasks` 用 `skip / kGdnChunkSize - 1` 定位快照槽 —— 若 `0 < skip < 64` 会 size_t 下溢（查不到槽）而 `needs_clear` 又为 0 ⇒ 不清零且不恢复、从脏 slot 续算。当前由「block_token_num=64 + 命中按整块 + prefill 截断保证续块落 64 边界」保证 skip 恒为 64 倍数；建议后续补一条断言把不变量显式化
- **流程侧**：master 无 qwen3_5 支持，本 WIP 若 stash + rebase，解冲突时必须保住 qwen3_5 分支内容（否则 ABI 混血 / 功能丢失）

### Env 执行环境提示【必填】

- **编码环境能否做语法/类型级自检**：**能**。本轮已实跑：`make -j128` 编译通过（含 `WITH_TESTING=ON` 与干净重编 `WITH_TESTING=OFF` 出非插桩 `.so`）、6 个 target 单测全绿、覆盖率 70.8%（单测口径）
- **是否需要容器才能验证的行为**：需要 GPU 环境（本机即为 GPU 环境，已完成）。① 真 GDN + MTP 前向的单测用例在 GPU 上跑通；② e2e 起服务 + 220 bench 已跑；③ **dsv4 侧 MTP 冒烟需要 dsv4 模型环境**（本机未跑）
- **建议的验证范围（增量单测目标）**：`qwen3_5_test`（新增 D2D 用例）、`prefix_cache_manager_test`（新增 GDN 盖章用例）、回归 `cache_manager` / `cache_layout` / `continuous_batching` / `schedule_config_parser`
- **是否预判需要集成测试**：**是** —— 需要真起服务跑 220 bench（PC-on 与 noPC 各一组）才能覆盖调度截断 + 快照命中 + MTP 的端到端交互；自动化程度：**需人工触发**（起服务 + bench 脚本），结果判定可自动（exact/lev/rouge 对比参照档）

---

## H. 09-17 收尾：快照路径激活修复 + kernel 落地（as-built）

### H.1 关键发现：快照搬运此前**从未执行**（与本需求实现无关的接线缺陷）

- **现象**：kernel 化后 220 "无回归"，但插桩显示每次调用都在第一行 return（`shared.swa_snapshot_base == nullptr`，
  1268 次调用全部如此）⇒ 新 kernel 与旧 host memcpy **都是 no-op**，等价于该功能一直没上线。
- **根因**：executor 判"是否建 SWA 块分配管理器"（`InferenceExecutor::Initialize`）比布局注册早 9 秒：
  `CacheLayoutFactory::CreateModelCacheLayout` 只建**布局空壳**（flags 构造仅注册 `kv-cache` + 空 `mamba-state`），
  真注册在模型加载期的 `ResetPipelineConfig` IPC；判定读的正是这一刻还没填的派生值
  `swa_device_allocator_config.block_size` ⇒ 恒 0 ⇒ 管理器不建。随后引擎下发 SWA 组配置时
  `create_block_manager.cpp` 的 `if (swa_block_allocator_manager_ && ...)` 为假 ⇒ **静默丢弃**。
  ⇒ `ForwardRequest::swa_block_base_addr` 恒 null ⇒ `shared.swa_snapshot_base` 恒 null。
- **影响面**：所有注册 "SWA-cache" 的模型（GDN 与 DSv4 同经该工厂），非 GDN 独有。
- **修复（3 文件，判定条件一字未改）**：幂等 `EnsureSwaBlockAllocatorManager()`，`Initialize()` 保留一次 +
  `LoadWeights()` 末尾补一次（引擎 `LoadModel()` 会 `Wait()` 到各 executor 权重加载完，之后才建组下发 ⇒
  必然早于）；`create_block_manager.cpp` 把静默丢弃改成 `KLLM_LOG_ERROR`。
- **证据**：executor 日志出现 `create SWA block allocator manager, sliding_window=1`（修复前无此行）；
  插桩显示 `publish tasks=1 base=0x438ea3000 mode=mtp` ×6、`restore tasks=1 base=…` ×2 ⇒ 搬运真正执行。

### H.2 kernel 落地形态（reviewer 意见的落地）

- 新文件 `csrc/layers/nvidia/gdn_snapshot.{h,cu}`，与 `dsv4_tail_copy` **同形态**：纯 POD
  `GdnSnapshotCopyParams` + device 索引表 + `cudaStream_t`，**不依赖模型类型**（`layers/` 不再反向引 `models/`）。
- 触发点从模型 prologue/epilogue 下移到 GDN module：首个 GDN 层 restore、末个 GDN 层 publish，每步 2 次 launch
  （MTP 下原为 ~48×任务数 次 host D2D dispatch）。
- 任务表仍由 builder 每步填（`FillGdnSnapshotTasks`），H2D 归调用方（常驻 device buffer）。
- 两个 kernel 按 `state_versions` 分派：非 MTP 走 slot-major 整段连续拷（几何同构，`layer_stride` 两侧通用）；
  MTP 走 rec 整行 + conv 的 KW-1 列（发布时源列左移）。验证期逃生门 `KLLM_GDN_SNAPSHOT_LEGACY` 已删
  （A/B 已完成），非 16B 对齐改为硬 `KLLM_CHECK`。
- 顺带修正：`CUDA_CHECK_LAST_ERROR(cudaGetLastError())` 属误用（宏先执行实参、错误已被吃掉 ⇒ 检查永不触发），
  改 `CUDA_CHECK(cudaGetLastError())`。

### H.3 本轮验证数据（4×L40，27B / attn_tp=2 / mtp_step_num=1 / PC on）

| 项 | 判据 | 结果 |
|---|---|---|
| 激活 | executor 日志 + 无静默丢弃 ERROR | ✓ |
| 搬运真执行 | 插桩 launch 计数（base 非空） | ✓ 6 publish + 2 restore |
| 恢复保真 | 3 条长 prompt 冷/热逐字节同（命中 6656 token） | ✓ |
| **kernel == host 版** | 40 题 greedy + 3 条长 prompt×冷热，逐字节对拍 `KLLM_GDN_SNAPSHOT_LEGACY=1` | ✓ 40/40 + 6/6 |
| 回归 | 220（27B PC-on MTP1 conc16） | 53 / 0.2269 / 0.7430（与修复前同；中途一次 46/0.2305 系 run-to-run 噪声，**该 bench 噪声带 ±7 exact**） |
| 格式 | clang-format 逐行核对改动行 | ✓ 0 命中 |

### H.4 新增/修订的遗留

- **global-cache 的 SWA 接线仍在早期**（`swa_block_byte_size` / `GlobalCachePutWorker::SetSwaConfig` /
  query-callable deps 在 `InferenceExecutor::Initialize` 里 `if (swa_block_allocator_manager_)` 之下）⇒
  配 connector 的部署仍拿不到 SWA staging；要修需把该块挪到 `LoadWeights` 之后（本机未配 connector，未触发）。
- **host 版 `InvokeGdnSnapshotTasks` 已无生产调用者**，只剩 `qwen3_5_test.cpp` 在测它 ⇒ 单测与生产路径脱节；
  建议改为指向 kernel 入口（`csrc/layers/nvidia/*test.cpp` 由 `layers` 的 GLOB 自动收编）。
- `docs/` 与 `qwen35/` 被加入 `.gitignore`（本地工作习惯所致，但 `docs/` 下有 15 个已跟踪文件会被整体隐藏，
  新文档需 `git add -f`）—— 是否保留待用户确认。
- 提交口径：本轮连同修复 + kernel 合并为**单个 bug fix commit**（用户口径）。

## I. 09-18 收尾：rebase 上游 master + 两处修复（as-built）

分支 rebase 到上游 master `40a089df`（含 `!1940 KimiK2.6+Eagle3`、`!2056 BatchShared 采样 gather`），冲突 9 处：
命名撞车（`FullLayerNum`/`GetLayerNumPerBlock`、`full_layer_num`/`layer_num_per_block`）一律**取上游命名、保本需求语义**；
prefix cache 关闭判据合并；测试纯追加两边都留。

### I.1 合并失误（本需求引入，已修）：`GetLayerNumPerBlock()` 语义被改坏 ⇒ FA 越界崩溃

- **现象**：rebase 后 `qwen3_5 dense 前向`与 35B 服务**在压测中崩溃**：dmesg `Xid 13 Out Of Range Address`，
  栈顶 `FlashAttentionLayer::ForwardT → AttenVarlen`；220 的 CSV 全是 `RemoteDisconnected`。
- **根因**：解冲突时把 MHA/MLA 的 `GetLayerNumPerBlock()` 从上游的 `size()`（层列表长度）改成
  `count_if(cache_size > 0)`（占块平面数）。该值在上游被当**层数**用：`ModelInput` 建逐层 KV 偏移表的循环上界
  （`model_input.cpp:134`）、`attention_meta_builder.cpp:28/160`、`attention_meta_creator.cpp:17` 等。
  混合 GDN 模型里无 KV 槽的层 `cache_size == 0` ⇒ 数出来偏小 ⇒ 偏移表/meta 截断 ⇒ FA 读垃圾偏移。
- **修复**：`GetLayerNumPerBlock()` 恢复上游 `size()` 语义；本需求的"占块平面数"拆成独立
  `FullLayerNum()` / `attn_backend_config.full_layer_num`，**只**给 ATB 扁平块号步长用
  （`ExecutorInferRequest::AppendFlatKVCacheBlkIds`，SMHA 分支；MLA 分支保持上游原样）。
- **证据**：崩溃复现用例 `Qwen35DenseTest.ForwardTest` 修复前 dump core（`exit 134`）→ 修复后 **PASS**；
  全量 `qwen3_5_test` **8 过 / 1 跳过**（FP8 需 SM90）。

### I.2 短续块 conv 状态写回（reviewer 提出，已修）

- **现象面**：prompt 长度 `%64 ∈ {1,2}`（prefill 被截成 `64+1~2`）以及"命中 64-token 前缀后只剩 1~2 个 token"的续块。
- **根因**：`fused_conv_post_c1.py::_write_seq_state` 写回 pool 时只从**当前段**输入取最后 `KW-1` 列，
  段内不足就补 0 ⇒ 抹掉续块需要的更早历史列 ⇒ 下一个 token 的 conv 少一个 tap，recurrent state 随之污染。
  该路径此前不开 prefix cache 时不会被触发（截断需 `linear_attn_snapshot_enabled`），故 220 上未暴露。
- **修复**：本段不足 `SL=KW-1` 列时，缺的列取自**老池**的 `idx_c + len_s` 列（`has_init=0` 仍为 0）；
  读在 store 之前，读写列重叠无害。**不改 kernel 参数/ABI/constexpr**（cubin 名与 param 数不变）。
- **cubin 更新姿势**：`gen_gdn_cubins.py ensure` 按文件存在性判断 ⇒ 必须"**删旧 cubin + 重生成**"，
  且覆盖所有在用的 H/HV 档（否则测试档换新、生产档仍旧）。
- **单测**：`LayerTest.GatedDeltaNetShortContinuationKeepsConvState`（`gated_deltanet_layer_test.cpp`）：
  一次 66 token vs `64+2` 续块，对拍池内 conv 段并直接对照输入。
  验证方向双向：**修复前 kernel → FAIL**（`dim=0 col=0 got=0 want=3c00`，即最旧列被清零）；**修复后 → PASS**。

### I.3 本轮验证数据（4×L40，35B MoE / attn_tp=2 / mtp_step_num=1 / prefix cache 开 / conc 8）

| 项 | 结果 |
|---|---|
| 单测 | `cache_layout` 85/85；`schedule_config_parser` 97/97；`inflight_resource` 19/19；`qwen3_5` 8 过 / 1 跳过；新增短续块用例 过 |
| 220 e2e | **exact 32 / lev 0.3008 / rouge 0.6586 / fd0 102.4**；服务全程存活（220/220 跑完，`/models` 200） |
| 历史对照（同口径近 6 轮） | 31~32 / 0.304~0.308 / 0.655~0.662 ⇒ 本轮 exact 并列最高、fd0 最好，**无回归** |

### I.4 遗留

- `mtp_step_num > 1` 仍未验证（GDN 侧历史已知只支持 `=1`）。
- 崩溃用例与短续块用例均为 layer/model 级；跨 chunk 的端到端长 prompt 冷热逐字节对拍沿用 §H 结论，本轮未重跑。
