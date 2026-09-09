---
spec_version: "1"
spec_type: change
id: "1070131059137922380"
status: draft
subdomain: models
cross_subdomains: [cache_manager]
complexity: L
work_type: perf
---

> 复杂度声明：跨 models + cache_manager 两个子域（块分配器接口新增 `AppendBlockPtrs` 原语），并删除 `ModelBuilder` 公开方法与 `ForwardRequest::step` 字段（修改已有内部接口），按「子域数 + 接口变更」维度定为 L；23 个改动文件中过半为测试脚手架与消费侧机械适配，不据此升 XL。
>
> 本文档为**回溯补充**：代码已实现并提交（`5878d816` [perf] Build forward requests incrementally，2026-09-04），澄清素材取自该 commit 实际 diff；TAPD 单 1070131059137922380 由用户提供链接，本环境无 TAPD MCP 未拉取单据内容，建议事后补拉核对（`source.fetch_status=degraded`）。

### A. 工作类型（work_type）【必填，先于目标】
`perf` — 性能优化（吞吐/时延/资源，默认不改对外语义）
（交叉动机：构建逻辑从 ModelBuilder 迁移到 ExecutorInferRequest 具有重构形态，但目的是消除每 step 重复构建的 CPU 开销，主类型定 perf）

### B. 目标（goal）

现状问题：每个调度 step，`ModelBuilder::BuildForwardRequests` 对 batch 内每个请求**从零重建**整个 `ForwardRequest`，重复劳动集中在：

1. `kv_cache_ptrs` 全量重建 — 每步把已分配的**全部** KV 块 ID 重新查一遍地址（`GetBlockPtrs`，持锁遍历 `allocated_blocks_`），而 decode 稳态下每 step 至多新增 1 个块；
2. `atb_kv_cache_base_blk_ids` 全量重算 — 每步重算 ATB 扁平化块 ID 映射且**按 rank 各存一份**，实际各 rank 映射完全相同；
3. `request_target` 每步深拷贝一次（`make_shared`）；
4. SWA 字段每步重新查询池基址/池块数并整体拷贝块列表，而滑窗在多数 step 并不滑动。

以上均在 preprocess 线程 `BuildModelInput` 热路径上（见 ai_docs/code_wiki/5.1 执行器流水线），batch 越大、序列越长浪费越多。

目标（已实现，commit `5878d816`）：把 ForwardRequest 构建改为「**每请求缓存 + 跨 step 增量更新**」：

1. `ExecutorInferRequest` 新增 `forward_request_` 缓存与 `GetForwardRequest()`（惰性创建 + 每次调用增量更新）：
   - 指针型字段（`response` / `sampling_config` / `shared_req_ids` / `flexible_cached_copy_tasks` / `input_refit_embedding` / `mrotary_embedding_pos_offset` / `xdrotary_embedding_pos_offset`）及 `request_target` 深拷贝，仅首次创建时绑定一次；
   - 每步变化的动态字段（`infer_stage` / `kv_cached_token_num` / `kv_from_remote` / `kv_to_remote` / `prefix_cache_len` / `flexible_cache_len` / `sampling_token_num` / `logits_offset` / `mamba_kv_cache_block_id`）每次调用刷新；
   - `forwarding_tokens` 绑定策略保持原语义：fast path（build_ahead）每步深拷贝隔离，slow path 非持有 aliasing 只绑定一次。
2. KV 块指针增量追加：`BlockAllocatorInterface` 新增 `AppendBlockPtrs()` 原语（只解析 `i >= addrs.size()` 的新块，已满立即返回）；`GetBlockPtrs` 退化为「清空 + 追加」特例；executor 侧实现增量语义，engine 侧按接口补齐（与 `GetBlockPtrs` 一致抛未实现）。
3. ATB 块 ID 增量追加 + 去 rank 冗余：`AppendFlatKVCacheBlkIds()` 仅在块数增长时追加新块 ID（DSA ×1 / MLA ×layer_num / 标准 K+V ×layer_num×2 映射规则不变），且只填 slot[0]（各 rank 映射相同）；消费侧 `model_input.cpp` / `attention_meta_builder.cpp` / `dsa_attention_meta_builder.cpp` / `deepseek_v4_compressor_builder.cpp` 的 `[attn_dp_rank_id]` 统一改读 `[0]`。
4. SWA 字段按变化同步：静态部分（`swa_block_base_addr` / `swa_pool_block_num`）只取一次；动态部分（`swa_kv_cache_blocks` / `swa_kv_cache_block_idx_offsets`）仅在 size 或 front 变化（滑窗边界 step）时拷贝，覆盖空↔非空双向迁移。
5. `ModelBuilder` 删除 `BuildForwardRequestFromInferRequest` / `BuildFlatKVCacheBlkIds`（净 -141 行），构建退化为 `GetForwardRequest()` + `emplace_back(*cached_req)` 拷贝；`ForwardRequest::step` 字段删除（不再被消费）。
6. 新增单测（`executor_infer_request_test.cpp`）：静态字段一次绑定 / 缓存指针跨调用复用 / 动态字段每步刷新 / `prefix_cache_len` 含 flexible 部分 / aliasing 非持有 / `kv_to_remote` 由 pd_v2_decode_targets 推导。

基线与目标指标：commit 未附 benchmark 数据 `[待定]`（TAPD 单内若有性能数据，事后补拉核对）。机制上每 step 每请求消除：O(已分配块数) 的持锁地址查询、O(块数×rank) 的 ATB 块 ID 重算、一次 `request_target` 深拷贝、多数 step 的 SWA 列表整体拷贝。

范围边界：

- 不改调度、前向、采样语义；ForwardRequest 消费方读到的字段值与全量重建一致（除删除的 `step` 字段）
- 缓存生命周期绑定 ExecutorInferRequest 对象（指针型字段指向其成员，`unique_ptr` 独占），对象销毁缓存随之失效，不做跨请求共享
- 增量更新以 `kv_cache_blocks` 单调增长为前提；块收缩/重算路径依赖重建 ExecutorInferRequest 对象获得新缓存 `[待 design 阶段核对]`
- 不动 engine 侧序列化 / patch 传输路径；attention DP 组过滤逻辑（非本组的请求跳过 kv 指针/块 ID 更新）保持不变

**把每 step 全量重建 ForwardRequest 改为每请求缓存 + 增量更新（KV 指针与 ATB 块 ID 增量追加、SWA 按需同步），消除 BuildModelInput 热路径上与稳态 decode 无关的重复构建开销，对外推理语义不变。**
