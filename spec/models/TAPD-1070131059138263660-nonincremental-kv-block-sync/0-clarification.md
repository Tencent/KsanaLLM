---
spec_version: "1"
spec_type: change
id: "1070131059138263660"
status: draft
subdomain: models
cross_subdomains: [cache_manager]
complexity: M
work_type: bugfix
---

> 复杂度声明：失效触发机制跨 cache_manager 子域（prefix-cache 失效原地收缩/重写 `kv_cache_blocks`），但改动 footprint 仅 models 域单文件对 `csrc/runtime/executor_infer_request.{cpp,h}` + 单测，无对外接口/协议变更，按改动 footprint 定 M。
>
> 本文档为**回溯补充**：代码已实现并提交（`2e1fd478` [fix] Handle non-incremental KV block case，2026-09-15），澄清素材取自该 commit 实际 diff 及其所修的 `5878d816` [perf] 增量构建机制（先例：`spec/models/TAPD-1070131059137922380-incremental-forward-request`）；TAPD 单 1070131059138263660 由用户提供链接，本环境无 TAPD MCP 且内网 URL 不可达，未拉取单据内容，建议事后补拉核对（`source.fetch_status=degraded`）。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — 纠正 `ExecutorInferRequest::GetForwardRequest` 增量 KV 同步的错误假设：`kv_cache_blocks` 并非只增不变；非增量变更（收缩 / 原地重写）下，缓存的 `ForwardRequest` 会泄漏 stale 的 `kv_cache_ptrs` 与 stale 的 ATB 块 ID。

### B. 目标（goal）

**现象**：`5878d816` 引入的「每请求缓存 + 跨 step 增量更新」机制假设 KV 块列表单调增长，`AppendBlockPtrs` / `AppendFlatKVCacheBlkIds` 只追加新块、`UpdateSwaFields` 仅在 SWA size 或 front 变化时同步。但引擎侧会在原地改写运行中/等待中请求的 `kv_cache_blocks`：

1. prefix-cache 失效经 `PrefixCacheManager::AllocateRequestBlocksInternal` 入口的 `resize` **收缩**块列表（尾部块被释放）；
2. 请求重新增长回来时，尾槽可能落到**不同**的块 ID（原块已被其它请求复用）；
3. 同尺寸原地重写（如 recompute 型再分配恰好等长）。

此后缓存 `ForwardRequest` 中的 `kv_cache_ptrs` / `atb_kv_cache_base_blk_ids` 仍保留收缩/重写前的旧值——注意力读到已释放或他人的 KV 块，结果错误且难以复现；SWA 的 `size+front` 快速路径同样漏检同尺寸同队首重写。

**期望（已实现，commit `2e1fd478`）**：

1. 新增成员 `synced_kv_block_ids_` 记录「已同步进 `forward_request_` 的块 ID 前缀」；每次 `GetForwardRequest` 校验当前 `kv_cache_blocks` 是否仍以该前缀开头（`size >=` + `std::equal`）：
   - 前缀完好 → 只追加新尾块（保留原增量快速路径，性能不回退）；
   - 前缀背离（收缩 / 重写 / 同尺寸替换）→ **整体丢弃** `kv_cache_ptrs` 与 `atb_kv_cache_base_blk_ids`，`synced_kv_block_ids_` 重置为当前全量列表，由 `AppendBlockPtrs` / `AppendFlatKVCacheBlkIds` 从头重建。
2. `UpdateSwaFields` 的变化检测从「size / front」扩为全量比对（`dst_blocks != swa_kv_cache_blocks || dst_offsets != swa_kv_cache_block_idx_offsets`），覆盖同尺寸同队首重写；空 ↔ 非空迁移行为保持。
3. 回归测试三条：shrink 后再增长且尾块换 ID、同尺寸不同 ID 替换、SWA 同尺寸同队首重写，均断言读到**当前**块列表而非旧值。

**范围**：`csrc/runtime/executor_infer_request.cpp` / `executor_infer_request.h` / `executor_infer_request_test.cpp`。不改 cache_manager 侧失效/驱逐逻辑，不改 ATB 块 ID 映射规则，不改 dp group 过滤语义（非本 dp 组仍跳过同步）。

**现场依据**：素材取自 commit `2e1fd478` diff（含三条回归测试与断言原文）；无线上报错日志、触发面统计与复现频率（回溯补充，`[待定]`）。`ai_docs` 未见同类（prefix 失效收缩 × 增量同步交互无记载，见 `0-context-snapshot.md` §C）。

**结论：增量 KV 指针同步必须显式检测「已同步前缀背离」，背离即清空并全量重建指针与 ATB 块 ID；SWA 同步检测改为全量比对，杜绝 stale 值泄漏。**
