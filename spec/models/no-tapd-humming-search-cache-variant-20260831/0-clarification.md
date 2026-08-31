---
spec_version: "1"
spec_type: change
id: "no-tapd-humming-search-cache-variant-20260831"
status: draft
subdomain: models
cross_subdomains: []
complexity: M
work_type: bugfix
---

### A. 工作类型（work_type）【必填，先于目标】

`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）
（次要动机涉及缓存键与序列化格式的健壮性加固，写进 §B）

### B. 目标（goal）【必填】

**修什么**：humming MoE 搜索缓存（`csrc/layers/nvidia/humming_search_cache.*`）此前对调度条目只按 `kernel_name`（mangled ELF 符号）做序列化与加载解析。同一 GEMM 问题最多约 10 个调优变体共享同一符号——`num_stages`、`num_ctas_per_sm` 及 TMA / warp-spec / stream-K 标志不在符号中，只存在于 cubin 的 `__constant__` 符号里。加载时按符号建 `kernel_name → KernelMeta*` 映射（last-writer-wins），同符号下会静默解析到**任意**兄弟变体：profiled-best 内核被换成块形状相同但慢得多的变体。

- 期望行为：save → load 精确回放当初 profile 选中的变体（逐条目恒等匹配）。
- 实际行为：同名符号的兄弟变体被任意顶替；该缺陷为纯性能损坏，不产生 FATAL / 结果错误，能通过全部既有一致性校验。

**现场依据**：

- 现象摘要：线上实测服务性能回退，prefill 约 2.6x、decode 约 8x（用户确认）；无崩溃、无错误日志，仅服务性能劣化。
- 触发条件：仅「缓存命中回放」路径——save 之后（跨进程或重启后）load 时发生同名符号变体错位；首次启动的全量搜索路径不受影响（用户确认）。修复落在 commit 4ad7186b3（分支 bugfix/humming-search-cache-variant，基于 origin/master）。
- 现场材料：定性为线上实测回退；具体任务/实例号与关键日志片段 [待定，可后续补充归档]。
- 与已知模式的关系：ai_docs 未见同类——检索 humming 仅命中算子后端选型表（`8.2. 算子封装与硬件后端.md`），无搜索缓存相关的常见问题/排查条目。

**修复目标与范围**：

1. 调度条目序列化携带**完整变体标识** `KernelVariantId`：kernel_name + block_m/n/k + num_stages + num_ctas_per_sm + use_tma_a/b/c/bs + use_stream_k + use_warp_spec。
2. 缓存 key（`ComputeCacheKey`）由「排序符号名列表」改为「排序完整变体标识列表」：两个 JIT 编译出的变体子集不同的进程（如同名符号下个别变体因 shared memory 溢出编不出来）不得共享缓存文件。
3. `TryLoad` 按完整变体标识**精确匹配**解析，fail-closed：调度条目引用的变体不在当前候选集、或条目缺 variant 对象（外来源写入/篡改但自洽重算哈希）→ 一律 miss，绝不降级替换成兄弟变体。
4. `kSearchCacheFormatVersion` 1 → 2：v1 文件永不加载。**用户明确接受**存量缓存全量失效，首次启动退回全量搜索（冷启动耗时回增为预期代价）。

**修复范围之外**：同进程内的搜索/profile 路径（首次启动）本就不经缓存，不在本缺陷触发面；不做 v1 → v2 迁移或兼容读取。

**一句话结论**：**所有序列化的调度条目必须携带完整内核变体标识，加载必须精确匹配、fail-closed，杜绝同名符号下 profiled-best 变体被任意兄弟变体静默顶替。**
