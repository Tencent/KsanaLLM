---
spec_version: "1"
spec_type: change
id: "1070131059138623274"
status: draft
subdomain: models
cross_subdomains: []
complexity: L
work_type: bugfix
---

# 需求澄清 — 统一切换最新 topk_v2 内核（超长序列 top-k 崩溃修复）

> 复杂度按影响面维度定为 L：核心改动集中于 topk 内核（3rdparty/LLM_kernels）、TopKLayer、层级候选块筛 3 个模块，含 TransformV2 接口签名变更 1 处；attention_meta / C4Indexer / SparseMlaIndexer 侧为 cu_seq_len_start 死字段机械清理（commit 共 34 文件，多数为清理与测试）。

### A. 工作类型（work_type）【必填，先于目标】

`bugfix` — 修复层级候选块筛等 top-k 调用路径在超长序列下旧实现内核崩溃的缺陷。

（交叉动机：commit 标题为 `[perf/fix]`——统一内核后的性能收益与多套内核维护负担消除为次要动机；主类型经用户确认为 bugfix。）

### B. 目标（goal）

**修什么**：旧 top-k 实现存在多套并行内核（radix 路径 `topk.cu` / `topk_1024.cu` / `topk_2048.cu` 与旧版 topk_v2，后者仅支持 k ≤ 1024，k=2048 回落 radix）。层级候选块筛（`candidate_blocks.h` 的 level-one 筛块，原经 `launch_topk2048`）等调用方在超长序列下（top-k 搜索宽度越过历史 262144 = 256K cluster 容量上限）触发内核崩溃。期望行为：任意序列长度下 top-k 选块正确完成、内核无故障退出；实际行为：特定条件（超长序列）必现崩溃（现象为推测，无原始故障日志，见下方现场依据）。

**修复方式与范围**（commit `c847f07e` 已实施，本澄清为回溯落盘；34 文件，+1520/-3615）：

- 引入 deepseek_v4 最新 topk_v2 实现（`sgl_kernel/deepseek_v4/topk_impl.cuh`，911 行），删除全部旧 radix 内核（`topk.cu` / `topk_1024.cu` / `topk_2048.cu` / `topk.h`，约 -1100 行）
- `TopKLayer` 收敛为单一 `Forward()`（V2 路径），删除 `ForwardDispatch` / `ForwardRadix` / `ForwardV2`、`use_v2_` 开关与 `SetUseV2()`
- k 约束由枚举 `{512, 1024, 2048}` 放宽为 `(0, 2048]` 任意值（`kMaxTopK=2048`）
- `TopKWrapper::TransformV2` 签名简化：移除 workspace 参数（新内核不再需要）；metadata 缩为 `(batch_size+1)*2` int32 的 PlanItem（`kTopkV2MetadataIntsPerBatch=4` 保持旧张量形状 oversized-but-compatible）；`static_cluster_threshold` 语义由 `0=auto` 改为 `-1=auto-select`
- 层级候选块筛 level-one 由 `launch_topk2048` 切换为 `TransformV2`
- 清理恒为 0 的死字段 `cu_seq_len_start` 及其在 `IndexerAttentionMeta` / `C4Indexer` / `SparseMlaIndexer` 的全链路传递与 workspace 预留（`kWrokspaceIntsPerBatch`）
- 调用点统一补 `CUDA_CHECK_LAST_ERROR` 错误检查
- 测试：删除 `RadixVsV2ConsistencyK512`（radix 路径已不存在）；新增 `ForwardK2048LongSeq`（seq_len=262144+256，验证越过历史 256K 上限经 streaming/cluster 路径无故障）

**结论：统一全仓 top-k 走最新 topk_v2 内核，消除超长序列下旧路径的崩溃缺陷，同时移除多套并行内核的维护负担。**

现场依据：

- 现象摘要：超长序列（搜索宽度 > 262144）下旧 topk 内核崩溃（fault 类，推测 illegal memory access；**[待定]** 原始日志/堆栈未留存）。新增回归测试注释原文："rows beyond the old cluster capacity (262144) must route through the streaming/cluster paths without faulting"
- 触发条件：commit `c847f07e` 之前的实现；层级候选块筛路径（candidate_blocks level-one）；序列长度超过 262144（历史 256K cluster 容量）；特定条件必现。GPU 架构约束 **[待定]**（topk_v2 的 cluster/streaming 路径通常依赖 SM90+ 特性，未单独验证）
- 现场材料：无独立故障工单/日志；证据为修复 commit `c847f07e`（2026-09-29，yfnjin）及其新增回归测试 `ForwardK2048LongSeq`；复现频率=特定条件必现（用户确认）
- 与已知模式的关系：ai_docs 未检索到同类 topk 崩溃问题条目（8.x 系列文档仅描述 indexer / kernels 架构，无「常见问题/排查」节覆盖本现象）
