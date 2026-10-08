## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4（另有采样类 topk/采样文档若干，低相关未列出）
- 关键结论数：3；待确认缺口数：3
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- ai_docs/code_wiki/8. 模型与算子框架.md — 相关原因：kernels 统一接口与 indexer（c4_indexer / sparse_mla_indexer）在模块中的位置 — 结论摘要：kernels 统一声明在 csrc/kernels 顶层、实现按后端分目录；indexer 属 attention 模块变体
- ai_docs/code_wiki/8.1. 模型框架与实现.md — 相关原因：attention_meta 工厂与 DSA/Indexer 元数据（本次清理 cu_seq_len_start 的宿主） — 结论摘要：attention_meta 位于 csrc/models/base，按 MHA/MLA/DSA 形态构建前向元数据，Indexer 张量属共享元数据派生
- ai_docs/code_wiki/8.2. 算子封装与硬件后端.md — 相关原因：kernels 后端封装模式（本次 TopKWrapper 签名变更的上下文） — 结论摘要：nvidia 后端经 wrapper 文件承接统一接口实现
- ai_docs/code_wiki/6.2. 块分配与缓存布局.md — 相关原因：DSA/DeepSeek-V4 indexer 缓存布局背景（理解 indexer top-k 的调用语境） — 结论摘要：DSA 布局 indexer 恒 FP8 量化、indexer 与 attention 分段

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- top-k 内核实现位于 3rdparty/LLM_kernels 的 sglang/main/topk/，仓库侧经 TopKLayer（csrc/layers）与 TopKWrapper 封装调用；统一走 topk_v2 后不得再引入 radix 旧路径写法（launch_topk512/1024/2048 已删除）
- cu_seq_len_start 为恒 0 死字段，本次已全链路删除，不得恢复
- CUDA kernel launch 调用点统一包 CUDA_CHECK_LAST_ERROR（本次确立的错误检查约定）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- topk_v2 cluster/streaming 路径的 GPU 架构约束（是否强制 SM90+） — 假设：依赖 CUDA cluster 特性（Hopper+） — 影响：若假设错，低端卡上该路径不可用或需回退方案
- metadata 布局语义：新实现要求 (rows+1)*2 int32 的 PlanItem；kTopkV2MetadataIntsPerBatch=4 仅为兼容旧张量形状 — 假设：调用方按新定义分配即可，无需与旧 [rows+1,4] 布局逐字节兼容 — 影响：若调用方按旧布局语义理解会误读 plan 数据
- static_cluster_threshold=-1 的 auto-select 策略 — 假设：内核按 max_seq_len 自动决定 streaming/cluster 路径 — 影响：若选择策略与预期不符，影响长序列性能或路径正确性

## D. 供 review 核对的约束清单【必填，可为空】
- 无旧符号残留：launch_topk512/1024/2048、ForwardRadix、ForwardDispatch、ForwardV2、SetUseV2、use_v2_、kWrokspaceIntsPerBatch、topk.h include
- TopKLayer::Forward 为唯一 top-k 入口（V2 路径）；k 校验为 (0, 2048]
- 内核 launch 调用点（TopKLayer::Forward / ForwardKPool / candidate_blocks / indexer 侧 triton 调用）均带 CUDA_CHECK_LAST_ERROR
- 回归测试包含超长序列用例 ForwardK2048LongSeq（seq_len=262144+256，越过历史 256K cluster 容量）
- cu_seq_len_start 全链路清除（meta / builder / indexer / 测试）且无新增引用
