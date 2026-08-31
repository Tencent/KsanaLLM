# 0-context-snapshot.md — humming 搜索缓存变体精确匹配

## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4（高相关 1，低相关背景 3）
- 关键结论数：3；待确认缺口数：2
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- ai_docs/code_wiki/8.2. 算子封装与硬件后端.md — 相关原因：humming 是 FP4 MoE 的后端层实现（W4A16 / W4A8），位于 Layers 层工厂之下 — 结论摘要：HummingMoE / HummingFusedWfp4Afp8 继承 BaseMoeLayer，分层为 模型前向 → Layers 工厂 → 后端实现 → Kernels 统一接口。
- ai_docs/code_wiki/8. 模型与算子框架.md、10.2. 量化适配与权重重映射.md、12. 部署配置与使用.md — 低相关背景（仅提及 humming 选型/量化场景），另有 3 篇低相关度未详列。

## B. 关键结论（供 go 编码遵守）【必填】
- humming 后端承担 FP4（W4A16/W4A8）MoE 计算，属 FP4 场景唯一/主力后端——其性能回退直接等于端到端服务回退（~2.6x prefill / ~8x decode），变体选择正确性是硬要求。
- 仓库算子分层约定：Layers 层工厂按量化/形状选后端，后端层内部自管内核选择与缓存（humming_search_cache 属后端层内部机制，不外溢到 MoeFactory 接口）。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- 搜索缓存机制整体无 ai_docs 沉淀（仅前置 spec spec/models/no-tapd-humming-cold-start-optimization-20260821 引入该机制）——假设：缓存 key 材料新增变体组合后无其他消费者依赖旧 key 语义；影响：若有外部脚本按 v1 key 预生成缓存，需同步升级（design 阶段排查）。
- 线上观测的任务/实例号与日志未归档 [待定]——影响：修复效果验证只能靠单测 + 后续线上对比，缺少回退前基线数据。

## D. 供 review 核对的约束清单【必填】
- 调度条目序列化必须携带完整变体标识（symbol + block 形状 + num_stages + num_ctas_per_sm + tma/stream-K/warp-spec 标志），不得只存 kernel_name。
- TryLoad 必须按完整变体标识精确匹配且 fail-closed：变体缺失/字段缺失/类型不符一律 miss，禁止降级替换为兄弟变体。
- 缓存 key 必须包含完整变体组合（不同编译变体子集不得共享缓存文件）；key 材料需排序保证确定性。
- 格式版本 bump（v1→v2）后旧版本必须永不加载，无兼容读取路径。
- 单测须覆盖：同符号多变体精确回放、缺变体 fail-closed（含自洽重算哈希的篡改场景）、变体组合变化导致 key 变化。
