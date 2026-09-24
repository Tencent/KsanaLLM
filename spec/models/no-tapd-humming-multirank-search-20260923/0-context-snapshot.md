# Humming 多卡搜索上下文快照

## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：2
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/8. 模型与算子框架.md` — 相关原因：列出 W4A8 MoE 的 Humming 后端及 `csrc/layers/nvidia/` 职责 — 结论摘要：搜索属于 `HummingFusedWfp4Afp8MoeLayer` 内部预处理，不必改动 MoE 工厂接口。
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：列出 FP4 W4A16/W4A8 的后端分流 — 结论摘要：本次仅改 W4A8 Humming 搜索，不应影响 W4A16 与其他后端。

## B. 关键结论（供 go 编码遵守）【必填】
- 层工厂既有 W4A8 → Humming 映射保持不变；并行搜索逻辑局限于该后端的 `Preprocess` 与搜索缓存模块。
- `ai_docs` 未记录多 rank 搜索协议或缓存会合的现成约束；文件 generation、超时、分片与回退语义需以当前分支代码和本次澄清为准，不能从知识库推断。
- 既有持久缓存格式和路径应保持不变，使单 rank 与多 rank 的完整调度表可继续按原校验规则加载。
- [design 补充] `Preprocess` 对 GEMM1/GEMM2 共用 `search_or_load`；`ProfileAllBuckets` 的调用仅位于 W4A8 层，W4A16 使用独立成员函数；新增会合协议的实际调用方限于 W4A8 `Preprocess` 与缓存单测。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- 多 rank 文件会合的部署前提未在 `ai_docs` 中描述 — 假设：同一服务实例的 TP rank 共同可见本地缓存目录，但不同服务实例不并发共用该目录 — 影响：若目录隔离或跨实例共享，会合可能等待超时或误读其它会话文件。
- `ai_docs` 未规定缓存何谓“完整” — 假设：有效缓存解析还需足以证明覆盖全部预期 bucket — 影响：若只按非空判断，异常但自洽的部分缓存可能提前结束搜索。
- [design 补充] 代码调研确认：`TryLoadAnyRank` 仅检查非空，`MergeProfiledSchedules` 未核对预期 bucket 数；该缺口由评审与后续测试处理，不在本次文档回溯中伪称已解决。

## D. 供 review 核对的约束清单【必填】
- 搜索改动仅覆盖 Humming W4A8 MoE；W4A16、层工厂及内核计算语义保持不变。
- 各 rank 分片所有 bucket 恰好一次，合并后为完整且有序的调度表；失败不得接受部分结果。
- 完整持久缓存命中时不进入文件会合；只读缓存目录仍可读取完整缓存。
- 多 rank 会合和缓存写入失败须退回可用路径；`HUMMING_SEARCH_CACHE=0` 与 `HUMMING_SEARCH_REGENERATE=1` 保持原语义。
- 最终完整缓存继续使用既有格式和路径；会合临时文件与持久缓存分开。
- [design 补充] 检查 `TryLoadAnyRank` 和 `MergeProfiledSchedules` 对“完整”的判定，不能把有效解析等同于全 bucket 覆盖。
