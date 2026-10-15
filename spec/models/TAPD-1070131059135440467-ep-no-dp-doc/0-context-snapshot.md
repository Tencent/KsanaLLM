# 0-context-snapshot.md — 多机 EP 不再强制 DP 的 ai_docs 文档更新

## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3（另有 2 篇低相关度未列出）
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — 相关原因：本次重写主体，EP/DeepEP 章节（第 3 章）与多维叠加（第 5 章）、DP 描述（2.2） — 结论摘要：仍描述"强制 DP"旧世界，无 token-parallel MoE 内容，与分支实现不符
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：MoE 模型公共实现（3.2 节）与 attention_meta — 结论摘要：未逐节核对新逻辑冲突点，需 design 阶段比对
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：MoE 层工厂（2.3 节）与后端选型 — 结论摘要：未逐节核对新逻辑冲突点，需 design 阶段比对

## B. 关键结论（供 go 编码遵守）【必填】
- 7.2 第 3 章需重写：token-parallel MoE（`TokenParallelMoeScope` / `SplitMoEInputByToken` / `GatherMoEOutput` / `TokenParallelAllGather`）必须作为新世界核心内容写入，旧"强制 DP"表述删除或改述
- token-parallel 触发条件以代码为准：`IsTokenParallelMoeEnabled()` = `SupportsTokenParallelMoe() && dp_size_==1 && using_deepep_ && !low_latency_mode_ && tp>1`，文档不得自行演绎
- Split/AllGather 几何以 `base_moe_layer.cpp` 为准：chunk=ceil(num/tp)、rank%tp 偏移、不可整除零填充、AllGather 后截断回 original_num_tokens、workspace 兼作 recv 缓冲
- DeepEP dispatch recv 校验：`dispatch_recv_capacity_rows_` + `CheckDispatchRecvRows`，recv_rows 越界即报错（moe_recv_counter 膨胀场景），文档应提及

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- 8.1/8.2 中具体哪些小节与新逻辑冲突 — 假设：仅 MoE 公共实现/层工厂选型小节需小幅改述，其余不动 — 影响：若冲突面更大，重写范围需扩大，影响工期
- 其他 code_wiki 文件（1.2、7.1、12.1）是否存在"强制 DP"残留 — 假设：可能存在，但本次不处理 — 影响：知识库内部表述不一致，由 ai-reflect 兜底

## D. 供 review 核对的约束清单【必填】
- 文档中 token-parallel 触发条件与 `IsTokenParallelMoeEnabled()` 5 因子一致
- 文档中 Split/AllGather 几何公式与 `base_moe_layer.cpp` 实现一致
- 7.2/8.1/8.2 中无"强制开启 DP"旧表述残留（或已标注历史行为）
- 保留 DeepEP 既有正确描述（DeepEPWrapper、Dispatch/Combine、intranode/internode、low-latency 模式）
- 文档语言中文，代码标识符/函数名保留英文原文

---

## E. 代码调研结果摘要 [design 补充，revision+1]

- token-parallel 核心实现定位：`base_moe_layer.h:129`（`IsTokenParallelMoeEnabled` 5 因子）、`base_moe_layer.h:185`（`TokenParallelMoeScope` RAII）、`base_moe_layer.cpp:19/70/123`（`TokenParallelAllGather`/`SplitMoEInputByToken`/`GatherMoEOutput`）、`base_moe_layer.cpp:134`（`CheckDispatchRecvRows`）
- shared expert 路径：`deepseek_v3_model.h:47` / `deepseek_v4_model.h:40`（`IsSharedTokenParallel`），`CommonMlp` 内切片 + AllGather
- layer-boundary 双计规避：`modules/basic/moe.h:37` `MoE::IsTokenParallelMoeEnabled()` 转发
- 接入层（4 层完整接入）：moe_layer / marlin_fused_wfp4a16 / humming_fused_wfp4afp8 / cutlass_group_wint4afp8（`SupportsTokenParallelMoe()` 返回 true）；humming_fused_wfp4a16 半接入（recv 校验有、未覆写 opt-in，Scope 恒 no-op）；fp8_moe_layer 未接入（TODO）；`dispatch_recv_capacity_rows_` 由各层 GetWorkspaceSizeT 设置
- 8.1 §3.2 / 8.2 §2.3 与实现不冲突（已逐节核对），仅需补充 token-parallel 说明；§C 缺口 1 已消解
