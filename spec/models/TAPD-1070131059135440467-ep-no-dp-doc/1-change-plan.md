---
spec_version: "1"
spec_type: change
id: "1070131059135440467"
status: designing
subdomain: models
cross_subdomains: []
complexity: L
work_type: feature
---

# 1-change-plan.md — ai_docs 知识库更新（多机 EP 不再强制 DP + token-parallel MoE）

### A. 问题分析与方案总述【必填】

- 问题分析（代码调研发现）：当前分支实现已落地「DP=1 时 token-parallel MoE」与「多机 EP 不再强制 DP」：
  - `csrc/layers/base_moe_layer.h:129` `IsTokenParallelMoeEnabled()` 定义了 5 因子触发条件（`SupportsTokenParallelMoe() && dp_size_==1 && using_deepep_ && !low_latency_mode_ && tp>1`），routed 路径经 `TokenParallelMoeScope`（RAII，`base_moe_layer.h:185`）→ `SplitMoEInputByToken`（`base_moe_layer.cpp:70`）→ 专家计算 → `GatherMoEOutput`（`base_moe_layer.cpp:123`）→ `TokenParallelAllGather`（`base_moe_layer.cpp:19`，ncclAllGather + 截断回 original_num_tokens）；
  - shared expert 走 `IsSharedTokenParallel()`（`deepseek_v3_model.h:47` / `deepseek_v4_model.h:40`），在 `CommonMlp` 内按 TP 切片 + AllGather；
  - `modules/basic/moe.h:37` `MoE::IsTokenParallelMoeEnabled()` 转发，供 layer-boundary AllReduce 判断避免双计；
  - 4 个 MoE 层完整接入 token-parallel（moe_layer / marlin_fused_wfp4a16 / humming_fused_wfp4afp8 / cutlass_group_wint4afp8，`SupportsTokenParallelMoe()=true`），各层设置 `dispatch_recv_capacity_rows_`，由 `CheckDispatchRecvRows`（`base_moe_layer.cpp:134`）校验 DeepEP recv 越界（moe_recv_counter 膨胀场景）；humming_fused_wfp4a16 半接入（recv 校验有、未 opt-in，Scope 恒 no-op）、fp8_moe_layer 未接入（TODO）。
  - 但 `ai_docs/code_wiki/7.2 四类并行策略.md` 第 2.2/3/5 章仍将 DP 描述为 EP 前置必开维度，无任何 token-parallel 内容；8.1/8.2 的 MoE 章节（8.1 §3.2、8.2 §2.3）也未覆盖新逻辑——知识库与实际实现脱节。
- 方案总体思路：以「当前分支实现（合入 master 后行为）」为准，重写 7.2 第 3 章为"多机 EP 不再强制 DP、DP=1 走 token-parallel MoE"的新世界描述；改述 7.2 第 2.2/5 章中 DP 必开表述；8.1/8.2 按需补充/改述（调研确认 8.1 §3.2 与 8.2 §2.3 与实现不冲突，仅需补 token-parallel 说明）。文档语言中文，代码标识符保留英文原文，保留 7.2 中 DeepEPWrapper/Dispatch/Combine/intranode-internode 等既有正确描述。

### B. 代码定位【必填】

**改动对象为 ai_docs 文档文件（不改业务代码）**

- `ai_docs/code_wiki/7.2. 四类并行策略.md` — §2.2（DP 沿批维度）：改述"DP 不再作为多机 EP 的前置必开维度，DP=1 时走 token-parallel 替代路径" — 依据代码：`IsTokenParallelMoeEnabled()` 中 `dp_size_==1` 分支
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — §3（EP 与 DeepEP）重写为三段式：
  - 保留 §3.1/3.4 既有正确描述（EP 动机、EP 通信配置下发）
  - 重写/扩充 §3.2-3.3：新增"DP=1 token-parallel MoE"小节，覆盖：routed 路径 `TokenParallelMoeScope`/`SplitMoEInputByToken`/`GatherMoEOutput` 数据流、shared 路径 `IsSharedTokenParallel`/`CommonMlp` 切片 + AllGather、触发条件 5 因子（对齐 `IsTokenParallelMoeEnabled()`）、chunk 几何（`TokenParallelChunkSize` = ceil(num/tp)、`TokenParallelTokenOffset` = rank%tp 偏移、不可整除零填充、AllGather 后截断回 original_num_tokens、workspace 兼作 recv 缓冲）
  - 新增"DeepEP dispatch recv 校验"说明：`dispatch_recv_capacity_rows_` + `CheckDispatchRecvRows`，recv_rows 越界即报错（moe_recv_counter 膨胀等错配场景）
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — §5.1（多维叠加拓扑）：改述"DP 在外"为"DP 非必开，DP=1 时 Attn TP 分卡 → Split 到局部 EP 节点 → MoE → Gather 汇总"；§5.2 角色中枢补充 `GetAttentionDataParallelSize` 等并行度接口 — 依据代码：`global_context.h`
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — §3.2（MoE 模型的公共实现）：补充一句 token-parallel 支持说明（`modules/basic/moe.h` 的 `IsTokenParallelMoeEnabled` 转发 + layer-boundary AllReduce 双计规避），不重写
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — §2.3（MoE 层工厂）：补充"各 MoE 后端层经 `BaseMoeLayer` 触发 token-parallel"说明（`SupportsTokenParallelMoe` opt-in 机制），不重写

### C. 调用链影响【必填】

- 文档 §3 重写 → 被 `7.2` 兄弟篇引用（`7.1 集群建簇`、`1.2 核心特性`、`9.1/9.2` 可能引用"EP 见第 3 章"）— 仅交叉引用，无需改内容；本次不改兄弟篇（见 clarification §C/§K 已确认：留待 ai-reflect）
- 文档术语一致性 → `8.1`/`8.2` 与 `7.2` 新描述必须自洽（T04 覆盖）

### E. 测试要点【必填】

- T01：7.2 文档触发条件描述 vs `IsTokenParallelMoeEnabled()` 5 因子逐一比对（manual）— 通过 = 5 因子完全一致
- T02：文档 Split/AllGather 几何（chunk=ceil、rank%tp 偏移、零填充、截断、workspace recv 缓冲）vs `base_moe_layer.cpp` 实现（manual）— 通过 = 公式与行为无歧义
- T03：grep `7.2/8.1/8.2` 无"强制.*DP|必须.*DP|DP.*必开"类旧表述（manual，`grep -rn "强制\|必开" ai_docs/code_wiki/7.2* ai_docs/code_wiki/8.1* ai_docs/code_wiki/8.2*`）— 通过 = 0 命中或均已标注历史行为
- T04：交叉阅读 7.2 与 8.1/8.2，EP/token-parallel 描述自洽（manual）— 通过 = 无互相矛盾
- T05：7.2 内 mermaid 流程图与新增文字描述一致（manual）— 通过 = 图与文覆盖同一数据流

### G. 风险待办【必填】

- 8.1/8.2 其他小节（非 3.2/2.3）可能仍存在 EP/DP 旧表述 — 触发条件：go 阶段只改 3.2/2.3 — 影响：知识库内部不一致，T03 grep 覆盖 8.1/8.2 全文可兜底；若命中则一并改述
- 7.2 兄弟篇交叉引用失效风险 — 触发条件：§3 章节结构调整 — 影响：引用链接指向旧小节；go 阶段重写 §3 时保持小节编号稳定，避免破坏引用
- 文档以"分支合入 master 后行为"为准，若合入前实现再有演进 — 触发条件：master 与分支差异 — 影响：文档局部过期，由 ai-reflect 跟进

### Env 执行环境提示【必填】

- 本次改动能否在编码环境内做语法/类型级自检？**能** — 纯 Markdown 文档改动，无编译需求；可在编码环境内用 grep/文本检查
- 是否涉及需要容器内才能验证的行为？**否** — 不依赖运行时环境/GPU
- 建议的验证范围（增量单测目标）：T01-T05 均为 manual 核对（对照 `base_moe_layer.h:129/185`、`base_moe_layer.cpp:19/70/123/134`、`deepseek_v3_model.h:47`、`modules/basic/moe.h:37`）
- 是否预判需要集成测试：**否** — 纯文档交付；自动化程度：N/A
