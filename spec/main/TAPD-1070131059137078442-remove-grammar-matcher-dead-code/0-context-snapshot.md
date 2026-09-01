# 0-context-snapshot.md — 去除 grammar matcher 相关死代码

## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（高相关 3，低相关背景 2）
- 关键结论数：4；待确认缺口数：3
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- ai_docs/code_wiki/5.3. 结构化输出与语法约束.md — 高相关：描述 StructuredGenerator 唯一链路（`StructuredGeneratorFactory` 注册/创建、`GenerationController::CreateGenerators` 持久化、`ModelSampler::GenerateAndApplyBitmask` + `ApplyTokenBitmaskSelective` 施加掩码）；但 4.1/4.4 节仍引用本次已删的 `Request::grammar_matcher` / `Sampler::ApplyGrammarMask` / `UpdateGrammarState`，属滞后描述。
- ai_docs/code_wiki/5. 执行器与采样解码.md、5.2. 采样算法与投机解码.md — 高相关：`5.`/`5.2` 的采样流程表与 mermaid 图仍把 `ApplyGrammarMask` / `UpdateGrammarState` / `grammar_matcher` 透传列为采样步骤，本次提交后过时；`5.` 第 494 行起对 `GrammarMatcherWrapper`（FillNextTokenBitmask / AcceptToken / Rollback / IsTerminated）与 StructuredGenerator 工厂的描述仍准确。
- csrc/runtime/structured_generation/README.md — 高相关（代码内权威文档）：strict function calling 链路以 `GrammarMatcherWrapper -> FillNextTokenBitmask()/AcceptToken()` 收口于 StructuredGenerator，四类约束（JSON Schema / Regex / EBNF / Structural Tag）与 XGrammar v0.2.5 固定版本约束。
- docs/design/grammar/remove-grammar-matcher-dead-code.md — 本变更自带需求文档：删除/保留项清单与验收标准同源；其引用的提交 hash `b6034cc9` 为重定基前旧值，「残留赋值」风险章节已被 `90448c2b` 解决（历史化）。
- ai_docs/code_wiki/2.3. 函数调用与结构化输出.md、4.1. 调度流程与状态机.md — 低相关背景（API 层函数调用入口 / recompute 调度状态机，仅涉及边界场景）。

## B. 关键结论（供 go 编码遵守）【必填】
- StructuredGenerator 是结构化生成唯一接入点：生成器在 `GenerationController` 创建并持久化，bitmask 由 `ModelSampler::GenerateAndApplyBitmask` 生成、`ApplyTokenBitmaskSelective` 施加到 logits；Sampler 侧不再有任何 grammar 感知逻辑。
- `GrammarMatcherWrapper`（`csrc/utils/grammar_matcher.*` + `csrc/utils/nvidia/grammar_*`）是 `GrammarStructuredGenerator` / `xgrammar_structured_generator` 的内部依赖，属有效代码，本次禁止删除；`grammar_test.cpp` 对其的单测保留。
- 自 `!1949`（`0117f2ad`）起旧 Grammar Matcher 直连链路（Sampler 读 `SamplingRequest::grammar_matcher`）已无任何运行路径触达，删除属纯死代码清理，行为不变是硬约束。
- 投机解码（PTP / Trie）draft token 过滤的语法约束语义由 `req->structured_generator` 分支（`IsTerminated()` / `AcceptToken()`）独立承接，删除 `grammar_matcher` 分支不改变过滤结果。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- recompute 回滚语义：`SyncRecomputeRequest` 的 `structured_generator->Rollback()` 分支被删后，重算场景下 matcher 状态与已生成 token 的一致性无文档/单测背书 —— 假设：重算请求走完整重放、generator 随请求重建，无需回滚；影响：若假设不成立会出现约束漂移（需 design/verify 阶段确认）。
- vocab mask 显存归属：Sampler 构造期 `device_vocab_mask_`/`host_vocab_mask_` 预分配被删，ai_docs 未明确 StructuredGenerator 链路 bitmask 缓冲的显存记账 —— 假设：`ModelSampler` 侧自有缓冲（`vocab_size_`/`bitmask_stride_`），无对 Sampler 缓冲的隐式依赖；影响：若假设不成立，`enable_xgrammar=true` 时约束掩码失效。
- 知识库滞后面：`ai_docs/code_wiki/5.2 / 5.3 / 5.` 多处仍描述已删符号（见 §A），本次范围不含 ai_docs 更新 —— 影响：后续检索会继续命中失效链路描述，需知识库反馈流程另行修正。

## D. 供 review 核对的约束清单【必填】
- `rg "grammar_matcher|apply_grammar_constraint|GrammarOutput|ApplyGrammarMask|UpdateGrammarState" csrc/` 仅允许命中保留项：`csrc/utils/grammar_matcher.*`、`csrc/utils/nvidia/grammar_*`、`csrc/utils/grammar_test.cpp`、`csrc/runtime/structured_generation/` 内部。
- `csrc/runtime/grammar_output.{h,cpp}` 必须整文件删除，CMake / 源码内不得残留对其的引用（现场已复核：无）。
- `Request` / `ExecutorInferRequest` / `SamplingRequest` 不得再含 `grammar_matcher` / `apply_grammar_constraint` 字段；`ExecutorInferRequest::GetSamplingRequest` 不得残留对已删字段的赋值（r1 编译期阻塞点，`90448c2b` 已解除）。
- `Sampler` 构造不得再按 `enable_xgrammar` 预分配 vocab mask 显存；`Sampling()` 主流程不得再调用 `ApplyGrammarMask` / `UpdateGrammarState`。
- `Sampler::ApplyTokenBitmaskSelective` 及 `csrc/utils/grammar_*` 包装层必须原样保留（被 StructuredGenerator / grammar_test 引用）。
- 投机解码 `DefaultFilterDraftTokens` / `PtpGenerator::FilterDraftTokens` 仅依赖 `structured_generator` 分支，被删分支对应的 Mock/单测（`MockGrammarMatcher` 等）同步移除且无孤儿引用。
- 行为不变：纯删除无新增逻辑；`sampler_test` / `trie_generator_test` / `grammar_test` / `xgrammar_generator_test` / `executor_infer_request_test` 全绿，结构化输出端到端（`test_xgrammar_request_converter.py`）与投机解码+结构化组合场景回归通过。
