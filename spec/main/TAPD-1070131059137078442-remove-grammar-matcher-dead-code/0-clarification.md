---
spec_version: "1"
spec_type: change
id: "1070131059137078442"
status: draft
subdomain: main
cross_subdomains: [scheduler]
complexity: M
work_type: refactor
---

> TAPD：[去除 grammar matcher 相关死代码](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059137078442)
> 提交：`90448c2b [chore] Remove dead code related to grammar matcher`（HEAD，分支 `rm_grammar_matcher`，2026-08-10；为 r1 所述 `b6034cc9` 重定基后的版本，且已连带删除当时遗留的编译期残留赋值）
> 复杂度：跨 `runtime / samplers / batch_scheduler / utils / engine` 五处子系统、19 文件、净删 468 行（+7/−475），但纯删除无新增逻辑，定为 **M**；不升 L（无外部接口新增、无跨仓库迁移）。
> 子域：主落 `main`（runtime / samplers / utils 无独立子域，按兜底归 main）；`csrc/batch_scheduler/strategy/continuous_batching.cpp` 与 `csrc/engine/inference_engine.h` 属 scheduler 边界，记入 `cross_subdomains: [scheduler]`。

### A. 工作类型（work_type）【必填，先于目标】

`refactor` — 架构重构（结构/可维护性，默认行为不变）

次要动机：删除 `Sampler` 构造期对 `device_vocab_mask_` / `host_vocab_mask_` 的无效显存预分配、清理 `SamplingRequest` / `ExecutorInferRequest` / `Request` 上从未被赋值生效的 matcher 指针字段。主类型仍是重构（移除死链路），不新增推理能力、不改变采样语义。

### B. 目标（goal）

问题：KsanaLLM 的结构化输出（JSON Schema / Regex / EBNF / Structural Tag）在演进中出现过两套 C++ 接入链路：

1. **旧链路（Grammar Matcher 直连）**：`Sampler` 直接读 `SamplingRequest::grammar_matcher`，调 `FillNextTokenBitmask()` 生成 vocab bitmask，经 `ApplyTokenBitmaskSelective()` 屏蔽非法 logits；采样后由 `UpdateGrammarState()` 推进 matcher 状态。`GrammarOutput` 负责把 bitmask 序列化用于 IPC。`Request` / `ExecutorInferRequest` / `SamplingRequest` 各自持 `std::shared_ptr<GrammarMatcherWrapper>` 透传 matcher。
2. **新链路（StructuredGenerator）**：以 `csrc/runtime/structured_generation/` 下 `StructuredGeneratorFactory` 为入口，`GrammarStructuredGenerator` 内部持 `GrammarMatcherWrapper`，采样与投机解码过滤阶段统一通过 `req->structured_generator` 调 `IsTerminated()` / `AcceptToken()` 等。

自 `!1949 [feat] Upgrade Xgrammar & Support more grammar strict`（`0117f2ad`）合入后，主生成链路已完全切到 StructuredGenerator，旧链路在 Sampler / SamplingRequest / ExecutorInferRequest / Request 上的接入点不再被任何运行路径触发，成为死代码。死代码危害：误导维护者以为存在第二条约束生效路径（排障误判）；请求体携带从未被赋值的 matcher 指针（体积与心智负担）；`Sampler` 构造期预分配 vocab mask 显存却不再写入；`GrammarOutput` 序列化/反序列化无人调用且与 PD 分离的实际 IPC 不一致；与 `csrc/runtime/structured_generation/README.md` 描述的 strict function calling 链路文档产生偏差。

重构范围（删除项）：

- IPC 结构：`GrammarOutput` 结构体及其 `Serialize/Deserialize` —— `csrc/runtime/grammar_output.{h,cpp}` 整文件删除。
- 采样器：`Sampler::ApplyGrammarMask`、`Sampler::UpdateGrammarState` 及其声明 —— `csrc/samplers/sampler.{h,cpp}`。
- 采样器：vocab mask 缓冲 `device_vocab_mask_` / `host_vocab_mask_` 及构造期 `enable_xgrammar` 分配分支 —— `csrc/samplers/sampler.{h,cpp}`。
- 请求体：`SamplingRequest::grammar_matcher`、`apply_grammar_constraint` 字段 —— `csrc/runtime/sampling_request.h`。
- 请求体：`ExecutorInferRequest::grammar_matcher` 字段 —— `csrc/runtime/executor_infer_request.h`。
- 请求体：`Request::grammar_matcher` 字段 —— `csrc/utils/request.h`。
- 编译残留：`ExecutorInferRequest::GetSamplingRequest` 中对上述已删字段的赋值（`executor_infer_request.cpp` 原 153–154 行）—— r1 曾标记为编译期错误并要求合入前删除，本提交已连带删除，残留解除。
- 调度回滚：`ContinuousBatchingStrategy::SyncRecomputeRequest` 中对 `structured_generator` 的 rollback 分支 —— `csrc/batch_scheduler/strategy/continuous_batching.cpp`。
- 投机解码：`DefaultFilterDraftTokens` 中对 `req->grammar_matcher` 的检查分支 —— `csrc/runtime/speculative/common/draft_generator_interface.cpp`。
- 投机解码：`PtpGenerator::FilterDraftTokens` 中对 `req->grammar_matcher` 的检查分支及验证规则注释第 3 条 —— `csrc/runtime/speculative/ptp/ptp_generator.cpp`。
- 头文件引用：`utils/grammar_backend.h`、`utils/grammar_matcher.h`、`runtime/grammar_output.h` 的多余 include —— `inference_engine.h`、`model_sampler.h`、`generation_controller.h`、两个 scheduler test。
- 单元测试：`MockGrammarMatcher`、`GrammarMatcherRejectsNewToken`、`GrammarMatcherAcceptsAllTokens`、`FilterDraftTokensWithGrammarMatcher`、`ApplyGrammarMaskDisabledTest`、`ApplyGrammarMaskEnabledTest`、`UpdateGrammarStateTest` 及配套参数 —— `sampler_test.cpp`、`trie_generator_test.cpp`。
- 测试适配：`executor_infer_request_test.cpp` 中 `MainLayersSamplerEnablesGrammarDisablesMtp` → `MainLayersSamplerDisablesMtp`、`MtpDraftSamplerFlipsFlags` → `MtpDraftSamplerFlipsFlag` 更名，并移除对 `apply_grammar_constraint` 的断言。

保留项（不在本次范围）：

- `csrc/utils/grammar_matcher.{h,cpp}`、`csrc/utils/grammar_backend.{h,cpp}` 及 `csrc/utils/nvidia/grammar_*`：`GrammarMatcherWrapper` 仍被 `GrammarStructuredGenerator` 内部使用，属有效代码。
- `StructuredGenerator` 全链路及 `csrc/runtime/structured_generation/README.md` 描述的 strict function calling 链路保持不变。
- `Sampler::ApplyTokenBitmaskSelective`：底层 bitmask 应用算子保留，供后续 StructuredGenerator 接入 logits 屏蔽时复用。

行为不变：主生成链路已不触发被删代码，删除后运行行为无变化；采样语义、投机解码（PTP / Trie）draft token 过滤语义、结构化输出端到端结果均应保持与删除前一致。

验收：编译通过（`DISABLE_GENERATE_TRITON_KERNEL=1 cmake --build build -j`，无 grammar 相关符号缺失或未定义引用）；单测通过（`sampler_test`、`trie_generator_test`、`grammar_test`、`xgrammar_generator_test`、`executor_infer_request_test`）；结构化生成端到端回归通过（`PYTHONPATH=python pytest -q python/tests/test_xgrammar_request_converter.py`，覆盖 JSON Schema / Regex / EBNF / Structural Tag 四类约束在非流式与流式下的输出合法性）；投机解码 + 结构化输出组合场景回归通过，确认 draft token 过滤仍由 `structured_generator` 正确终止；代码检索 `rg "grammar_matcher|apply_grammar_constraint|GrammarOutput|ApplyGrammarMask|UpdateGrammarState" csrc/` 仅剩保留项（现场已复核：仅命中 `utils/grammar_matcher.*`、`utils/nvidia/grammar_*`、`utils/grammar_test.cpp` 及 `structured_generation/` 内部，无 `grammar_output`/CMake 残留引用）。

遗留风险（合入前确认）：

- ~~编译期残留赋值~~（已解除：`90448c2b` 已删除 `executor_infer_request.cpp:153-154`，r1 风险 #1 关闭）。
- **回滚语义**：本次同步移除 `SyncRecomputeRequest` 中对 `structured_generator` 的 rollback 分支。若 recompute 场景下结构化约束状态不再回滚，需确认重算后 matcher 状态与已生成 token 仍保持一致，避免约束漂移；如确需保留回滚，应改为通过 StructuredGenerator 接口实现而非删除。
- **显存释放**：`device_vocab_mask_` 删除后，`enable_xgrammar=true` 时不再预留 vocab mask 显存，需确认 StructuredGenerator 链路自有 bitmask 缓冲（ModelSampler 侧 `vocab_size_` / `bitmask_stride_`），无依赖 Sampler 该缓冲的隐式假设。
- **文档滞后**：`ai_docs/code_wiki/5.2 / 5.3 / 5. 执行器与采样解码.md` 仍描述 `Request::grammar_matcher`、`Sampler::ApplyGrammarMask`、`UpdateGrammarState` 等已删符号；`docs/design/grammar/remove-grammar-matcher-dead-code.md` 引用重定基前旧 hash `b6034cc9` 且其「残留赋值」章节已成历史。均属知识库更新事项，不阻塞本提交。

关联材料：TAPD 抓取维持 degraded（内网鉴权超时，同 r1）；需求背景以提交 diff、`docs/design/grammar/remove-grammar-matcher-dead-code.md` 与 `csrc/runtime/structured_generation/README.md` 为准。

**结论：清理旧 Grammar Matcher 直连链路的全部死代码，使代码与文档统一以 StructuredGenerator 为唯一结构化生成接入点，降低维护成本并避免误用；r1 标记的编译期残留已在 `90448c2b` 内连带删除，无阻塞项。**
