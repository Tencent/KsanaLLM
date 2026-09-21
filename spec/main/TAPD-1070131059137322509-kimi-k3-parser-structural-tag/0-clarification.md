---
spec_version: "1"
spec_type: change
id: "1070131059137322509"
status: draft
subdomain: main
cross_subdomains: []
complexity: XL
work_type: feature
---

### A. 工作类型（work_type）【必填，先于目标】
`feature` - 功能实现（新增能力/配置/对外行为）

### B. 目标（goal）
当前分支已经实现 Kimi-K3 Parser 支持，但缺少一份与实现对齐的 Spec 作为范围说明和验收基线。本 Spec 回溯描述 Kimi-K3 的 XTML Chat 编解码、Reasoning Parser、Tool Parser，以及它们在 OpenAI Chat Completions 流式/非流式 Serving 中的组合行为。

同时验收 Function Calling 的生成约束链路：Python 层根据 `tool_choice`、`tools[].function.strict` 和 `parallel_tool_calls` 构建 Kimi-K3 原生 Structural Tag，经请求转换透传至 C++ Structured Generation，并由固定版本 XGrammar v0.2.5 编译和执行 token bitmask 约束。

**以当前实现为正确基线，完整验收 Kimi-K3 Function Calling Parser 与 Structural Tag 从请求构建、约束生成到 OpenAI 响应解析的闭环。**

### C. 非目标（non_goals）
- 不纳入多模态输入、图片占位符或多模态 Prompt 处理能力
- 不纳入 Kimi-K3 模型算子、模型结构、权重加载或推理精度
- 不新增或调整 Kimi-K3 以外模型的 Parser 协议
- 不覆盖 Chat Completions 以外的 Completion、Embedding、Responses 等 API
- 不支持或验收非 NVIDIA 平台上的 Structural Tag 编译与 bitmask 执行
- 不要求使用真实 Kimi-K3 模型完成端到端推理验收
- 不进行吞吐、时延、显存占用等性能压测

### D. 影响面（impact_surface）
- `python/openaiapi/encoding_kimi_k3.py`：Kimi-K3 XTML Chat 编码
- `python/openaiapi/reasoning/kimi_k3_reasoning_parser.py`、`python/openaiapi/tool_parsers/kimi_k3_tool_parser.py`：Reasoning、正文与 tool calls 的流式/非流式解析；typed argument 解码留在 tool parser
- `python/openaiapi/kimi_k3_structural_tag.py`、`python/openaiapi/tool_parsers/structural_tag.py`：Kimi-K3 本地 Structural Tag builder、grammar 所用 XTML marker 与属性转义、模型路由和 strict/mixed-strict 约束选择
- `python/openaiapi/openai_adapter.py`、`python/openaiapi/serving_chat.py`、`python/openaiapi/request_converter.py`、`python/openaiapi/openai_protocol.py`：Chat Prompt 构造、Parser 编排、响应转换和 Structural Tag 请求透传
- `python/ksana_llm/arg_utils.py`、`python/ksana_llm/ksana_engine.py`、`python/ksana_llm/ksana_service.py`：Kimi-K3 Parser 与自动工具选择的服务配置接入
- `csrc/utils/request.cpp`、`csrc/runtime/structured_generation/`、`csrc/utils/nvidia/grammar_backend_nvidia.cpp`：约束互斥校验、Structural Tag generator 创建、XGrammar 编译和 matcher 生命周期
- `cmake/external/xgrammar.cmake`：XGrammar 版本固定为 v0.2.5
- `python/tests/test_kimi_k3_reasoning_parser.py`、`python/tests/test_kimi_k3_tool_parser.py`、`python/tests/test_kimi_k3_structural_tag.py`、`python/tests/test_xgrammar_request_converter.py` 及 C++ Grammar/Structured Generator 测试：本 Spec 的主要验收证据

按新增外部协议/数据格式且影响六个以上模块这一维度，本需求复杂度定为 `XL`。

### E. 行为不变量（invariants）
- Kimi-K3 XTML 中的 think、response、tools、call 和 argument 控制标记只用于 Prompt/模型输出协议；OpenAI 响应只暴露拆分后的 `reasoning_content`、`content` 和 `tool_calls`，不得泄漏完整或被切碎的 XTML 控制标记
- 同一合法模型输出在流式和非流式路径中必须得到语义一致的 reasoning、正文、工具名、调用顺序和 JSON arguments；流式分片跨越控制标记时必须先缓冲到可判定，不能提前发送半个标记
- `tool_choice=none` 不创建工具 Structural Tag，也不触发 Serving 的自动 tool-call 解析；普通文本生成与非工具响应行为保持不变
- `tool_choice=auto` 或未显式指定时，只有至少一个已声明 tool 设置 `strict=true` 才启用 Structural Tag；模型仍可选择普通文本或工具调用
- `tool_choice=required` 和 named choice 始终使用 Kimi-K3 原生 Structural Tag，即使候选 tool 均为非 strict；`required` 强制至少一次已声明工具调用，named choice 只允许指定且已声明的工具
- `strict=true` 只对该 tool 的 arguments 施加 JSON Schema 约束；mixed-strict tools 中显式非 strict 的 tool 仍受 XTML 协议边界约束，但其 arguments 不受声明 Schema 约束
- `parallel_tool_calls=false` 时单次输出最多包含一个 tool call；为 true 或未指定时允许协议支持的多个调用，并保持稳定的调用顺序与 ID
- JSON Schema、Regex、Grammar 与 Structural Tag 每个请求最多启用一种；工具 Structural Tag 生效时优先于旧的通用 JSON tool wrapper，并由 Structural Tag 自身覆盖 reasoning、正文和 tool-call 状态机
- Kimi-K3 接入不得改变其他已注册 Tool Parser、Reasoning Parser，以及不使用 Structural Tag 请求的既有行为

### F. 功能分支（functional_branches）
- Kimi-K3 Chat 消息、历史 tool call/tool result 和生成提示被编码为 tokenizer 可消费的 XTML token 序列；thinking 开启与关闭均能正确切分 response
- 非流式输出同时覆盖纯正文、reasoning + 正文、正文 + 单个/多个 tool call，以及截断外层 tools channel 时已完整调用的保留和未完整调用的丢弃
- 流式输出覆盖 think/response/tools/call/argument 标记跨 chunk 或缺少 token id 的分片，不泄漏未判定的标记前缀
- `tool_choice` 分别覆盖 `none`、`auto`、省略、`required` 和 named；named 指向未声明工具时明确拒绝请求/构建约束
- `auto + 全部非 strict` 保持生成无约束；`auto + strict` 可在普通文本和工具调用之间选择；`required/named + 非 strict` 仍强制 Kimi-K3 XTML 工具协议
- strict 参数覆盖对象属性、必填项、联合类型和本地 `$ref`；strict 参数根节点不是 object 等无法安全表达的 Schema 时 fail closed
- mixed-strict tools 分别使用受 Schema 约束和仅受 XTML 边界约束的 argument body；`parallel_tool_calls=false` 将工具分支收敛为恰好一个调用
- Structural Tag 从 OpenAI 请求转换到 `sampling_config.structural_tag`，经 C++ constraint type 选择进入 `CompileStructuralTag()`，并支持 matcher 的 accept、bitmask、rollback、reset 和 completed 状态
- 与显式 `response_format`、legacy `structured_outputs`、Regex/Grammar 等约束冲突时，遵守单请求单约束规则；非 Kimi-K3 Parser 继续沿用各自既有 Structural Tag 或 legacy JSON 路径
- `enable_xgrammar=false` 或非 NVIDIA 构建不宣称具备 Structural Tag 编译/bitmask 能力，Parser 的纯 CPU 测试仍可独立执行

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: 非流式解析 Kimi-K3 reasoning、response、typed arguments 和多个 tool calls
  expect: 输出字段与 arguments JSON 正确，XTML wrapper 被剥离，调用 ID 与顺序稳定
  covers: XTML 编解码分支、流式/非流式一致性不变量
  check_type: unit
  check_id: `test_kimi_k3_reasoning_parser.py`、`test_kimi_k3_tool_parser.py`
- id: T02
  scenario: think/response/tools 标记被拆到多个流式 chunk，或解析输入没有 token ids
  expect: 未完整标记被缓冲，最终增量不包含 XTML 控制标记，reasoning/content/tool_calls 与非流式结果一致
  covers: 流式分片分支、控制标记不泄漏不变量
  check_type: unit
  check_id: `test_streaming_does_not_leak_partial_think_markers`、Structural Tag streaming tests
- id: T03
  scenario: `tool_choice=none` 与 `auto + 全部非 strict tools`
  expect: 不生成 `sampling_config.structural_tag` 或 legacy JSON 工具约束，Serving 不进入自动 tool-call 解析
  covers: none/auto 功能分支、无约束不变量
  check_type: unit
  check_id: `test_auto_without_strict_keeps_generation_unconstrained` 及 Serving 请求转换测试
- id: T04
  scenario: `auto` 中同时声明 strict 与 non-strict tools
  expect: 创建可选工具调用的 Kimi-K3 Structural Tag；strict tool 的 arguments 使用其 Schema，non-strict tool 的 arguments 为 Schema-unconstrained body
  covers: auto + strict、mixed-strict 功能分支
  check_type: unit
  check_id: `test_kimi_k3_auto_keeps_non_strict_tool_schema_unconstrained`
- id: T05
  scenario: 非 strict tools 分别使用 `required` 和合法 named choice
  expect: 两种请求都启用 Kimi-K3 原生 XTML Structural Tag；required 至少一次调用，named 仅保留指定 tool
  covers: required/named 功能分支、strict 仅约束参数不变量
  check_type: unit
  check_id: `test_kimi_k3_required_uses_native_xtml_without_strict`、`test_kimi_k3_named_choice_filters_unselected_tools`
- id: T06
  scenario: named choice 指向未声明工具，或 strict tool 的 parameters 根节点无法按 object arguments 表达
  expect: 约束构建明确报错，不静默放宽为不受约束的调用
  covers: named 失败分支、strict fail-closed 分支
  check_type: unit
  check_id: `test_named_choice_rejects_tool_that_was_not_declared`、`test_strict_non_object_parameters_fail_closed`
- id: T07
  scenario: 多个候选 tools 且 `parallel_tool_calls=false`
  expect: Structural Tag 只允许一次调用；true 或省略时保持多调用能力和顺序
  covers: parallel_tool_calls 功能分支和不变量
  check_type: unit
  check_id: `test_parallel_false_allows_exactly_one_of_multiple_tools`
- id: T08
  scenario: strict Schema 含联合类型、本地 `$ref`、必填属性与 `additionalProperties=false`
  expect: Kimi-K3 argument tags 保留可用的类型分支和根定义，生成的 Structural Tag 可序列化为合法 JSON
  covers: strict 复杂 Schema 功能分支
  check_type: unit
  check_id: `test_strict_union_schema_creates_typed_argument_variants`、`test_strict_local_ref_preserves_root_definitions`
- id: T09
  scenario: Structural Tag 与 JSON Schema/Regex/Grammar 的请求透传和互斥校验
  expect: 单个约束准确落入对应 sampling config 字段；同时设置多个约束时被拒绝
  covers: 约束透传/冲突功能分支、单请求单约束不变量
  check_type: unit
  check_id: `test_xgrammar_request_converter.py`、`GrammarBackendTest.CompileAllConstraintTypesTest`
- id: T10
  scenario: C++ 使用 XGrammar v0.2.5 编译 Kimi-K3 Structural Tag 并驱动 matcher 生命周期
  expect: Structural Tag generator 创建成功；token acceptance、bitmask、rollback、reset、completed 行为符合约束，非法 tag 编译失败
  covers: C++ CompileStructuralTag/matcher 功能分支
  check_type: unit
  check_id: `GrammarGeneratorCreatorTest.CreateKimiK3StructuralTagGeneratorTest`、`CreateKimiK3TokenAwareStructuralTagGeneratorTest`
- id: T11
  scenario: Structural Tag 覆盖完整输出状态机时与 reasoning generator 组合
  expect: 不再叠加 legacy reasoning wrapper；thinking 开关下均按 Kimi-K3 tag 约束和解析
  covers: reasoning + Structural Tag 分支、完整状态机不变量
  check_type: unit
  check_id: `GenerationControllerTest.StructuralTagBypassesLegacyReasoningWrapper`
- id: T12
  scenario: 运行现有其他模型 Parser/Structural Tag 回归用例及相关目标编译
  expect: 非 Kimi-K3 Parser、JSON/Regex/Grammar 约束与既有生成路径无行为回归，相关 Python/C++ 测试目标可构建
  covers: 兼容性分支、其他 Parser 行为不变量
  check_type: unit

### H. 资源/硬件约束（resource_constraints）
- Python Parser、Structural Tag builder 和请求转换单测可在 CPU 环境执行
- C++ Structural Tag 编译与 matcher/bitmask 验收要求 `enable_xgrammar=true`、固定 XGrammar v0.2.5，并在 NVIDIA/CUDA 构建环境执行；非 CUDA 平台相关用例可能跳过
- 本 Spec 不设置性能硬件、吞吐或时延门槛

### I. 回退方案（rollback）
优先从服务配置中取消 `kimi_k3` 的 `tool_call_parser`/`reasoning_parser` 选择，并关闭自动工具选择，使请求回到不启用 Kimi-K3 自动解析和工具生成约束的路径。若配置级回退不足，再整体回退 Kimi-K3 XTML 编解码、Reasoning/Tool Parser、Structural Tag builder 与 Serving/RequestConverter 透传改动；若 C++ 共享 Structured Generation 出现兼容问题，则连同 Structural Tag constraint type 和 XGrammar v0.2.5 升级一起回退。该功能无数据迁移或持久化状态，回退后无需数据修复。

### J. 风险备注（risk_notes）
- 未使用真实 Kimi-K3 模型做端到端验收；基于合成 XTML 和请求转换的单测无法完全证明真实模型在所有 Prompt 下都稳定输出同一协议
- 复杂 JSON Schema、异常 XTML 和任意流式切片组合空间较大，现有用例只能覆盖代表性联合类型、`$ref`、截断与分片场景，仍可能存在未覆盖边界
- Serving、Reasoning Parser 基类和 C++ Structured Generation 为共享路径，回溯验收必须包含其他 Parser 与其他约束类型的回归，避免 Kimi-K3 专属行为外溢
- XGrammar v0.2.5 未内置 Kimi-K3 模型模板，本仓库维护本地 XTML builder；未来升级 XGrammar 时需重新核对 tag schema、token 边界和本地实现是否仍兼容
- Structural Tag 的 C++ 编译与 bitmask 路径仅在 NVIDIA/CUDA 环境验收，不能据此推断其他后端具备相同能力

### K. 需要人确认的点（待确认清单）
- [x] [BLOCK] TAPD 当前不接入 MCP，无法拉取原始描述 - 已确认先记录 TAPD ID/URL，按会话口述继续，后续如有需要再人工核对
- [x] [BLOCK] `required`/named 是否仅在 strict tool 存在时启用约束 - 已确认不是；两者始终使用原生 Structural Tag，`strict=true` 只额外约束对应 tool 的参数 Schema
- [x] [?] 本 Spec 是否纳入多模态 - 已确认不纳入
- [x] [?] 验收是否要求真实模型 E2E 或性能压测 - 已确认均不要求，以现有 Python/C++ 单测和相关目标编译为准
- [x] [AUTO?] 主子域与复杂度 - 已接受 `main`，并按新增协议且影响六个以上模块定为 `XL`
