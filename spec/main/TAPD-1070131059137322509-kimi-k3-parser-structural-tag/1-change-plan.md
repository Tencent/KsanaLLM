### A. 问题分析与方案总述【必填】
- 问题分析：Kimi-K3 的 XTML direct-token 编码、Reasoning/Tool Parser、OpenAI Chat Completions 编排、Structural Tag 构建与 C++ XGrammar 执行链已经落在当前分支，核心行为不是本轮重做对象。代码调研发现的实际缺口在验收层：当前没有测试直接调用 `normalize_kimi_k3_tool_messages()` 或 `apply_kimi_k3_chat_template()`，也没有 Kimi-K3 专属用例从 Serving 的流式/非流式入口验收 Reasoning Parser 与 Tool Parser 的组合结果。已有 Structural Tag builder、请求转换和 C++ matcher 用例覆盖较完整，应作为基线复用而不是复制。
- 方案总体思路：按“冻结当前行为基线、补齐缺失验收、跑完整回归”实施。Phase A 新增纯文本 encoding/history 单测，并在请求转换测试中补齐 Kimi-K3 专属的 `none/auto/省略/required/named` 约束启用矩阵；Phase B 新增使用显式 `kimi_k3` Parser 配置的流式/非流式 Serving 单测，比较最终 reasoning/content/tool_calls 语义并确认 XTML 标记不泄漏；Phase C 复跑现有 Python builder/parser/converter 测试和 C++ transport/compiler/matcher 目标。核心源码默认不改，只有新增用例证明当前实现偏离 `0-clarification.md` 时，才允许在本计划列出的函数内做最小修正并在 coding snapshot 记录原因。该方案使用合成 XTML 与 fake tokenizer/output，符合“不依赖真实模型、不做性能压测”的验收边界。

### B. 代码定位【必填】

#### Phase A：协议、编码与请求约束验收
- `python/openaiapi/encoding_kimi_k3.py` — 保持 direct-token 和历史 tool result 归一化为行为基线；若新增用例暴露偏差，仅修正纯文本路径 — 涉及函数/接口：`normalize_kimi_k3_tool_messages(messages) -> list[dict[str, Any]]`、`_apply_k3_thinking_kwargs(kwargs, reasoning_effort)`、`apply_kimi_k3_chat_template(...) -> list[int]`
- `python/openaiapi/openai_protocol.py` — 保持 OpenAI 请求边界及省略 `tool_choice` 时随 tools 默认到 `auto` 的语义 — 涉及接口：`FunctionDefinition.strict`、`ChatCompletionRequest.tool_choice`、`ChatCompletionRequest.parallel_tool_calls`、`ChatCompletionRequest.check_tool_usage()`
- `python/openaiapi/tool_parsers/structural_tag.py` — 保持统一约束资格判断：`none` 禁用，`auto`/省略仅 strict tool 存在时启用，`required`/named 始终使用模型原生约束 — 涉及函数：`uses_model_tool_structural_tag()`、`build_model_tool_structural_tag()`、`_resolve_structural_tag_model()`
- `python/openaiapi/kimi_k3_structural_tag.py` — 保持 Kimi-K3 本地 XTML Structural Tag builder；grammar 所用 marker 与属性转义就地放在该文件，不另设 `kimi_k3_protocol.py`；每个 tool 的 `strict` 只决定 arguments 是否嵌入 Schema，`parallel_tool_calls=false` 收敛到单次调用 — 涉及函数：`_strict_arguments_format()`、`_tool_arguments_format()`、`build_kimi_k3_auto_tool_call_structural_tag()`、`build_kimi_k3_tool_structural_tag()`、`dumps_structural_tag()`
- `python/openaiapi/request_converter.py` — 保持模型工具 Structural Tag 在单个 sampling config 中的选择与透传，不同时落入 JSON/Regex/Grammar — 涉及函数：`RequestConverter._build_sampling_config()`、`RequestConverter._get_model_tool_structural_tag()`、`RequestConverter._get_guided_json_from_tool()`
- `python/tests/test_kimi_k3_encoding.py` — 新建纯文本验收文件：覆盖 opaque tool-call ID 重排、`name:index` 兼容别名、无法解析结果块原序保留且输入不被修改，以及 chat template 直接返回 token IDs、thinking 开关/effort 与 tools 参数透传；不加入任何多模态用例
- `python/tests/test_xgrammar_request_converter.py` — 在现有 Kimi-K3 positive cases 旁增加紧凑的专属约束矩阵，补 `none + strict`、`auto/省略 + 全 non-strict` 不启用，以及 `auto/省略 + strict` 启用；复用已有 required/named/mixed-strict/legacy 回归用例，避免重复 builder 结构断言

#### Phase B：Parser 与 Chat Completions 组合验收
- `python/openaiapi/reasoning/kimi_k3_reasoning_parser.py` — 保持 think/response 拆分、多 token think-end 检测和不完整标记缓冲 — 涉及接口：`KimiK3ReasoningParser.get_engine_think_end_token_ids()`、`extract_reasoning_content()`、`extract_reasoning_content_streaming()`、`is_reasoning_end()`、`extract_content_ids()`
- `python/openaiapi/tool_parsers/kimi_k3_tool_parser.py` — 保持 typed arguments、截断 tools channel、流式完整 call 提交与稳定 `name:index` ID — 涉及接口：`KimiK3ToolParser.adjust_request()`、`extract_tool_calls()`、`extract_tool_calls_streaming()`
- `python/openaiapi/openai_adapter.py` — 保持 Kimi-K3 Chat Completions 直接消费 token IDs，不将 XTML 字符串二次 tokenize — 涉及函数：`KsanaOpenAIServing._preprocess_chat()`
- `python/openaiapi/serving_chat.py` — 使用显式 Parser 配置验收每个 choice 独立 parser 状态、Structural Tag 请求进入共享 ToolParser 路径以及 full/stream 输出一致 — 涉及函数：`KsanaOpenAIServingChat._init_parsers()`、`create_chat_completion()`、`_chat_completion_stream_generator()`、`_chat_completion_full_generator()`、`_uses_model_structural_tag()`
- `python/ksana_llm/arg_utils.py`、`python/ksana_llm/ksana_service.py` — 保持部署契约为显式 `--tool-call-parser kimi_k3 --reasoning-parser kimi_k3 --enable-auto-tool-choice`，不得恢复基于模型类型的自动配置 — 涉及接口：`EngineArgs.from_command_line()`、`LLMService._get_think_end_token_ids()`、`LLMService.initialize()`
- `python/tests/test_kimi_k3_serving.py` — 新建最小 fake tokenizer/engine-output fixture，并通过显式 `OpenAIConfig(tool_call_parser="kimi_k3", reasoning_parser="kimi_k3", enable_auto_tool_choice=True)` 初始化语义；覆盖 direct-token preprocess、非流式 reasoning + content + tool calls、流式跨 chunk 聚合后的等价结果、choice 间状态隔离，以及 `tool_choice=none` 不进入自动 tool-call 解析；不恢复已删除的自动模型识别和多模态测试
- `python/tests/test_kimi_k3_reasoning_parser.py`、`python/tests/test_kimi_k3_tool_parser.py` — 复跑现有完整/截断/流式标记与 typed argument 用例；只有新增 Serving 验收发现基类编排差异时才补相邻回归，不重写现有 Parser 测试

#### Phase C：约束传输与 C++ 执行回归
- `python/ksana_llm/ksana_engine.py`、`csrc/torch_op/serving_op.cpp` — 验收 `GenerationConfig.structural_tag` 到 pybind `SamplingConfig.structural_tag` 的赋值 — 涉及函数/接口：`KsanaLLMEngine._build_generator_config()`、`KsanaLLMEngine._build_python_input()`、`SamplingConfig.structural_tag` pybind field
- `csrc/utils/request.h`、`csrc/utils/request.cpp` — 保持四类约束互斥，并将启用的 `structural_tag` 选为 `StructuredConstraintType::STRUCTURAL_TAG` — 涉及接口：`SamplingConfig`、`SamplingConfig::VerifyArgs()`、`ApplyStructuredGeneratorConfig()`、`Request::Request(...)`
- `csrc/runtime/schedule_output.cpp`、`csrc/pd_v2/wire/sampling_config_wire.h`、`csrc/pd_v2/decode/pd_v2_decode_hook.cpp` — 保持普通调度 IPC 与 PD v2 wire 对 `structural_tag`、`enable_structured_output`、`enable_thinking` 的无损传输 — 涉及函数/接口：`SerializeSamplingConfig()`、`DeserializeSamplingConfig()`、`SamplingConfigWire`、`PdV2DecodeHook::MakeWireSamplingConfig()`
- `csrc/runtime/structured_generation/structured_generator_interface.h`、`csrc/runtime/structured_generation/structured_generator_factory.cpp` — 保持 Structural Tag 为完整状态机且不叠加 legacy `ReasoningStructuredGenerator` — 涉及接口：`StructuredConstraintType::STRUCTURAL_TAG`、`StructuredGeneratorConfig`、`StructuredGeneratorFactory::CreateGenerator()`
- `csrc/runtime/structured_generation/xgrammar/xgrammar_structured_generator_creator.h`、`csrc/utils/nvidia/grammar_backend_nvidia.cpp` — 保持 Structural Tag 经 XGrammar 编译并创建 matcher — 涉及函数：`GrammarGeneratorCreator::CreateGenerator()`、`GrammarBackendNvidia::CompileStructuralTag()`、`GrammarBackendNvidia::CreateMatcher()`
- `csrc/runtime/generation_controller.cpp` — 保持 generator 创建、token accept、bitmask/rollback/reset/completed 生命周期由共享 controller 与 generator 接口管理 — 涉及函数：`GenerationController::CreateGenerators()`、`UpdateGenerationState()`、`UpdateStructuredGeneratorState()`
- `cmake/external/xgrammar.cmake` — 保持 `GIT_TAG v0.2.5`；本 Spec 不升级依赖版本
- `csrc/utils/request_test.cpp`、`csrc/utils/grammar_test.cpp`、`csrc/runtime/structured_generation/xgrammar/xgrammar_structured_generator_test.cpp`、`csrc/runtime/generation_controller_test.cpp`、`csrc/runtime/schedule_output_test.cpp`、`csrc/pd_v2/wire/prefill_request_wire_test.cpp`、`csrc/pd_v2/decode/pd_v2_decode_hook_test.cpp` — 不预设新增 C++ 代码；构建并执行既有互斥、constraint type、编译、matcher 生命周期、reasoning bypass 和 transport round-trip 用例，失败时再按对应生产函数最小修正

### C. 调用链影响【必填】
- `normalize_kimi_k3_tool_messages()` — 调用方：`apply_kimi_k3_chat_template()`；其输出直接成为 tokenizer chat template 的 conversation，影响历史 tool result 的 `tool`/`index` 与顺序
- `apply_kimi_k3_chat_template()` — 调用方：`KsanaOpenAIServing._preprocess_chat()`；后者把返回的 `list[int]` 直接写入 engine prompt，字符串返回才会进入通用 tokenization 分支
- `KimiK3ReasoningParser` / `KimiK3ToolParser` — 调用方：分别通过 `ReasoningParserManager` / `ToolParserManager` 字符串注册，由 `KsanaOpenAIServingChat._init_parsers()` 按显式 CLI 配置解析；实例随后分别被 full/stream generator 使用
- `EngineArgs.tool_call_parser`、`EngineArgs.reasoning_parser`、`EngineArgs.enable_auto_tool_choice` — 调用方：`EngineArgs.from_command_line()` 写入，`LLMService.initialize()` 构造 `OpenAIConfig`，最终控制 `_init_parsers()`；模型 `architectures/model_type` 不在该调用链中
- `uses_model_tool_structural_tag()` — 调用方：`build_model_tool_structural_tag()` 与 `KsanaOpenAIServingChat._uses_model_structural_tag()`；两处共用同一资格判断，分别控制请求约束和响应解析路由，必须保持矩阵一致
- `build_model_tool_structural_tag()` — 调用方：`RequestConverter._get_model_tool_structural_tag()` → `_build_sampling_config()` → `convert_chat_completion()/convert_to_ksana_format()`；结果写入单个 `sampling_config.structural_tag`
- `SamplingConfig.structural_tag` — 调用方/消费者：Python `KsanaLLMEngine._build_python_input()` 经 `serving_op.cpp` pybind 写入 C++，随后由 `Request` 构造、`schedule_output.cpp` IPC 及 PD v2 `SamplingConfigWire` 消费；任一传输字段遗漏都会使远端请求退化为无约束
- `ApplyStructuredGeneratorConfig()` — 调用方：两个 `Request` 构造函数；将 sampling 字段投影为 `StructuredGeneratorConfig`，由 `GenerationController::CreateGenerators()` 交给 `StructuredGeneratorFactory::CreateGenerator()`
- `GrammarGeneratorCreator::CreateGenerator()` — 调用方：`StructuredGeneratorFactory` 注册项；Structural Tag 分支调用 `GrammarBackendNvidia::CompileStructuralTag()`，生成器再由 `GenerationController` 和采样流程执行 accept/bitmask/state update
- `KimiK3ReasoningParser.get_engine_think_end_token_ids()` — 调用方：`LLMService._get_think_end_token_ids()` 与 Serving parser 初始化；多 token 边界经 `VocabInfo.think_end_token_ids` 和 executor-runtime IPC 传入共享 Structured Generation，不能退化为单 token 假设

### E. 测试要点【必填】
- T01（unit）：新增 `python/tests/test_kimi_k3_encoding.py` 验证纯文本历史消息归一化与 direct token IDs；复跑 `test_kimi_k3_reasoning_parser.py`、`test_kimi_k3_tool_parser.py` 的非流式 reasoning/response、typed arguments、多个/截断 tool calls。通过条件：OpenAI 字段和值、调用 ID/顺序正确且结果不含 XTML wrapper。
- T02（unit）：复跑 `test_streaming_does_not_leak_partial_think_markers`、`test_streaming_holds_partial_response_marker`，并在新增 `test_kimi_k3_serving.py` 用逐字符或刻意切分 marker 的累计 token 输出比较 full/stream 聚合结果。通过条件：半个 marker 不提前发出，无 token IDs 时仍不泄漏控制标记，最终语义一致。
- T03（unit）：在 `test_xgrammar_request_converter.py` 增加 Kimi-K3 专属 negative matrix，并在 Serving 用例覆盖 `tool_choice=none`。通过条件：`none` 以及 `auto`/省略 + 全 non-strict 均无 `structural_tag/json_schema/enable_structured_output`，且 Serving 不调用自动 Tool Parser。
- T04（unit）：复跑 `test_kimi_k3_auto_keeps_non_strict_tool_schema_unconstrained` 与 `test_auto_non_strict_tool_body_is_schema_unconstrained`。通过条件：auto + mixed-strict 生成可选 Structural Tag，strict tool body 含 Schema，non-strict tool body 仅受 XTML 边界约束。
- T05（unit）：复跑 `test_kimi_k3_required_uses_native_xtml_without_strict`、`test_kimi_k3_named_choice_filters_unselected_tools` 和 builder 对应用例。通过条件：required/named 即使无 strict tool 也生成 Kimi-K3 原生 tag；required 至少一次调用，named 只保留目标 tool。
- T06（unit）：复跑 `test_named_choice_rejects_tool_that_was_not_declared`、OpenAI request named validation 与 `test_strict_non_object_parameters_fail_closed`。通过条件：未知 named tool 和无法表达为 object arguments 的 strict parameters 均明确报错，不产生放宽后的约束。
- T07（unit）：复跑 `test_parallel_false_allows_exactly_one_of_multiple_tools`，并对 true/省略保留 star/multi-call 结构做相邻断言。通过条件：false 仅允许一个候选 call，true/省略允许多个且顺序稳定。
- T08（unit）：复跑 `test_strict_union_schema_creates_typed_argument_variants`、`test_strict_local_ref_preserves_root_definitions` 及必填/additionalProperties cases。通过条件：联合类型生成正确 XTML type 分支，本地 `$ref` 根定义保留，序列化 JSON 可被解析。
- T09（unit）：复跑 `test_xgrammar_request_converter.py` 的 JSON/Regex/Grammar/Structural Tag 透传与优先级用例，以及 `utils_test` 中 `RequestTest.StructuredOutputConstraintsAreMutuallyExclusive`、`CrossNodeReqIdCtorStructuredConstraintTypes`。通过条件：Python 每次只写一个约束字段，C++ 对人工同时设置多个字段返回 `RET_INVALID_ARGUMENT`，Structural Tag 被选为正确 constraint type。
- T10（unit，CUDA）：运行 `grammar_test` 的 `CompileAllConstraintTypesTest`/`CompileModelToolStructuralTagTest` 与 `xgrammar_generator_test` 的 Kimi-K3、token-aware、invalid tag、accept/bitmask/rollback/reset/completed 用例。通过条件：XGrammar v0.2.5 可编译合法 tag、拒绝非法 tag，matcher 生命周期断言全部通过。
- T11（unit）：运行 `generation_controller_test` 的 `StructuralTagBypassesLegacyReasoningWrapper`、`WrapsOrdinaryGrammarButNotStructuralTag` 及多 token reasoning boundary 用例。通过条件：Structural Tag generator 不被 legacy reasoning wrapper 包裹，普通约束行为不变，thinking 开关和多 token 边界状态正确。
- T12（unit/regression）：运行全部 Kimi-K3 Python 文件、`test_xgrammar_request_converter.py`，并构建/运行 `utils_test`、`grammar_test`、`xgrammar_generator_test`、`generation_controller_test`、`schedule_output_test`、`pd_v2_wire_test`、`pd_v2_decode_hook_test`。通过条件：所有相关目标成功构建且用例通过；非 Kimi-K3 parser、JSON/Regex/Grammar、schedule/PD transport 无回归。真实模型 E2E、非 NVIDIA 后端与性能指标明确不作为通过条件。

### F. 灰度回滚【真实无变更时整节删除】
- 灰度：仅在 Kimi-K3 服务实例显式配置 `--tool-call-parser kimi_k3 --reasoning-parser kimi_k3 --enable-auto-tool-choice`，先用合成请求覆盖 `none/auto/required/named` 和 mixed-strict，再扩大流量；不得用模型类型自动推断 Parser。
- 配置级回滚：移除 `kimi_k3` 的 tool/reasoning parser 参数并关闭 `--enable-auto-tool-choice`，请求即回到不启用 Kimi-K3 自动解析和工具 Structural Tag 的路径；该操作无持久化数据或迁移恢复。
- 代码级回滚：若新增测试暴露的最小修正造成回归，优先只回退该修正并保留验收用例；若必须撤销整条能力，则成组回退 Kimi-K3 encoding/parser/Serving、Structural Tag builder/transport 与 XGrammar v0.2.5 接入，避免 Python 仍发送 C++ 无法消费的 constraint type。
- 测试变更本身不改变运行时行为；如 fixture 与真实接口漂移，应修正 fixture 或暂时回退对应测试提交，不以删除失败用例掩盖生产行为偏差。

### G. 风险待办【必填，可为空】
- direct-token 历史风险：Kimi-K3 special tokens 若先渲染成字符串再走通用 tokenizer，会发生控制标记二次切分；新增 encoding/Serving preprocess 用例必须直接断言 `prompt_token_ids`，不能只比较 decode 后文本。
- 配置历史风险：commit `40328fe0` 曾引入基于模型信息的 Kimi-K3 Parser 自动配置，commit `7b9d7abe` 已移除；恢复旧 Serving fixture 时必须改成显式 Parser 配置，不能复活自动检测。
- 术语混淆风险：`tools[i].function.strict`、`response_format.json_schema.strict` 与 `GrammarBackendNvidia::CompileJSONSchema(... strict_mode=true)` 是三个独立概念；任何修正不得把 API strict 值透传为全局 XGrammar compiler policy。
- 覆盖恢复风险：历史 `test_kimi_k3_encoding.py`/`test_kimi_k3_serving.py` 同时包含已删除接口、自动模型识别和多模态用例，不能整文件机械恢复；只重建本 Spec 范围内的纯文本与显式配置 cases。
- 协议边界风险：流式输出可在任意 XTML marker 中间切片，且 token IDs 可能缺失；Serving 组合测试必须验证 parser state 隔离和最终 flush，不能只调用单个 parser 的 happy path。
- 依赖风险：XGrammar v0.2.5 不内置 Kimi-K3 模板，本地 builder 与该版本共同构成契约；本需求禁止顺带升级 XGrammar，未来升级需重新跑 builder JSON 与真实 C++ compiler 用例。
- 验收残余风险：合成 XTML 与 fake engine output 不证明真实 Kimi-K3 在任意 prompt 下都稳定遵循协议；本 Spec 已明确接受这一残余风险，并排除真实模型 E2E、非 NVIDIA 后端和性能压测。
- 调研证据限制：仓库没有可用的 `graphify-out/graph.json`，且缺少作为 first-party scope 真源的 `.graphifyignore`；未擅自修改图谱策略，本计划的调用链结论来自当前源码反搜和 Git 历史，`/ai-review` 仍需按实际 diff 再做一次反向调用核对。

### Env 执行环境提示【必填，本项目新增】
- 本次改动能否在编码环境内做语法/类型级自检？能。当前环境有 Python 3.10 pytest、CMake、`/usr/local/cuda/bin/nvcc`，现有 `build/CMakeCache.txt` 为 `WITH_CUDA=ON`、`WITH_STANDALONE_TEST=ON`。
- 是否涉及需要容器内才能验证的行为（如依赖运行时环境、外部服务、GPU 等）？C++ XGrammar compiler/matcher 需要 NVIDIA/CUDA；当前编码环境可见 8 张 NVIDIA H20 且已有部分测试二进制，因此可本地自检，但工作流中的正式独立 compile→unit 结论仍由后续 `/ai-verify` 产出。TAPD、真实模型和外部服务均不需要。
- 建议的验证范围（增量单测目标）：`python/tests/test_kimi_k3_encoding.py`、`test_kimi_k3_reasoning_parser.py`、`test_kimi_k3_tool_parser.py`、`test_kimi_k3_structural_tag.py`、`test_kimi_k3_serving.py`、`test_xgrammar_request_converter.py`；C++ 目标 `utils_test grammar_test xgrammar_generator_test generation_controller_test schedule_output_test pd_v2_wire_test pd_v2_decode_hook_test`。
- 是否预判需要集成测试：否。新增 Serving 用例通过 fake tokenizer/engine output 在进程内覆盖编排，属于单元测试；本 Spec 明确不要求真实模型 E2E。后续 `/ai-verify` 仍应全自动完成相关 C++ 目标构建与 unit 执行，并如实记录未运行集成测试。
