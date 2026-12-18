# OpenAI 协议模型与 RequestConverter 对齐 SGLang 方案设计

> 版本：1.1｜更新日期：2026-12-03｜对应任务：KSAN-953（Stage 1）、KSAN-981（Stage 6）、KSAN-1014（上游同步）
> 本文档说明 `python/openaiapi/openai_protocol.py`、`python/openaiapi/request_converter.py` 与 SGLang 协议对齐的最终落地状态。整体架构见 [openaiapi-architecture-design.md](./openaiapi-architecture-design.md)。

## 1. 背景与解决的问题

在向 SGLang 架构对齐过程中，协议模型与请求转换层原先存在以下问题：

1. **类型与别名未对齐**：缺少 SGLang 标准的 `Tool` / `Function` / `ToolChoice` / `ToolChoiceFuncName` 等核心协议类型，结构化标签与思考/工具参数不完整。
2. **默认值与显式 `0` / `False` 语义混淆**：`RequestConverter` 中部分参数使用 `getattr(...) or default`，导致 `temperature=0.0`、`top_p=0.0`、`min_tokens=0`、`ignore_eos=False` 等合法零值/假值被错误覆盖为默认值。
3. **消息体 `TypedDict` 产生一次性迭代器**：`openai.types.chat.ChatCompletionMessageParam` 内部使用 `Iterable[...]` 导致 Pydantic v2 产出消耗后即空的一次性 `ValidatorIterator`。
4. **Legacy `response_format.schema` 与工具 `definitions` 校验缺口**：旧版 `response_format.schema` 传入非 JSON object（或 `schema.properties` 非对象）时会在后续流程报错为 500；工具 schema 仅支持 `$defs`，未透传 legacy `definitions` 或处理嵌套 `$defs`。

## 2. 核心设计（已落地现状）

### 2.1 协议模型与校验契约（`openai_protocol.py`）

```mermaid
flowchart LR
  REQ["ChatCompletionRequest / CompletionRequest"] --> VALID["协议校验与格式归一化<br/>Tool / Function / ToolChoice<br/>set_json_schema (400 拦截)<br/>List[ChatCompletionMessageContentPart]"]
  VALID --> CONV["RequestConverter.convert_to_ksana_sampling_config"]
  CONV --> ENG["Ksana 引擎 sampling_config (含 no_stop_trim / matched_stop)"]
```

- **SGLang 标准工具与选择协议**：提供 `Function`（含 `description`、`defer_loading`、`_key_order`）、`Tool`、`ToolChoiceFuncName`、`ToolChoice`，以及 `StructuresResponseFormat` / `LegacyStructuralTagResponseFormat`；使用 `StrictBool` 约束 `Function.strict`。
- **Legacy `response_format.schema` 400 校验（同步 SGLang `#53448`）**：`ChatCompletionRequest.set_json_schema` 显式检查 `schema` 及 `schema.properties` 必须为 JSON object（`dict`），否则抛出 `ValueError` 返回 HTTP 400；空 `{}` schema 允许正常转为 `json_schema`。
- **消息体 Pydantic `BaseModel` 化（Stage 6 / `KSAN-981`）**：`ChatCompletionRequest.messages` 已全面迁移至 `Union[ChatCompletionMessageGenericParam, ChatCompletionMessageUserParam]` 与 `List[ChatCompletionMessageContentPart]`（含 Ksana 扩展 `ImageEmbedsPart`、`RefusalPart`、`AnthropicImagePart` 及无 `type` 媒体归一化），移除旧 `ValidatorIterator` 过渡补丁；`utils.py` 提供 `message_to_dict()` / `messages_to_dicts()` 统一转出边界。
- **推理与响应扩展字段**：对齐 `PromptTokensDetails`、`CompletionTokensDetails`、`FunctionResponse`、`matched_stop`、`prompt_token_ids`、`response_token_ids`、`meta_info` 等；保留无副作用的 Pydantic 原生序列化行为。

### 2.2 `RequestConverter` 参数与约束映射（`request_converter.py`）

- **`resolve_param` 区分 `None` 与零值**：`value if value is not None else default` 保护 `temperature=0.0`、`top_p=0.0`、`min_tokens=0`、`ignore_eos=False`、`no_stop_trim=False`；`max_tokens` 优先取 `request.get_effective_max_tokens()`。
- **无副作用提取 `$defs` 与 legacy `definitions`（含 SGLang `#46810`）**：`extract_tool_schema_and_defs(tool)` 无副作用剥离顶层 `$defs` 与 `definitions` 并分别汇总至 `json_schema["$defs"]` / `json_schema["definitions"]`，同名定义冲突时抛出 `ValueError`。
- **统一约束构建入口**：`_get_model_tool_constraint()` 直接调度 `FunctionCallParser.get_structure_constraint(..., response_format=...)`，支持模型原生 Structural Tag 与 DeepSeek V4.1 `auto + JSON` 联合文法；已移除废弃的 `format_chat_completion_response()` 接口。
- **引擎采样转换**：`no_stop_trim` 透传至 `sampling_config["no_stop_trim"]`，并在响应构建中回填引擎 `matched_stop`。

### 2.3 请求级校验与 HTTP 400 收敛边界（`serving_base.py` / `serving_chat.py` / `openai_adapter.py`）

- **预处理异常统一 400 收口**：`serving_base.py::OpenAIServingBase.handle_request` 将转换与 Prompt 编码阶段的 `(ValueError, TypeError, RuntimeError, jinja2.TemplateError)` 统一包装为标准 OpenAI `ValidationError`（HTTP 400），消除旧版对异常入参静默放行或透出 HTTP 500 的行为。
- **Tools 与参数校验**：
  - `validate_tool_parameters_schema()` 结合 `@lru_cache(maxsize=512)` 执行 `normalize_json_schema_types`、`hoist_json_schema_defs` 与 `Draft202012Validator.check_schema`，并捕获环状/过深嵌套引发的 `RecursionError` 返回 400；
  - `serving_chat.py::_validate_request` 校验 `messages` 非空、请求级与 message 级 `tools` 全局重名、`tool_choice` 一致性、`json_schema.schema_` 存在性、`KSANA_TRUST_REQUEST_CHAT_TEMPLATE=false` 时的请求级模板拦截、`return_flat_raw_output_top_logprobs` 依赖 `return_meta_info=true` 以及 `_top_logprobs_error` 范围限制（`[0, vocab_size]`）；
  - Encoder 侧补充协议约束：`DeepSeekRecipe`（`dsv4`/`dsv41`）要求工具名匹配 `^[a-zA-Z0-9_-]+$` 且 `role="tool"` 必须紧随携带 `tool_calls` 的 `assistant` 消息；Kimi-K3 校验 message 级 `tools` 仅限无正文 `system`/`developer`、显式 `type="function"` 与 `[A-Za-z_][A-Za-z0-9_-]{0,255}` 命名。
- **消息模型与上下文长度边界**：
  - `openai_protocol.py` 校验 `assistant.tool_calls[i].function.name` 非空、`thinking`/`reasoning` content part 仅限 `assistant` 消息、`reasoning_effort` 非布尔值及 `top_logprobs > 0` 必须开启 `logprobs=true`；
  - `openai_adapter.py::_validate_input` 基于 `request.get_effective_max_tokens()`（`max_completion_tokens` 优先于 `max_tokens`）校验 `max_model_len`，未传时默认 `8192` 自动按剩余上下文窗口夹紧。
