# KsanaLLM OpenAI API 请求处理与模型协议维护指南

本文是 `python/openaiapi/` 的当前实现说明，面向接入方、Parser 开发者和 Reviewer。它回答两个问题：

1. 一个 OpenAI 请求从 HTTP 入口到 KsanaLLM Engine，再到 OpenAI 响应，经过哪些边界；
2. 同样的请求部署在不同模型协议下时，Prompt 编码、Reasoning Parser、Tool Parser 和结构化约束分别如何选择。

已随 Stage 5 统一流水线、流式热路径优化（`KSAN-1041`~`1048`、`KSAN-1014`）及最新 SGLang 修复同步更新（2026-12-03）。若本文与当前代码、测试或路由注册冲突，以可执行代码为准并同步修正文档。

- **架构总览与重构前后对比**：见 [OpenAIAPI 架构设计总览](../../docs/design/openaiapi/openaiapi-architecture-design.md)
- **KsanaLLM 特有设计与引擎/业务适配**：见 [Ksana 特有设计说明](../../docs/design/openaiapi/ksana-specific-design.md)
- **结构化生成 C++ 生命周期与 XGrammar v0.2.8**：见 [XGrammar 结构化生成维护说明](../../csrc/runtime/structured_generation/README.md)

`ai_docs/code_wiki/` 用于导航和背景阅读，不替代本文件与运行时代码的事实契约。

## 0. 架构演进与重构核心变化（对比旧版 V1/V2）

1. **架构收口**：删除历史 `serving_chat_v2.py`、`encodings/`、`output_parsers/`、`tool_parsers/`、`reasoning/`、`DsmlPromptTokenizer` 与 `_TrailingEosFilter`，`python/openaiapi/` 从 **65 个 `.py` 文件**收敛为 **59 个**单一主链路（`openai_protocol.py` + `chat_encoding/` + `parser/` + `function_call/` + `engine_output.py` + `serving_chat.py` + `sse_utils.py`）。
2. **解决的核心问题与功能升级**：
   - 协议模型迁移至 SGLang Pydantic `BaseModel`，消除 `ValidatorIterator` 与零值（`0`/`False`）被默认覆盖的问题，新增 legacy `response_format.schema` 400 校验与 Tool Schema 嵌套 `$defs` 提升（`hoist_json_schema_defs`）/ legacy `definitions` / 布尔 schema 支持；
   - 请求校验与错误收口：新增 Tool Schema（`Draft202012Validator` + 循环引用保护）、工具命名/唯一性、历史 `role="tool"` 配对、`top_logprobs`、`KSANA_TRUST_REQUEST_CHAT_TEMPLATE` 与 `get_effective_max_tokens()` 校验，并将转换/编码异常（`ValueError`/`TypeError`/`RuntimeError`/`TemplateError`）统一收敛为标准 OpenAI **HTTP 400（`ValidationError`）**；
   - `DeepSeekRecipe` 在固定 `deepseek-recipe==0.2.0` 下兼容 `system`/`developer` message 级 `tools` 渲染与未知工具调用过滤（`callable_names`）；
   - 流式工具解析升级为 `parse_stream_segments` 单 chunk 多段有序切分，DeepSeek V3/V3.1 改用非贪婪正则，Qwen2.5 补充 `finish()` 冲刷残留文本；
   - 保留 Ksana 业务特有的 `DeepSeekV41` `auto + JSON` 联合文法与 `split_content_and_tool_calls` 双 chunk 发射。
3. **性能热路径重构与实测对比（55.8k 长上下文 `1.0 req/s` 流式 A/B）**：
   - 用 `EngineOutputStream` + `IncrementalDetokenizer` / Rust `StreamProcessor` 替代 V1 每步 `O(N^2)` 全量 `decode`，配合 `decode_prompt=False` 跳过长输入反解码、`orjson` SSE 序列化与 `matched_stop` C++ 下沉；
   - **TTFT**：Avg `-28.1%` / P50 `-42.3%`（前端额外 TTFT P50 `154.63 → 45.01 ms`, **`-70.9%`**）；
   - **ITL & 前端开销**：Avg ITL `47.03 → 20.44 ms`（**`-56.5%`**，贴合引擎 19.2 ms TPOT），`ov_ms` P99 `-85.2%`，Python 主线程 CPU 降幅 **`>55%`**（解除 `100.0%` 单核饱和瓶颈）。

## 1. 启动配置与已注册端点

当前一个 KsanaLLM 服务实例只加载一个主模型。Chat/Completion 请求里的 `model` 字段用于校验模型 ID 和填写响应，不会在请求级切换权重、chat template、Prompt encoder 或 Parser。模型协议由启动配置选定；本文所说的“同一请求在不同模型下如何处理”，是指同一请求发往采用不同启动配置、tokenizer 和模型权重的服务实例。当前代码没有根据 `model_type`、architecture、模型目录名或请求中的 `model` 自动推断 Kimi-K3/DeepSeek Parser。

本文只承诺仓库中已注册、已实现的行为，不宣称与 OpenAI API 全量兼容。Pydantic 协议模型允许额外字段，但未知字段只会记录 warning，通常不会生效。

### 1.1 已注册路由

| 方法 | 路径 | Serving | 当前行为 |
| --- | --- | --- | --- |
| POST | `/v1/chat/completions` | `KsanaOpenAIServingChat` | Chat、SSE、Reasoning、Function Calling、结构化输出 |
| POST | `/v1/completions` | `KsanaOpenAIServingCompletion` | Legacy 文本补全，支持字符串或 token 输入 |
| POST | `/v1/embeddings` | `KsanaOpenAIServingEmbedding` | 文本/token/multimodal 输入，float/base64，维度截断 |
| GET | `/models` | `KsanaOpenAIServingModels` | 返回当前加载的一个主模型 |
| GET | `/models/{model_id}` | `KsanaOpenAIServingModels` | 查询当前加载模型；未知 ID 返回 404 |
| GET | `/health` | `KsanaService` | 通过最小生成请求检查服务；PD-v2 Decode 还检查 Prefill 可达性 |

注意当前路由是 `/models`，不是 `/v1/models`。`delete_model()` 虽然存在于 serving 类中，但没有注册 DELETE 路由。Embeddings 已实现，不再是“待支持接口”；是否能正确运行取决于加载的模型、pooling 配置和多模态插件能力。

### 1.2 模型 ID

对外模型 ID 的来源优先级为：

1. `--served-model-name`；
2. `model_dir` 的最后一级目录名；
3. 默认名 `ksana-llm`。

Chat 和 Completion 会检查请求模型是否为已加载模型 ID 或默认别名；不匹配时返回 404。`GET /models` 当前也只返回这一项。`--served-model-name` 只覆盖对外模型 ID，不改变实际权重或 Parser。Embedding serving 没有调用同一套 `_check_model()`；请求中的非默认 `model` 可能只进入响应标签而不触发 404。

### 1.3 启动配置如何选协议

| 参数 | 作用 | 当前注意事项 |
| --- | --- | --- |
| `--tool-call-parser` | 选择 Tool Call Parser；K3/DSV32/DSV4/DSV41 还会选择专属 encoder | 权威键表见 `FunctionCallParser.ToolCallParserEnum`（兼容历史别名） |
| `--reasoning-parser` | 选择 Reasoning Parser | 权威键表见 `ReasoningParser.DetectorMap`（兼容历史别名）；不会自动选择 Prompt encoder |
| `--enable-auto-tool-choice` | 允许在 tool 请求中启用 `tool_choice=auto` | 需配合 `--tool-call-parser` 使用 |
| `--chat-template` | 覆盖 HF chat template | Mistral tokenizer 不接受此覆盖；专属 encoder 不使用它 |
| `--chat-template-content-format` | 指定模板 content 形态 | 只影响通用模板路径 |
| `--served-model-name` | 覆盖对外模型 ID | 不改变实际权重或 Parser |
| `--tool-parser-plugin` | 保留的外部 Parser 文件路径参数 | 当前版本未启用动态插件加载，仅作配置占位 |

YAML 中的结构化生成开关为：

```yaml
setting:
  batch_scheduler:
    enable_xgrammar: true
```

当前配置默认值为 `true`。NVIDIA/CUDA 和 Kunlun backend 共用 CPU compiler/matcher，
Kunlun 通过 `infer_ops::apply_token_bitmask_inplace` 在设备上应用 bitmask。
`enable_xgrammar=false` 时不注册约束。公共 compiler/matcher 不检查设备平台；尚未实现的设备 mask 算子在调用处报错，不降级为无约束生成。generator 创建失败的现有错误语义见第 7.2 节。

采样参数当前默认 `do_sample=False`、`top_k=1024`（内核上限；贪心时归一为 `topk=1, topp=1.0, temperature=1.0`）。需要随机采样时应显式设置 `do_sample=true` 且 `temperature >= 1e-6`；`temperature` 在 `[0, 1e-6)` 且 `num_beams=1` 时按贪心语义执行（`do_sample=False`，并在引擎侧归一为贪心），其余数值对 `None` 走配置默认回退。

### 1.4 注册名入口

`--tool-call-parser` 与 `--reasoning-parser` 的权威注册名见第 5 节，分别直接对应 `function_call/function_call_parser.py::FunctionCallParser.ToolCallParserEnum` 与 `parser/reasoning_parser.py::ReasoningParser.DetectorMap`（并经由 `parser_names.py` / `reasoning_parser_names.py` 兼容映射历史别名）。`python/ksana_llm/arg_utils.py` 中的 CLI help 与该注册表保持同步。

## 2. Chat 请求的完整处理链

一个 `POST /v1/chat/completions` 请求按以下顺序处理：

```text
HTTP JSON
  -> ChatCompletionRequest 校验
  -> 校验 request.model（只校验，不选择协议）
  -> _preprocess_chat：消息归一化、多模态分流、模型协议 Prompt 编码
  -> _adjust_request_for_tool_parser：保留协议 special tokens 等解码选项
  -> RequestConverter（调用 FunctionCallParser.get_structure_constraint）：采样参数与唯一结构化约束
  -> prompt_token_ids + sampling_config
  -> llm_server.model.generate()
  -> C++ Engine / Scheduler / Executor / Sampler
  -> token 输出 / EngineOutputDelta
  -> ReasoningParser：reasoning_content 与正文分离
  -> FunctionCallParser：正文与 tool_calls 分离
  -> ChatCompletionResponse 或 SSE ChatCompletionStreamResponse
```

Reasoning / Tool Parser 的 Serving 编排见第 8 节。

关键边界如下：

- HTTP 协议与参数校验属于 `openai_protocol.py`；
- Prompt 编码分流属于 `openai_adapter.py::_preprocess_chat_core()` 及 `chat_encoding/__init__.py` / `chat_encoding/chat_encoding_adapters.py`；
- 结构化约束选择属于 `request_converter.py::_build_sampling_config()` 与 `FunctionCallParser.get_structure_constraint()`；
- Parser 注册与解析算法统一属于 `parser/`（Reasoning）与 `function_call/`（Tool Call）；
- full/stream 编排与 OpenAI 响应组装统一属于 `serving_chat.py`（DeepSeek/Kimi-K3 对话编码辅助位于 `chat_encoding/serving_deepseek_recipe.py` / `chat_encoding/serving_kimi_k3.py`）；
- token 级语法约束属于 `csrc/runtime/structured_generation/` 与 `csrc/executor/model_sampler.cpp`。

不要把模型协议渲染、Parser 状态机或 C++ bitmask 逻辑复制到 endpoint 层。新增模型协议时应沿上述 owner 边界纵向接入。

### 2.1 请求校验与 HTTP 400 限制边界

重构后服务在协议反序列化（`openai_protocol.py`）、请求前置校验（`serving_chat.py::_validate_request`）、上下文校验（`openai_adapter.py::_validate_input`）以及编码转换（`serving_base.py::handle_request`）四个阶段执行更严格的输入约束；其中预处理与转换阶段抛出的 `(ValueError, TypeError, RuntimeError, jinja2.TemplateError)` 均统一返回标准 OpenAI **HTTP 400（`ValidationError`）**。

| 类别 | 约束与校验规则 | 触发行为（HTTP 400 等） | 代码归属 |
| --- | --- | --- | --- |
| **Tools Schema 合法性** | 对每个有效工具的 `function.parameters` 执行 `normalize_json_schema_types`、`hoist_json_schema_defs` 与 `Draft202012Validator.check_schema`（`@lru_cache(maxsize=512)` 缓存）；同步检测 `$defs` / `definitions` 同名定义冲突与循环引用/过深嵌套 | 非法 Schema、同名冲突或触发 `RecursionError` 时返回 400 | `serving_chat.py::_validate_request`、`function_call/utils.py::validate_tool_parameters_schema` |
| **Tools 命名格式** | **DeepSeek V4 / V4.1（`deepseek-recipe==0.2.0`）**：工具名强制匹配 `^[a-zA-Z0-9_-]+$`；<br>**Kimi-K3**：message 级 `tools` 仅允许挂在无 `content` 的 `system`/`developer` 消息上，`type` 必须显式为 `"function"`，名称须匹配 `[A-Za-z_][A-Za-z0-9_-]{0,255}` | 中文、空格或非法字符工具名（及 K3 非法声明位置）返回 400 | `serving_deepseek_recipe.py`（`deepseek_recipe`）、`serving_kimi_k3.py::_validate_kimi_k3_message_tools` |
| **Tools 唯一性与 `tool_choice`** | 请求级与 `system`/`developer` message 级 `tools` 合并后工具名必须**全局唯一**；`tool_choice="required"` 或指定具名工具时，`effective_tools` 须非空且目标工具名存在；传 `tools` 但省略 `tool_choice` 时自动置为 `"auto"` | 重名、缺工具名或未开启 `--enable-auto-tool-choice` + `--tool-call-parser` 返回 400 | `serving_chat.py::_validate_request`、`openai_protocol.py::set_tool_choice_default` |
| **会话角色与工具调用序列** | `messages` 非空；`role` 大小写归一化校验；`type="thinking"/"reasoning"` block 仅允许出现在 `assistant` 消息且 `thinking`/`text` 二选一；`assistant.tool_calls[i].function.name` 必填非空；**DeepSeek V3.2 / V4 / V4.1**：`role="tool"` 必须紧跟携带 `tool_calls` 的 `assistant`（或前序连续 `tool`） | 空 `messages`、非法角色/thinking 位置、空函数名或纯文本 `assistant` 后接 `role="tool"` 返回 400 | `openai_protocol.py`、`encoding_dsv32/v4/v41.py`、`deepseek_recipe` |
| **结构化输出与推理参数** | `response_format.type="json_schema"` 时必须提供 `schema_`；legacy `response_format.schema` 及其 `properties` 必须为 JSON object；`reasoning_effort` 拒绝布尔值 | 非法 schema 类型或布尔 `reasoning_effort` 返回 400（legacy 非法 schema 不再报 500） | `openai_protocol.py::set_json_schema`、`serving_chat.py::_validate_request` |
| **上下文窗口与默认上限** | 按 `request.get_effective_max_tokens()`（`max_completion_tokens` 优先于 `max_tokens`）校验 `prompt_token_ids + max_tokens <= max_model_len`；未显式指定时默认生成上限 `8192` 自动夹紧至 `min(8192, max_model_len - prompt_len)` | 输入或 `输入 + max_tokens` 超出 `max_model_len` 返回 400 | `openai_protocol.py::get_effective_max_tokens`、`openai_adapter.py::_validate_input`、`serving_chat.py` |
| **模板开关、`top_logprobs` 与其它** | `KSANA_TRUST_REQUEST_CHAT_TEMPLATE=false` 时禁止请求体/`chat_template_kwargs` 携带 `chat_template`；`top_logprobs` 须在 `[0, vocab_size]` 且 `> 0` 时要求 `logprobs=true`；`return_flat_raw_output_top_logprobs=true` 要求 `return_meta_info=true` | 违反模板开关或 logprobs 依赖返回 400；`min_p`、`stop_regex`、`custom_params` 当前记录日志并忽略 | `serving_chat.py::_validate_request`、`serving_base.py::_top_logprobs_error`、`openai_protocol.py` |

## 3. Prompt 编码如何按模型协议分流

`_preprocess_chat()` 的当前选择顺序如下。这里的“选择条件”都是服务启动后的静态状态，不读取 `request.model`。

| 选择条件 | Prompt 路径 | 返回给 Engine 的形态 | 主要差异 |
| --- | --- | --- | --- |
| `tool_call_parser=kimi_k3` | `apply_kimi_k3_chat_template()` | token ID 列表 | 强制 `tokenize=True`，不能 decode 后二次 tokenize |
| tokenizer 是 `MistralTokenizer` | `apply_mistral_chat_template()` | token ID 列表 | 使用 Mistral tokenizer 自身模板语义 |
| `tool_call_parser=deepseekv32`（兼容 `deepseek_v32`） | `encoding_dsv32.encode_messages()` | 文本，再 tokenize | DS V3.2 thinking/tool-result 协议 |
| `tool_call_parser=deepseekv4`（兼容 `deepseek_v4`） | `encoding_dsv4.encode_messages()` | 文本，再 tokenize | DS V4 thinking、reasoning effort、task 和工具结果合并 |
| `tool_call_parser=deepseekv41`（兼容 `deepseek_v41`） | `encoding_dsv41.encode_messages()` | 文本，再 tokenize | V4.1 带空格的 DSML 协议 |
| 其余文本模型 | `apply_hf_chat_template()` | 文本，再 tokenize | 使用显式 `--chat-template` 或 tokenizer/processor 模板 |
| 通用多模态请求 | 多模态插件 | 空 prompt token 列表，由插件预处理 | 必须已加载插件；通常绕过普通 chat template |
| Kimi-K3 多模态请求 | K3 direct-token + 多模态插件 | K3 token ID + 原始 messages | 当前只接受 `image_url` part，并插入 K3 image placeholder |

### 3.1 Kimi-K3 的特殊边界

Kimi-K3 Prompt 中的 XTML control token 与用户输入中的同形文本有不同 tokenization 语义，所以必须直接使用 tokenizer 的 `apply_chat_template(..., tokenize=True)` 结果。该路径还会：

- 复制并规范化历史 tool-result block，按历史 `tool_call_id` 和调用顺序关联结果；
- 将 `skip_special_tokens` 与 `spaces_between_special_tokens` 设为 `False`，保留 XTML 边界；
- 将 `thinking`/`enable_thinking` 和 `reasoning_effort` 映射到 K3 模板参数；
- 接受的 K3 `reasoning_effort` 为 `low`、`high`、`max`；协议模型虽然也允许 `medium`，K3 encoder 会拒绝它。

当前只有 `tool_call_parser == "kimi_k3"` 会开启 K3 Prompt 编码。仅配置 `--reasoning-parser kimi_k3` 不会开启 K3 encoder；代码也不会拒绝 K3 与其它 Parser 混配。这是当前行为，不是推荐的新范式。

### 3.2 DeepSeek V3.2/V4 的特殊边界

DeepSeek V3.2 与 V4 的专属 encoder 同样由 `tool_call_parser` 名称开启，而不是模型名自动选择。V4 当前默认使用三档 effort 逻辑，接受 `low`、`high`、`max`；环境变量 `USE_DSV4_0731_REASONING_EFFORT=0` 时回到旧的两档兼容映射。

DeepSeek V3/V3.1 没有专属 encoder 分支，仍需使用与模型输出协议匹配的 HF chat template。

## 4. 不同模型协议部署矩阵

下表描述同一 Chat 请求在典型部署配置中的处理差异。它不是自动检测表；配置与真实权重、tokenizer、模板不匹配时，服务可能启动但生成/解析错误。

| 协议部署 | 推荐的显式 Parser 配置 | Prompt 编码 | 响应解析 | 模型原生 Tool Structural Tag |
| --- | --- | --- | --- | --- |
| 通用 HF Chat | 按需选择已注册 Parser，或不配置 | HF chat template | 无 Parser 时全部作为 `content` | 取决于 Detector 的 `supports_structural_tag()` / `get_structural_tag_name()` |
| DeepSeek V3 | tool=`deepseekv3`；reasoning 按实际输出选 `deepseek-v3`/`deepseek-r1` | HF template，通常需要对应工具模板 | `DeepSeekV3Detector` | XGrammar 键 `deepseek_r1` |
| DeepSeek V3.1 | tool=`deepseekv31`；reasoning 按实际输出选择 | HF template | `DeepSeekV31Detector` | `deepseek_v3_1` |
| DeepSeek V3.2 | tool=`deepseekv32`；reasoning 按实际输出选择 | 专属 `encoding_dsv32` | `DeepSeekV32Detector`（DSML） | `deepseek_v3_2` |
| DeepSeek V4 | tool=`deepseekv4`；reasoning=`deepseek-v4` | 专属 `encoding_dsv4` | `DeepSeekV4Detector` + `DeepSeekV4Detector` reasoning | `deepseek_v4` |
| DeepSeek V4.1 Flash | tool=`deepseekv41`；reasoning=`deepseek-v41` | 专属 `encoding_dsv41` | `DeepSeekV41Detector` + `DeepSeekV4Detector` reasoning | `deepseek_v4_1` |
| Kimi-K2 | tool=`kimi_k2`；reasoning=`kimi_k2` | HF/model chat template | `KimiK2Detector`、历史感知 ID | XGrammar 键 `kimi` |
| Kimi-K3 | tool=`kimi_k3`；reasoning=`kimi_k3` | K3 direct-token XTML | `KimiK3Detector` + `KimiK3Reasoning` | 本仓库 local `kimik3_structural_tag.py` builder |
| GLM 4 / GLM 4.5 | tool=`glm` 或 `glm45`；reasoning=`glm45` | HF template | `Glm4MoeDetector` | 无原生 Structural Tag（`supports_structural_tag() == False`） |
| GLM 4.7 tool 协议 | tool=`glm47`；reasoning=`glm45` | HF template | `Glm47MoeDetector` | `glm_4_7`（当 XGrammar 支持或退回 full EBNF） |
| Hunyuan | tool=`hunyuan`；reasoning=`hunyuan` | HF template | `HunyuanDetector` | 无（`required` 使用 `parses_required_natively()`） |
| Qwen2.5 / Qwen3-Coder / Hermes | tool=`qwen`/`qwen25`、`qwen3_coder`、`hermes`；reasoning=`qwen3`/`qwen3-thinking` | HF template | 各自 Detector | `qwen3_coder` 支持 `qwen_3_coder`；其余按 `BaseFormatDetector` 处理 |

“有 Structural Tag 映射”只表示 strict/required/named tool request 可以构造模型原生语法约束，不等于该模型的权重、模板、所有请求组合都已验证。

## 5. 当前 Parser 注册名

以下注册名与 SGLang 对齐的 `FunctionCallParser.ToolCallParserEnum` 及 `ReasoningParser.DetectorMap` 一致，并与 `arg_utils.py` 中的 CLI help 保持同步。

### 5.1 Tool Call Parser（`FunctionCallParser.ToolCallParserEnum`）

| 规范注册名 | Detector 实现 | `get_structural_tag_name()` / 约束支持 |
| --- | --- | --- |
| `deepseekv3` | `DeepSeekV3Detector` | `deepseek_r1` |
| `deepseekv31` | `DeepSeekV31Detector` | `deepseek_v3_1` |
| `deepseekv32` | `DeepSeekV32Detector` | `deepseek_v3_2` |
| `deepseekv4` | `DeepSeekV4Detector` | `deepseek_v4` |
| `deepseekv41` | `DeepSeekV41Detector` | `deepseek_v4_1`（支持 auto + JSON 联合文法） |
| `glm`, `glm45` | `Glm4MoeDetector` | 不支持原生 Structural Tag（`supports_structural_tag() == False`） |
| `glm47` | `Glm47MoeDetector` | `glm_4_7` |
| `hermes` | `HermesDetector` | `None`（通用 legacy structural_tag / json_schema） |
| `hunyuan` | `HunyuanDetector` | 不支持 Structural Tag（`required` 使用 `parses_required_natively()`） |
| `kimi_k2` | `KimiK2Detector` | `kimi` |
| `kimi_k3` | `KimiK3Detector` | local `kimik3_structural_tag.py` |
| `qwen`, `qwen25` | `Qwen25Detector` | `None` |
| `qwen3_coder` | `Qwen3CoderDetector` | `qwen_3_coder` |

向后兼容别名（`function_call/parser_names.py` 触发 `DeprecationWarning`）：`deepseek_v3` → `deepseekv3`、`deepseek_v31` → `deepseekv31`、`deepseek_v32` → `deepseekv32`、`deepseek_v4` → `deepseekv4`、`deepseek_v41` → `deepseekv41`、`qwen35` → `qwen3_coder`。

### 5.2 Reasoning Parser（`ReasoningParser.DetectorMap`）

| 规范注册名 | Detector 实现 | 主要边界 |
| --- | --- | --- |
| `deepseek-r1` | `DeepSeekR1Detector` | `<think>` / `</think>`（默认开启思考） |
| `deepseek-v3` | `_DeepSeekV3Detector` | `<think>` / `</think>`（受模板 thinking 开关控制） |
| `deepseek-v4`, `deepseek-v41` | `DeepSeekV4Detector` | `<think>` / `</think>` |
| `glm45` | `Glm45Detector` | `<think>` / `</think>` |
| `hunyuan` | `HunyuanDetector` | `<think>` / `</think>` 及 `<think:opensource>` 变体 |
| `kimi` | `KimiDetector` | `◁think▷` / `◁/think▷` |
| `kimi_k2` | `KimiK2Detector` | `◁think▷` / `◁/think▷`（支持 thinking 开关） |
| `kimi_k3` | `KimiK3Detector` | `<|open|>think<|sep|>` / `<|close|>think<|sep|>`，可为多 token |
| `qwen3`, `qwen3-thinking` | `Qwen3Detector` | `<think>` / `</think>` |
| `arc_hunyuan_video_v2` | `ArcHunyuanVideoV2Detector` | `<think>` / `</think>` + `<answer>` / `</answer>` |
| `arc_hunyuan_video_v1.1` | `ArcHunyuanVideoV11Detector` | 中文纯文本边界 |

向后兼容别名（`parser/reasoning_parser_names.py` 触发 `DeprecationWarning`）：`deepseek_r1` → `deepseek-r1`、`deepseek_v3` → `deepseek-v3`、`deepseek_v4` → `deepseek-v4`、`deepseek_v41` → `deepseek-v41`、`qwen3_thinking` → `qwen3-thinking`。

## 6. Tool choice、Parser 与约束的关系

当请求提供 `tools` 但省略 `tool_choice` 时，协议 validator 会把它改为 `auto`。因此该请求要求服务启动时同时配置 `--enable-auto-tool-choice` 和有效的 `--tool-call-parser`，否则 Chat endpoint 返回 400。

| `tool_choice` | 输出解析 | 生成约束 |
| --- | --- | --- |
| `none` | 跳过 Tool Parser；Reasoning Parser 仍可工作 | 不创建 tool 约束 |
| `auto`/省略，有 JSON `response_format`，DeepSeek V4.1 | 使用模型 Tool Parser | 联合文法：思考段 + OR(原生工具调用, JSON 答案)，工具分支照常应用 strict 和调用次数 |
| `auto`/省略，有 JSON `response_format`，其他模型 | 使用模型 Tool Parser | 使用正文 JSON 文法，不叠加工具 strict 或调用次数文法 |
| `auto`/省略，没有 JSON `response_format`，全部 tool 非 strict | 使用模型 Tool Parser | `parallel_tool_calls=false` 且 Parser 有映射时主动创建模型 Structural Tag；其它值保持原行为 |
| `auto`/省略，没有 JSON `response_format`，至少一个 `strict: true` | 使用模型 Tool Parser | Parser 有映射时创建允许自由正文及工具调用的模型原生 Structural Tag |
| `required` | 必须返回工具调用 | 有映射时用模型原生 Structural Tag；无映射时走 legacy generic JSON 约束 |
| named choice | 返回指定函数 | 有映射时只保留指定函数的模型原生 Structural Tag；无映射时约束指定函数参数 JSON |

模型原生 Structural Tag 的资格条件还包括：已启用 auto tool choice、存在 tools、对应 `BaseFormatDetector` 的 `supports_structural_tag()` 为真且声明了 `get_structural_tag_name()`（或自有 builder）。Kimi-K3 使用本地 `kimik3_structural_tag.py`；其它原生映射使用 `python/3rdparty/Xgrammar/` 中 vendored 的固定版本 XGrammar Python builder（随代码一起发布，始终可加载）。

`tools[].function.strict` 只控制该工具 arguments 是否按其 JSON Schema 约束：

- `strict: true`：arguments 嵌入对应 Schema；
- `strict: false`：仍约束模型工具协议边界，但 body 不按声明 Schema 限制；
- mixed strict/non-strict tools 可出现在同一个 Structural Tag 中；
- 使用原生工具文法时，`parallel_tool_calls=false` 独立限制每个 choice 最多一次调用；K3 和固定版本 XGrammar builder 均收紧文法。Serving 的非流式及全部流式出口继续统一过滤调用次数，包括未使用原生工具文法的请求。

生成结束后，模型原生 Structural Tag 的输出仍是完整模型协议，必须交给对应 Tool Parser；不能把它当成裸 JSON 直接解析。

## 7. 结构化输出请求如何选择唯一约束

推荐入口有两组：

- OpenAI 风格 `response_format`：`text`、`json_object`、`json_schema`，以及仓库扩展的 Structural Tag union；
- KsanaLLM 扩展 `structured_outputs`：必须且只能包含 `json`、`regex`、`grammar`、`structural_tag` 之一。

`RequestConverter._build_sampling_config()` 当前优先级为：

1. 符合资格的模型原生 Tool Structural Tag：auto 的 `response_format=json_object/json_schema` 优先（DeepSeek V4.1 改为下文的联合文法）；用户通过 `response_format=structural_tag` 提供的文法保留，`structured_outputs.structural_tag` 仅在 `response_format` 缺省或为 `text` 时选中。其它扩展正文格式保持工具优先。required/named 有映射时仍优先工具协议。选中工具文法后直接使用 builder 的完整结果，不与正文文法组合，唯一例外是 DeepSeek V4.1 的 auto + JSON 联合文法；
2. 非 `text` 的 `response_format`；
3. `structured_outputs`；
4. legacy `structured_output_regex`；
5. required/named tool 的 legacy generic JSON Schema。

选中字段后会自动设置 `enable_structured_output=True`。显式只传 `enable_structured_output=True` 而没有任何非空 spec，不会产生约束；显式传 `False` 也不会关闭前述字段自动开启的约束。

Legacy 顶层 `structural_tag` 会在后续扩展参数阶段直接写入 `sampling_config`，且不会自动开启开关，还可能覆盖前面选中的 tag。新调用方不要把它与 `response_format`、`structured_outputs` 或 tools 混用；Reviewer 应把这种组合视为待澄清的歧义输入。

C++ `SamplingConfig::VerifyArgs()` 要求 `json_schema`、`regex`、`grammar`、`structural_tag` 最多一个非空。Python 层新增入口时也必须保持这个不变量。

### auto 请求的 JSON 正文与工具约束

`response_format=json_object/json_schema` 约束正文，`tools[].function.strict`
约束工具参数，`parallel_tool_calls` 控制工具调用次数。`response_format=text` 不启用 JSON 正文约束。
auto 请求同时提供 JSON `response_format` 和 tools 时，按模型分两种规则：

- **DeepSeek V4.1（`--tool-call-parser deepseekv41`）：工具调用或 JSON 答案。** 文法为
  `思考段 + OR(原生工具调用, JSON 答案)`，思考关闭时为 `OR(原生工具调用, JSON 答案)`。
  模型在同一次生成里二选一：生成 DSML 时由 Tool Parser 转成 `tool_calls`，
  生成 JSON 时原样留在 `content`。工具分支按 `required` 构建，必须至少一次调用，
  因此不能输出自由正文，也不能先输出 JSON 再接工具调用；strict 只约束工具参数，
  `parallel_tool_calls` 只约束调用次数，不影响 JSON 分支。不论工具是否 strict、
  是否允许并行，都会启用联合文法。
- **其他模型：正文 JSON 优先。** 只使用正文 JSON 文法，模型无法调用工具，
  工具 strict 和次数也不再由生成文法保证。

联合文法在 `function_call/deepseekv41_detector.py::get_auto_json_or_tool_structural_tag()` 中组合，
并经由 `FunctionCallParser.get_structure_constraint()` 返回：保留思考段并把原生工具分支与 `json_schema` 答案放进 XGrammar 的 `or` 格式。`json_object` 对应
`{"type": "object"}`。`json_object` 不限制字段，工具形状的普通 JSON
（如 `{"name": ..., "arguments": ...}`）会作为答案留在 `content`，不会升级为工具调用；
需要约束答案字段时请用 `json_schema`。采样（`RequestConverter`）和解析（`serving_chat.py::_uses_model_structural_tag()`）
共同依据 `FunctionCallParser` 的结构化约束资格判定，保持一致。

auto 同时传 JSON `response_format` 和 `structured_outputs.structural_tag` 时，
用户 Structural Tag 不参与约束（DeepSeek V4.1 用联合文法，其他模型用正文 JSON 文法）。
只有 `response_format` 缺省或为 `text` 时，才使用 `structured_outputs.structural_tag`。

以下比较固定为 `tool_choice=auto`、存在可用模型原生工具文法，未写 parallel 时默认允许并行。
表格描述生成阶段实际使用的文法，四种请求均接受。

| 请求组合 | vLLM 通用 DelegatingParser | SGLang 普通 K3/DeepSeek 路径 | KsanaLLM DeepSeek V4.1 | KsanaLLM 其他模型 |
| --- | --- | --- | --- | --- |
| JSON response_format + strict=true + parallel=false | JSON 正文或 strict 工具分支，工具最多一次 | 正文 JSON 优先，不叠加工具文法 | JSON 答案或 strict 工具调用，工具最多一次 | 正文 JSON 优先，不叠加工具文法 |
| JSON response_format + strict=true | JSON 正文或 strict 工具分支，允许并行 | 正文 JSON 优先，不叠加工具文法 | JSON 答案或 strict 工具调用，允许并行 | 正文 JSON 优先，不叠加工具文法 |
| JSON response_format + parallel=false，工具非 strict | 只使用正文 JSON 文法 | 正文 JSON 优先，不叠加工具文法 | JSON 答案或工具调用（参数不按 Schema），工具最多一次 | 正文 JSON 优先，不叠加工具文法 |
| JSON response_format，工具非 strict，允许并行 | 只使用正文 JSON 文法 | 正文 JSON 优先，不叠加工具文法 | JSON 答案或工具调用（参数不按 Schema），允许并行 | 正文 JSON 优先，不叠加工具文法 |
| strict=true + parallel=false，无 response_format | 原生工具文法，参数 strict、最多一次 | 原生工具文法，参数 strict、最多一次 | 原生工具文法，参数 strict、最多一次 | 原生工具文法，参数 strict、最多一次 |

`parallel_tool_calls=false` 的响应次数过滤仍保留，但它是生成后的处理。没有正文格式时，
原生 auto Structural Tag 继续允许零次调用、自由正文及正文后接工具。

DeepSeek V4.1 的联合文法对齐 vLLM 0.33.0 Rust 前端的 auto + JSON 规则；其他模型沿用
SGLang 普通 auto 路径的正文优先规则。`structured_outputs` 中的
JSON、regex、grammar 及 legacy `structured_output_regex` 保持现有优先级；
required/named 的工具选择不受本规则影响。

比较依据为 2026-11-09 的仓库提交，特殊 response_template 路径不在表格范围内：
[vLLM e19e540 的文法选择](https://github.com/vllm-project/vllm/blob/e19e540a9e5f31b649697da4974acc4271a2e375/vllm/parser/abstract_parser.py#L535-L604)、
[SGLang e60f7e9 的正文与工具约束选择](https://github.com/sgl-project/sglang/blob/e60f7e909bfb71331cfd1831e5f288ff2ac34dd1/python/sglang/srt/entrypoints/openai/protocol.py#L1326-L1373)。

### 7.1 三个不能混用的 strict

| 名称 | Owner | 当前语义 |
| --- | --- | --- |
| `tools[].function.strict` | Tool Structural Tag builder | 每个工具的 arguments 是否遵循声明 Schema |
| `response_format.json_schema.strict` | OpenAI 协议元数据 | 当前不会传给 C++ compiler |
| `CompileJSONSchema(..., strict_mode=true)` | XGrammar backend | KsanaLLM 固定的后端编译策略 |

不要用其中一个字段推导另外两个。

### 7.2 结构化运行时开关与后端限制

YAML 开关与设备算子调用见第 1.3 节。当前有一个必须显式披露的错误语义缺口：generator 创建失败时，`GenerationController::CreateGenerators()` 只记录日志，没有把失败状态返回给请求；请求可能在没有 token 约束的情况下继续生成。部署方不能把“请求成功”当作约束已生效的证明。该问题记录在 [已知债务](../../docs/development/known-debts.md)。

## 8. Serving 如何编排 ReasoningParser 与 FunctionCallParser

Owner 是 `serving_chat.py`。原双轨（v1/v2）实现已合并移除，`KsanaOpenAIServingChat` 直接基于统一的 `parser/reasoning_parser.py::ReasoningParser` 与 `function_call/function_call_parser.py::FunctionCallParser` 运行；各模型的 marker、buffer 与状态机保留在 `parser/` 和 `function_call/` 中，不复制到 Serving。

生成前的 special tokens 调整由 `openai_adapter.py::_adjust_request_for_tool_parser()` 完成，不属于本节的输出编排。

### 8.1 初始化与请求态实例

- `_init_parsers()` 解析配置中的 `reasoning_parser` 与 `tool_call_parser`（经别名模块归一化）并校验合法性；`chat_encoding/chat_encoding_adapters.py` 为 Kimi-K3 / DeepSeek 等提供对话编码适配。
- 每个请求的每个 choice 都按请求动态构建独立实例（`_build_reasoning_parser()`、`FunctionCallParser(tools, tool_call_parser=...)`），避免流式状态互相干扰。
- 请求态 thinking 开关通过 `ReasoningParser(..., request=request)` 与 `chat_template_kwargs` 里的 `thinking` / `enable_thinking` 解析。
- `tool_choice=none` 时绕过 `FunctionCallParser`，仅保留 `ReasoningParser`。

### 8.2 非流式

入口是 `create_chat_completion()` 经 `_chat_completion_full_generator()` 汇总生成结果（通过 `_build_chat_response()` 组装各 choice）：

1. 若命中 Route 1（`dsv4`/`dsv41` Token-level `DeepSeekRecipeChatEncodingAdapter`）：结合引擎回传的 `matched_stop` 与 `no_stop_trim` 直接经 `parse_chat_response()` 产出消息与 `callable_names` 过滤结果。
2. 否则先通过 `trim_trailing_stop_token()` 结合 `matched_stop` / `no_stop_trim` 处理尾部停用 token 并反解码，再走 `ReasoningParser.parse_non_stream(full_text)` 分离 `(reasoning_text, normal_text)`；未配置时 `normal_text` 为完整解码文本。
3. 按 `tool_choice` 路由推理结束后的 `normal_text`：
   - 无 tool parsing 且非 named / required：`normal_text` 直接进入 `content`；
   - named 且未启用模型原生 Structural Tag：将正文当作指定函数 arguments；
   - required 且未启用模型原生 Structural Tag：按通用 required JSON（`JsonArrayParser`）方式解析；
   - `none`：跳过 `FunctionCallParser`（且初始化时将 `tool_call_parser_active` 置 `False`）；
   - auto（或走原生 Structural Tag 的 required / named）：调用 `FunctionCallParser.parse_non_stream(normal_text)` 提取 `content` 与 `tool_calls`，并按 `parallel_tool_calls` 与 `finish_reason` 规范输出。
4. 组装 `ChatMessage(content, reasoning_content, tool_calls)` 与 `matched_stop`。

### 8.3 流式

入口是 `_chat_completion_stream_generator()` 经 `_generate_chat_stream()` 驱动，`EngineOutputStream` 将引擎累加输出转为增量 `EngineOutputDelta`（支持 `no_stop_trim` 与终态 `matched_stop`），并在每个 choice 上按路由推进：

1. **Route 1（`DeepSeekRecipeOutputParser`）**：通过 `select_new_output_ids()` 与 Rust `StreamProcessor` 直接消费新增 token ID，按 `matched_stop` 精确截断 stop string，并以 `callable_names` 过滤未声明工具调用（遵守 `KSANA_FORWARD_UNKNOWN_TOOLS`）。
2. **Route 2（`ReasoningParser` + `FunctionCallParser` / `JsonArrayParser`）**：
   - 先经 `IncrementalDetokenizer` 增量解码（UTF-8 多字节缓冲），再经 `ReasoningParser.parse_stream_chunk(delta_text)`（流结束调用 `parse_stream_end()`）产出 `reasoning_content` 与 `normal_text`。
   - `normal_text` 在 `_stream_tool_calls()` 中调用 `FunctionCallParser.parse_stream_segments()` / `JsonArrayParser.parse_streaming_segments()`，按生成顺序切分单 chunk 内可能交错的多段正文与完整工具调用，流结束时调用 `parse_stream_end()` / `finish()` 与 `_check_for_unstreamed_tool_args()`。
3. **发射层拆分与 `orjson` 打包**：`_emit_delta_chunks()` 在发送前通过 `utils.split_content_and_tool_calls()` 将同时含 `content` 与 `tool_calls` 的 `DeltaMessage` 拆成先文本、后工具两个有序 SSE chunk，结合 `parallel_tool_calls=false` 过滤、稳定 `tool_call_id` 映射与 `sse_utils.py`（`orjson`）序列化发出，最后附带单次 `usage` 与 `[DONE]`。

### 8.4 字段所有权

- `ReasoningParser` 只产出 `reasoning_content`，并将正文交给下游；
- `FunctionCallParser` 只产出 `content` 与 `tool_calls`；
- `tool_choice=none` 绕过 `FunctionCallParser`，不绕过 `ReasoningParser`；
- Kimi-K2 / Kimi-K3 的 tool call ID 编号与 `finish_reason` 统一由 Serving 编排维护。

## 9. 普通 Chat 与 JSON Schema 示例

普通 Chat 不需要 Parser：

```bash
curl -X POST 'http://localhost:8080/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ksana-llm",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 128
  }'
```

JSON Schema 会自动开启结构化输出，不需要额外传 `enable_structured_output`：

```bash
curl -X POST 'http://localhost:8080/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ksana-llm",
    "messages": [{"role": "user", "content": "返回法国首都及人口"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "capital_info",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "population": {"type": "integer"}
          },
          "required": ["name", "population"],
          "additionalProperties": false
        }
      }
    }
  }'
```

## 10. 其它端点如何处理请求

### 10.1 Legacy Completions

`/v1/completions` 不经过 chat template、Reasoning Parser 或 Tool Parser。它会：

1. 校验模型与 `prompt`；
2. 将字符串、字符串列表或 token ID 输入转为 Engine 输入；
3. 通过同一个 `RequestConverter` 构造 sampling config，因此 `structured_outputs` 等通用约束仍可透传；
4. 调用 `model.generate()`；
5. 按 stream/full 组装 completion 响应。

### 10.2 Embeddings

`/v1/embeddings` 解析字符串、字符串列表、token IDs 或多模态输入，构造 forward 请求，再按 `cls`、`last` 或 `mean` pooling 提取向量。支持 `encoding_format=float|base64` 与 `dimensions` 截断。

当前 Embedding serving 没有调用 Chat/Completion 使用的 `_check_model()`；请求中的非默认 `model` 可能只进入响应标签而不触发 404。模型是否具备 embedding 输出取决于实际模型与配置，不能仅凭端点存在判断。

### 10.3 Models 与 Health

Models serving 有 5 分钟缓存，当前只枚举主模型。`/health` 不属于 OpenAI adapter 路由；它由 `KsanaService` 注册，并执行最小生成探测。

## 11. Reviewer 的变更检查清单

新增或修改一个模型 Parser 时，至少逐项回答：

1. 激活条件是什么：显式 parser 名、tokenizer 类型还是模板；是否错误依赖 `request.model`；
2. Prompt renderer 输出文本还是 token IDs；special token 是否会被二次 tokenize；
3. Tool Parser 与 Reasoning Parser 各拥有哪些 marker、buffer 和输出字段；
4. full 与 stream 是否覆盖 marker 跨 chunk、partial JSON、截断输出和多个 choice；
5. `tool_choice=none/auto/required/named` 与 strict/non-strict/parallel 的矩阵是否完整；
6. Structural Tag 的模型协议是否与最终 Tool Parser 完全一致；
7. `response_format`、`structured_outputs` 和 tool 约束是否仍只产生一个 spec；
8. 新字段是否完成 Python protocol、converter、GenerationConfig、pybind、C++ Request、schedule IPC/PD-v2 wire 的全链路；
9. 新线程、缓存、Parser 状态或 runtime generator 的 owner、创建、恢复、回滚和释放是否闭环；
10. 支持矩阵是否区分纯 Python Parser 测试与 NVIDIA token-bitmask 运行时测试。

## 12. 代码导航与验证

| 关注点 | 代码入口 |
| --- | --- |
| HTTP 路由 | `python/openaiapi/openai_adapter.py::register_all_routes` |
| 请求协议 | `python/openaiapi/openai_protocol.py` |
| Chat 主流程 | `python/openaiapi/serving_chat.py::create_chat_completion` |
| Serving Parser 编排 | `python/openaiapi/serving_chat.py`（full：`_chat_completion_full_generator`；stream：`_chat_completion_stream_generator`） |
| Prompt 编码分流与适配 | `python/openaiapi/openai_adapter.py::_preprocess_chat`、`python/openaiapi/chat_encoding/chat_encoding_adapters.py` |
| 采样与约束优先级 | `python/openaiapi/request_converter.py::_build_sampling_config` |
| Tool Call Parser 注册与约束 | `python/openaiapi/function_call/function_call_parser.py`、`python/openaiapi/function_call/parser_names.py` |
| Reasoning Parser 注册 | `python/openaiapi/parser/reasoning_parser.py`、`python/openaiapi/parser/reasoning_parser_names.py` |
| Kimi-K3 direct-token 与适配 | `python/openaiapi/chat_encoding/encoding_kimi_k3.py`、`python/openaiapi/chat_encoding/serving_kimi_k3.py` |
| DeepSeek V32/V4/V41 编码 | `python/openaiapi/chat_encoding/encoding_dsv32.py`、`encoding_dsv4.py`、`encoding_dsv41.py`、`serving_deepseek_recipe.py` |
| Kimi-K3 本地 builder | `python/openaiapi/function_call/kimik3_structural_tag.py` |
| C++ generator 生命周期 | `csrc/runtime/generation_controller.cpp` |
| XGrammar backend/matcher | 公共实现 `csrc/utils/grammar_backend.cpp`、`csrc/utils/grammar_matcher.cpp` |
| bitmask 生成与应用 | `csrc/executor/model_sampler.cpp`；设备派发 `csrc/samplers/sampler.cpp`，Kunlun 算子 wrapper `csrc/kernels/kunlun/basic_kernel_wrapper.cpp` |

Python focused tests：

```bash
PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
  python/tests/entrypoints/openai/test_kimi_k3_encoding.py \
  python/tests/parser/test_kimik3_reasoning_parser.py \
  python/tests/function_call/test_kimik3_detector.py \
  python/tests/function_call/test_kimik3_structural_tag.py \
  python/tests/entrypoints/openai/chat_completion/test_kimi_k3_serving.py \
  python/tests/entrypoints/openai/test_xgrammar_request_converter.py
```

目录约定和 `--noconftest` 的使用原因见 [Python 测试说明](../tests/README.md)。

C++ 目标只会在当前 CMake backend/testing 开关实际生成时存在：

```bash
cmake --build build --target \
  grammar_test xgrammar_generator_test generation_controller_test -j

./build/bin/grammar_test --gtest_color=no
./build/bin/xgrammar_generator_test --gtest_color=no
./build/bin/generation_controller_test --gtest_color=no
```

真实服务验收还应覆盖目标模型权重/tokenizer、stream/full、并行工具、历史工具结果、reasoning 开关以及所声明的设备 backend；unit test 不能替代这部分证据。
