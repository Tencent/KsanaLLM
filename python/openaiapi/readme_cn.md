# KsanaLLM OpenAI API 请求处理与模型协议维护指南

本文是 `python/openaiapi/` 的当前实现说明，面向接入方、Parser 开发者和 Reviewer。它回答两个问题：

1. 一个 OpenAI 请求从 HTTP 入口到 KsanaLLM Engine，再到 OpenAI 响应，经过哪些边界；
2. 同样的请求部署在不同模型协议下时，Prompt 编码、Reasoning Parser、Tool Parser 和结构化约束分别如何选择。

验证快照：`4df6bb9d9ebe8529e0ddbbb3f07c8c2ec5d5c733`，2026-08-31。若本文与当前代码、测试或路由注册冲突，以可执行代码为准并同步修正文档。

结构化生成的 C++ 生命周期、XGrammar v0.2.8 和扩展清单见 [XGrammar 结构化生成维护说明](../../csrc/runtime/structured_generation/README.md)。`ai_docs/code_wiki/` 用于导航和背景阅读，不替代本文件与运行时代码的事实契约。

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
| `--tool-call-parser` | 选择 Tool Parser；K3/DSV32/DSV4 还会选择专属 encoder | 名称必须与 manager registry 精确一致 |
| `--reasoning-parser` | 选择 Reasoning Parser | 不会自动选择 Prompt encoder |
| `--enable-auto-tool-choice` | 初始化并启用 Tool Parser | 仅给 `--tool-call-parser` 不会创建 Parser 实例 |
| `--chat-template` | 覆盖 HF chat template | Mistral tokenizer 不接受此覆盖；专属 encoder 不使用它 |
| `--chat-template-content-format` | 指定模板 content 形态 | 只影响通用模板路径 |
| `--served-model-name` | 覆盖对外模型 ID | 不改变实际权重或 Parser |
| `--tool-parser-plugin` | 保存外部 Parser 文件路径 | 当前 serving 初始化链未调用 manager 的动态 import，不能视为已接通能力 |

YAML 中的结构化生成开关为：

```yaml
setting:
  batch_scheduler:
    enable_xgrammar: true
```

当前配置默认值为 `true`。NVIDIA/CUDA 和 Kunlun backend 共用 CPU compiler/matcher，
Kunlun 通过 `infer_ops::apply_token_bitmask_inplace` 在设备上应用 bitmask。
`enable_xgrammar=false` 时不注册约束。公共 compiler/matcher 不检查设备平台；尚未实现的设备 mask 算子在调用处报错，不降级为无约束生成。generator 创建失败的现有错误语义见第 7.2 节。

采样参数当前默认 `do_sample=False`、`top_k=1`。需要随机采样时应显式设置 `do_sample=true` 和有效采样参数。`temperature` 在 [0, 1e-6) 时按贪心处理（`do_sample=False`、`top_k=1`）；其余数值仍走 truthy fallback（如 `top_p`、`top_k` 传 0 会回退默认值），Reviewer 不应仅凭请求 JSON 判断实际 sampling config。

### 1.4 注册名入口

CLI help 中的枚举可能滞后。Tool / Reasoning Parser 的权威注册名见第 5 节；`--tool-call-parser` 与 `--reasoning-parser` 的值按该表核对，不要仅根据 CLI help 或 `utils.py` 中的兼容分支宣称某个名字可用。

## 2. Chat 请求的完整处理链

一个 `POST /v1/chat/completions` 请求按以下顺序处理：

```text
HTTP JSON
  -> ChatCompletionRequest 校验
  -> 校验 request.model（只校验，不选择协议）
  -> _preprocess_chat：消息归一化、多模态分流、模型协议 Prompt 编码
  -> ToolParser.adjust_request：保留协议 special tokens 等解码选项
  -> RequestConverter：采样参数与唯一结构化约束
  -> prompt_token_ids + sampling_config
  -> llm_server.model.generate()
  -> C++ Engine / Scheduler / Executor / Sampler
  -> token 输出
  -> Reasoning Parser：reasoning_content 与正文分离
  -> Tool Parser：正文与 tool_calls 分离
  -> ChatCompletionResponse 或 SSE ChatCompletionStreamResponse
```

Reasoning / Tool Parser 的 Serving 编排见第 8 节。

关键边界如下：

- HTTP 协议与参数校验属于 `openai_protocol.py`；
- Prompt 编码分流属于 `openai_adapter.py::_preprocess_chat()`；
- 结构化约束选择属于 `request_converter.py::_build_sampling_config()`；
- Parser 注册和解析算法属于 `reasoning/` 与 `tool_parsers/`；
- full/stream 编排和 OpenAI 响应组装属于 `serving_chat.py`；
- token 级语法约束属于 `csrc/runtime/structured_generation/` 与 `csrc/executor/model_sampler.cpp`。

不要把模型协议渲染、Parser 状态机或 C++ bitmask 逻辑复制到 endpoint 层。新增模型协议时应沿上述 owner 边界纵向接入。

## 3. Prompt 编码如何按模型协议分流

`_preprocess_chat()` 的当前选择顺序如下。这里的“选择条件”都是服务启动后的静态状态，不读取 `request.model`。

| 选择条件 | Prompt 路径 | 返回给 Engine 的形态 | 主要差异 |
| --- | --- | --- | --- |
| `tool_call_parser=kimi_k3` | `apply_kimi_k3_chat_template()` | token ID 列表 | 强制 `tokenize=True`，不能 decode 后二次 tokenize |
| tokenizer 是 `MistralTokenizer` | `apply_mistral_chat_template()` | token ID 列表 | 使用 Mistral tokenizer 自身模板语义 |
| `tool_call_parser=deepseek_v32` | `encoding_dsv32.encode_messages()` | 文本，再 tokenize | DS V3.2 thinking/tool-result 协议 |
| `tool_call_parser=deepseek_v4` | `encoding_dsv4.encode_messages()` | 文本，再 tokenize | DS V4 thinking、reasoning effort、task 和工具结果合并 |
| `tool_call_parser=deepseek_v41` | `encoding_dsv41.encode_messages()` | 文本，再 tokenize | V4.1 带空格的 DSML 协议 |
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
| 通用 HF Chat | 按需选择已注册 Parser，或不配置 | HF chat template | 无 Parser 时全部作为 `content` | 取决于 Tool Parser 是否声明映射 |
| Mistral | tool=`mistral` | Mistral tokenizer template | `[TOOL_CALLS]` Tool Parser | 无 |
| DeepSeek V3 | tool=`deepseek_v3`；reasoning 按实际输出选 `deepseek_v3`/`deepseek_r1` | HF template，通常需要对应工具模板 | DeepSeek token 协议 | XGrammar 键 `deepseek_r1` |
| DeepSeek V3.1 | tool=`deepseek_v31`；reasoning 按实际输出选择 | HF template | V3.1 Tool Parser | `deepseek_v3_1` |
| DeepSeek V3.2 | tool=`deepseek_v32`；reasoning 按实际输出选择 | 专属 `encoding_dsv32` | DSML Tool Parser | `deepseek_v3_2` |
| DeepSeek V4 | tool=`deepseek_v4`；reasoning=`deepseek_v4` | 专属 `encoding_dsv4` | DSML + Qwen3-style reasoning | `deepseek_v4` |
| DeepSeek V4.1 Flash | tool=`deepseek_v41`；reasoning=`deepseek_v41` | 专属 `encoding_dsv41` | 带空格的 DSML + Qwen3-style reasoning | `deepseek_v4_1` |
| Kimi-K2 | tool=`kimi_k2`；reasoning=`kimi_k2` | HF/model chat template | K2 section token Parser、历史感知 ID | XGrammar 键 `kimi`；`kimi_k2` Reasoning Parser 复用 `deepseek_v3` 语义 |
| Kimi-K3 | tool=`kimi_k3`；reasoning=`kimi_k3` | K3 direct-token XTML | K3 Reasoning + Tool Parser | 本仓库 local `kimi_k3` builder |
| GLM 4.7 tool 协议 | tool=`glm47` | HF template | `<tool_call>` + typed key/value | `glm_4_7` |
| Llama JSON tool 协议 | tool=`llama3_json` 或 `llama4_json` | HF template | `<|python_tag|>` + JSON | XGrammar 键 `llama` |
| Hermes/InternLM/Pythonic | tool=`hermes`/`internlm`/`pythonic`/`llama4_pythonic` | HF template | 各自 Parser | 无模型 Structural Tag 映射 |

“有 Structural Tag 映射”只表示 strict/required/named tool request 可以构造模型原生语法约束，不等于该模型的权重、模板、所有请求组合都已验证。

## 5. 当前 Parser 注册名

CLI help 中的枚举可能滞后；Reviewer 应以 manager decorator 注册为准。

### 5.1 Tool Parser

| 注册名 | 实现 | `structural_tag_model` |
| --- | --- | --- |
| `deepseek_v3` | `DeepSeekV3ToolParser` | `deepseek_r1` |
| `deepseek_v31` | `DeepSeekV31ToolParser` | `deepseek_v3_1` |
| `deepseek_v32` | `DeepSeekV32ToolParser` | `deepseek_v3_2` |
| `deepseek_v4` | `DeepSeekV4ToolParser` | `deepseek_v4` |
| `deepseek_v41` | `DeepSeekV41ToolParser` | `deepseek_v4_1` |
| `glm47` | `Glm47MoeToolParser` | `glm_4_7` |
| `kimi_k2` | `KimiK2ToolParser` | `kimi` |
| `kimi_k3` | `KimiK3ToolParser` | local `kimi_k3` |
| `llama3_json`, `llama4_json` | `Llama3JsonToolParser` | `llama` |
| `mistral` | `MistralToolParser` | — |
| `internlm` | `Internlm2ToolParser` | — |
| `hermes` | `Hermes2ProToolParser` | — |
| `pythonic` | `PythonicToolParser` | — |
| `llama4_pythonic` | `Llama4PythonicToolParser` | — |

### 5.2 Reasoning Parser

| 注册名 | 实现 | 主要边界 |
| --- | --- | --- |
| `deepseek_r1` | `DeepSeekR1ReasoningParser` | `<think>` / `</think>` |
| `kimi_k2` | `KimiK2ReasoningParser`（继承 `DeepSeekV3ReasoningParser`） | `<think>` / `</think>`，与 `deepseek_v3` 一致 |
| `deepseek_v3` | `DeepSeekV3ReasoningParser` | `<think>` / `</think>` |
| `qwen3`, `glm45`, `deepseek_v4`, `deepseek_v41` | `Qwen3ReasoningParser` | `<think>` / `</think>` |
| `kimi_k3` | `KimiK3ReasoningParser` | `<|open|>think<|sep|>` / `<|close|>think<|sep|>`，可为多 token |
| `arc_hunyuan_video_v2` | `ArcHunyuanVideoReasoningParser` | `<think>` / `</think>` + answer 标签 |
| `arc_hunyuan_video_v1.1` | `ArcHunyuanVideoV11ReasoningParser` | 中文纯文本边界 |

`kimi_k2` 复用 `deepseek_v3` 的解析语义（行为继承自同一实现），Kimi-K2/K2.5 起服时可直接使用 `--reasoning-parser kimi_k2`。`get_enable_thinking_from_request()` 对 `kimi_k2` 缺省按 thinking 开启处理，仅在 `chat_template_kwargs.thinking=false` 时关闭。

对使用 `thinking` 切换思考模式的 Kimi-K2 模板，`kimi_k2` reasoning parser
可以透传 `chat_template_kwargs.thinking=false`；不要配合强制思考状态的 `deepseek_r1`，
否则 JSON/Regex/Grammar 的 reasoning wrapper 会等待输出中的 `</think>`，从而跳过约束。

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

模型原生 Structural Tag 的资格条件还包括：已启用 auto tool choice、存在 tools、Tool Parser 声明 `structural_tag_model`。Kimi-K3 使用本地 builder；其它映射使用 `python/3rdparty/Xgrammar/` 中 vendored 的固定版本 XGrammar Python builder（随代码一起发布，始终可加载）。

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

- **DeepSeek V4.1（`--tool-call-parser deepseek_v41`）：工具调用或 JSON 答案。** 文法为
  `思考段 + OR(原生工具调用, JSON 答案)`，思考关闭时为 `OR(原生工具调用, JSON 答案)`。
  模型在同一次生成里二选一：生成 DSML 时由 Tool Parser 转成 `tool_calls`，
  生成 JSON 时原样留在 `content`。工具分支按 `required` 构建，必须至少一次调用，
  因此不能输出自由正文，也不能先输出 JSON 再接工具调用；strict 只约束工具参数，
  `parallel_tool_calls` 只约束调用次数，不影响 JSON 分支。不论工具是否 strict、
  是否允许并行，都会启用联合文法。
- **其他模型：正文 JSON 优先。** 只使用正文 JSON 文法，模型无法调用工具，
  工具 strict 和次数也不再由生成文法保证。

联合文法在 `tool_parsers/structural_tag.py` 中组合：用固定版本 XGrammar 内置 builder 按
`required` 构建工具文法（只改 builder 入参，不改用户请求），保留 builder 的思考段，
把工具序列与 `json_schema` 答案放进 XGrammar 的 `or` 格式。`json_object` 对应
`{"type": "object"}`。`json_object` 不限制字段，工具形状的普通 JSON
（如 `{"name": ..., "arguments": ...}`）会作为答案留在 `content`，不会升级为工具调用；
需要约束答案字段时请用 `json_schema`。采样（`RequestConverter`）和解析（Serving 的
`_uses_model_structural_tag()`）都调用 `uses_model_tool_structural_tag()`，判断保持一致。
白名单为 `_AUTO_JSON_OR_TOOL_MODELS`，其他模型逐个验证后再加入。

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

## 8. Serving 如何编排 Reasoning 与 Tool Parser

Owner 是 `serving_chat.py`。它只决定何时创建 Parser、先跑谁、字段写到哪里。各 Parser 的 marker、buffer 和状态机留在 `reasoning/` 与 `tool_parsers/`，不要复制进 Serving。

生成前的 `ToolParser.adjust_request()` 属于第 2 节预处理（例如保留协议 special tokens），不属于本节的输出编排。

### 8.1 初始化与请求态实例

- `--reasoning-parser` 在 Serving 构造时经 `ReasoningParserManager` 解析类，并把 think start/end token id 绑到 tokenizer vocab。初始化失败只打日志，该类保持 `None`。
- Tool Parser 类只在 `--enable-auto-tool-choice` 为真时经 `ToolParserManager` 解析。只给 `--tool-call-parser` 不会创建 Tool Parser，但 K3/DSV32/DSV4 的 Prompt encoder 仍按该名称开启。
- 每个请求的每个 choice 都 `parser_cls()` 新建实例，避免流式 buffer 交叉。
- 请求态 thinking 由 `get_enable_thinking_from_request()` 按 reasoning parser 名解释 `chat_template_kwargs` 里的 `thinking` / `enable_thinking`。Serving 把它写到实例的 `_in_reasoning`。
- `tool_choice=none` 不创建 Tool Parser 实例；Reasoning Parser 仍创建。
- auto，或「本请求会走模型原生 Structural Tag」时才创建用于输出解析的 Tool Parser 实例。full 与 stream 都调用 `uses_model_tool_structural_tag()`，避免生成被约束但响应走错 Parser。

### 8.2 非流式

入口是 `create_chat_completion()` 的聚合路径。Serving 聚合全部 output token，按 `request.skip_special_tokens` 解码，然后：

1. 若配置了 Reasoning Parser：新建实例，设置 `_in_reasoning`，调用 `extract_reasoning_content(full_text)`，得到 `(reasoning_content, content)`。
2. 否则 `reasoning_content` 为空，`content` 为完整解码文本。
3. 再按 `tool_choice` 路由**推理结束后的正文**，不是原始全文：
   - 没有 Tool Parser，且不是 named / required：正文原样进入 `content`；
   - named，且本请求未走原生 Structural Tag：把正文整段当作指定函数的 arguments（legacy）；
   - required，且本请求未走原生 Structural Tag：把正文当 JSON 工具列表解析（legacy）；
   - `none`：跳过 Tool Parser；
   - auto，或 required / named 且本请求走原生 Structural Tag：调用 `extract_tool_calls(content)`。`tools_called` 时写入 `tool_calls` 并把 `finish_reason` 设为 `tool_calls`。
4. 组装 `ChatMessage(content, reasoning_content, tool_calls)`。

### 8.3 流式

入口是 `_chat_completion_stream_generator()`。每个 choice 使用累计 text/token 与当前 delta，产出 SSE `DeltaMessage`，最后发送 `[DONE]`。

同一 choice 内的顺序：

1. 仍在 reasoning（`_in_reasoning` 且尚未 `is_reasoning_end`）时，只调用 `extract_reasoning_content_streaming()`。这一拍的正文先扣下，不交给 Tool Parser。
2. reasoning 结束后，把上一拍扣下的正文拼进当前 `delta_text`，再调用 `extract_tool_calls_streaming()`。
3. 仅 Tool、仅 Reasoning、或两者都没有，走对应单路。
4. named / required 且未走原生 Structural Tag 时，不进模型 Tool Parser：named 把 delta 包成指定函数 arguments；required 走 `extract_tool_call_required_streaming()`。这条 legacy required 路径可能在 reasoning 尚未结束时就被调用，入参是已累计正文，不是完整协议文本。
5. 结束且本请求走了原生 Structural Tag 时，再调用 `flush_streaming()`；未完成的 tool section 不 flush。

各 Tool Parser 的流式算法并不相同：有的做 partial JSON diff，有的按模型 token ID/标签状态推进，Kimi-K3 使用 XTML 状态机。不能因为接口相同就假设都可复用同一套 JSON 增量算法。

### 8.4 字段所有权

- Reasoning Parser 只产出 `reasoning_content`，并把 reasoning 结束后的正文交给下游；
- Tool Parser 只产出 `content` 与 `tool_calls`；
- `tool_choice=none` 绕过 Tool Parser，但不绕过 Reasoning Parser；
- Kimi-K2 / Kimi-K3 的 tool call ID 会参考历史调用数继续编号，Serving 在 Parser 返回后写入，不由单个 Parser 独自分配全局序号。

### 8.5 Chat Completions v2（`KSANA_ENABLE_OPENAI_V2=1`）

默认使用 v1。启动前设置 `KSANA_ENABLE_OPENAI_V2=1` 启用 v2；未设置或其他值均使用 v1。环境变量在服务创建 OpenAI 配置时读取，修改后需要重新启动服务。

| 参数 | 作用 |
| --- | --- |
| `KSANA_ENABLE_OPENAI_V2=1` | 启用 Chat Completions v2；Completions/Embeddings/Models 不受影响 |
| `--chat-encoding` | `auto`（默认）、`deepseek_v32`、`deepseek_v4`、`deepseek_v41`、`delegating`、`plain` |

```bash
KSANA_ENABLE_OPENAI_V2=1 python python/serving_server.py --config_file examples/ksana_llm.yaml
```

`auto` 时：`--tool-call-parser` 为 `deepseek_v32/v4/v41` 选原生 DeepSeek encoding；给了其它旧参数选 `DelegatingChatEncoding`（组合现有 Reasoning/Tool Parser）；都没给时按 chat template 识别，失败退回 `plain` 并打 warning。DeepSeek V4/V4.1 词表相同，须显式指定。

链路（`serving_chat_v2.py`）：`ChatEncoding.render` → `RequestConverter` → `EngineOutputStream`（累计快照转增量）→ `IncrementalDetokenizer` → 输出解析器（`output_parsers/`，产出 `ParserEvent`）→ `ChatStreamProcessor`（tool id、parallel 过滤、logprobs、finish_reason）→ `ChatCompletionFormatter`。非流式就是流式事件的折叠。模型相关逻辑都在 `encodings/` 中。

完整设计（接口、输出解析器、encoding 选择、对外行为与扩展方式）见 [Serving Chat V2 方案设计](../../docs/design/openaiapi/serving-chat-v2-design.md)。与 v1 的行为差异登记在 `python/tests/openaiapi_v2/test_v1_v2_diff.py`。测试：

```bash
PYTHONPATH=python:python/tests python -m pytest --noconftest -q python/tests/openaiapi_v2
```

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
| Serving Parser 编排 | `python/openaiapi/serving_chat.py`（full 聚合路径；stream：`_chat_completion_stream_generator`） |
| Prompt 编码分流 | `python/openaiapi/openai_adapter.py::_preprocess_chat` |
| 采样与约束优先级 | `python/openaiapi/request_converter.py::_build_sampling_config` |
| Tool Parser 注册 | `python/openaiapi/tool_parsers/__init__.py` 与各 parser decorator |
| Reasoning Parser 注册 | `python/openaiapi/reasoning/__init__.py` 与各 parser decorator |
| Kimi-K3 direct-token | `python/openaiapi/encoding_kimi_k3.py` |
| Tool Structural Tag 路由 | `python/openaiapi/tool_parsers/structural_tag.py` |
| Kimi-K3 本地 builder | `python/openaiapi/kimi_k3_structural_tag.py` |
| C++ generator 生命周期 | `csrc/runtime/generation_controller.cpp` |
| XGrammar backend/matcher | 公共实现 `csrc/utils/grammar_backend.cpp`、`csrc/utils/grammar_matcher.cpp` |
| bitmask 生成与应用 | `csrc/executor/model_sampler.cpp`；设备派发 `csrc/samplers/sampler.cpp`，Kunlun 算子 wrapper `csrc/kernels/kunlun/basic_kernel_wrapper.cpp` |

Python focused tests：

```bash
PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
  python/tests/entrypoints/openai/test_kimi_k3_encoding.py \
  python/tests/reasoning/test_kimi_k3_reasoning_parser.py \
  python/tests/tool_parsers/test_kimi_k3_tool_parser.py \
  python/tests/tool_parsers/test_kimi_k3_structural_tag.py \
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
