# Serving Chat V2 方案设计

> **[已归档 / Superseded]**：`serving_chat_v2.py`、`encodings/` 与 `output_parsers/` 已在 Stage 5（`KSAN-957`）彻底移除，OpenAIAPI 已收敛为 `KsanaOpenAIServingChat` 单一主链路。现行架构与设计请查阅 [openaiapi-architecture-design.md](./openaiapi-architecture-design.md) 及 [ksana-specific-design.md](./ksana-specific-design.md)。

> 版本：1.0｜更新日期：2026-11-16｜对应任务：KSAN-700（实施）、KSAN-697（调研与设计）
> 本文描述 `/v1/chat/completions` 的第二版实现，启用方式为 `KSANA_ENABLE_OPENAI_V2=1`，默认仍为 v1。文中的类名、文件和行为都以本 MR 的代码为准。

## 1. 背景与目标

v1（`serving_chat.py`）有三个结构性问题：

1. **模型分支散落在服务层。** `_preprocess_chat` 和 `_init_parsers` 里按 parser 名字写了 if-else；named/required/auto/none × 是否思考，流式和非流式各一套。
2. **思考解析器和工具解析器两阶段串联**，交接靠服务层读写 parser 私有字段（`_in_reasoning`、`_buffer`）。思考解析器认定“全是思考”时，工具解析器根本拿不到文本。DeepSeek V4.1 缺 `</think>` 时工具调用丢失，就是这个原因。
3. **每一步都对全量输出重新 decode**，总开销是 O(N²)。实测 32K tokens、逐 token 输出要 140 秒。

v2 的目标：

- **每个模型一个 `ChatEncoding` 对象，负责对话协议**：思考开关、引擎侧思考结束 id、选择输出解析器、tool id 规则，以及选用 v1 的哪条渲染分支。服务层不出现模型名。
- **渲染直接复用 v1 的 `_preprocess_chat`**（例如 DeepSeek V4.1 仍走 `encoding_dsv41`），v1、v2 的 prompt 不会出现差异。
- **只有一条处理链路**：非流式就是流式事件的折叠，两者的结果按构造一致。
- **输出解析用事件模型（`ParserEvent`）**，为第二期的 Responses/Messages API 复用同一组事件。
- **增量 decode 和增量解析**：单个 choice 的开销随输出长度近似线性。
- **修复** DSML 缺 `</think>` 时工具调用丢失的问题。

## 2. 范围

| 本期 | 不在本期 |
| --- | --- |
| Chat Completions v2 全链路，`KSANA_ENABLE_OPENAI_V2=1` 开关 | 切换默认实现、删除 v1 |
| 原生解析：DeepSeek V3.2/V4/V4.1（DSML），Qwen3 + Hermes（`<tool_call>`） | 其余模型改写为原生解析（后续逐个迁移） |
| 其余模型通过 `OutputParser(旧 ReasoningParser, 旧 ToolParser)` 接入 | Responses / Messages API（第二期） |
| encoding 选择、auto 识别 | C++ 引擎接口、Completions/Embeddings/Models |

## 3. 总体架构

```mermaid
flowchart LR
  R["ChatCompletionRequest"] --> E1["ChatEncoding.adjust_request<br/>get_enable_thinking"]
  E1 --> RD["render：v1 _preprocess_chat → EnginePrompt"]
  RD --> RC["RequestConverter<br/>采样参数 + 约束文法"]
  RC --> G["llm_server.model.generate"]
  G --> S["EngineOutputStream<br/>累计快照 → EngineOutputDelta"]
  S --> D["IncrementalDetokenizer<br/>每 choice 一个"]
  D --> P["输出解析器<br/>文本增量 → ParserEvent"]
  P --> A["ChatStreamProcessor<br/>tool id / parallel / logprobs / finish_reason"]
  A --> F["ChatCompletionFormatter<br/>SSE chunk 或折叠为完整响应"]
  ENC[("ChatEncoding<br/>每模型一个")] -.-> E1 & RD & P & A
```

```text
python/openaiapi/
  serving_chat_v2.py          KsanaOpenAIServingChatV2：只负责把各段串起来
  engine_output.py            EngineOutputStream、EngineOutputDelta、IncrementalDetokenizer
  chat_stream_processor.py    ChatStreamProcessor、ChatCompletionFormatter
  encodings/                  每模型的对话协议：选择渲染分支 + 输出解析器（自身不渲染）
    abs_chat_encoding.py        ChatEncoding、EnginePrompt
    deepseek_chat_encoding.py   DeepSeekV32/V4/V41ChatEncoding
    delegating_chat_encoding.py HF / Mistral / Kimi K3；旧 parser 或原生 parser
    plain_chat_encoding.py      不解析思考和工具
    __init__.py                 ChatEncodingManager
  output_parsers/             与 tool_parsers/、reasoning/ 并列；每种输出格式一个文件，不依赖 encodings
    abstract_output_parser.py   BaseOutputParser、ParserEvent、ParserEventType、PARSER_METRICS
    output_parser.py            OutputParser：思考 parser + ToolParser 的组合
    base_format_output_parser.py BaseFormatOutputParser：带标记格式的基类
    deepseek_dsml_output_parser.py DeepSeekV32/V4/V41OutputParser
    hermes_output_parser.py     HermesOutputParser
    json_tool_parser.py         JsonToolParser：named / required 的 JSON 输出
```

依赖方向是单向的：`serving_chat_v2` → `encodings` → `output_parsers` → `reasoning/`、`tool_parsers/`。

## 4. 一个请求的生命周期

| 步骤 | 位置 | 说明 |
| --- | --- | --- |
| 1 校验 | `KsanaOpenAIServingChatV2.create_chat_completion` | 模型名；`messages` 为空返回 400；`tool_choice=auto` 但未配置工具解析时返回 400 |
| 2 请求调整 | `ChatEncoding.adjust_request` | 例如带工具时 DSML 设置 `skip_special_tokens=False`，保留标记 |
| 3 思考开关 | `ChatEncoding.get_enable_thinking` | 取代 `utils.get_enable_thinking_from_request` 中按名字的分支 |
| 4 渲染 | `KsanaOpenAIServingChatV2.render` | 调用 v1 `_preprocess_chat`（含长度校验、截断、多模态），返回 `(conversation, EnginePrompt)`。DeepSeek DSML 的 prompt 按 deepseek-recipe 编码：请求里的文本一律按普通文本，只有模板写入的标记是特殊 token（`dsml_prompt_tokenizer.py`）；`debug_mode` 时记录原始 messages 和渲染结果 |
| 5 多模态交接 | `_engine_request` | 与 v1 相同：V4.1 把图像放入 `multimodal_data`，其余模型把 `_preprocess_chat` 返回的 `conversation` 交给多模态插件（Kimi K2.5 在其中归一化了文本与工具历史） |
| 6 引擎请求 | `RequestConverter.convert_to_ksana_format` | 采样参数和唯一约束文法；写入 `enable_thinking`、`max_new_tokens`、多模态字段 |
| 7 生成 | `llm_server.model.generate` | 流式和非流式都包成 `EngineOutputStream` |
| 8 逐 delta 处理 | `_deltas` | 每个 choice 一组：`IncrementalDetokenizer`、`ChatEncoding.create_output_parser(...)` 创建的解析器、`ChatStreamProcessor` |
| 9 输出 | `ChatCompletionFormatter` | 流式：role chunk → delta chunk → 每个 choice 一个 finish chunk（最后一个可带 usage）→ `[DONE]`；非流式：折叠全部 delta |
| 10 结束与取消 | `_stream_response` 的 finally | 客户端断开、取消或出错时调用 `EngineOutputStream.abort()` |

choice 个数按 `request.n`，与 v1 一致；引擎多返回的 choice（例如 beam search）也会处理。

## 5. ChatEncoding

```python
class ChatEncoding:
    name: ClassVar[str]
    reasoning_parser_name / tool_parser_name   # 旧 parser 名字；RequestConverter 据此生成原生工具文法
    tool_call_id_type: str                     # random / kimi_k2 / kimi_k3
    has_reasoning: bool
    v1_encoding_flag: Optional[str]            # 渲染时在 v2 serving 上置位的 v1 开关，例如 use_deepseek_v41_encoding
    tool_parser_cls                            # 传给 _preprocess_chat 的旧 ToolParser 类（工具模板、adjust_request）

    @classmethod
    def detect(cls, tokenizer, chat_template, hf_config) -> bool
    def get_enable_thinking(self, request) -> bool
    def adjust_request(self, request) -> ChatCompletionRequest
    def use_structural_tag(self, request) -> bool          # 与 RequestConverter 用同一判断
    def create_output_parser(self, request, enable_thinking, use_structural_tag) -> BaseOutputParser
    def make_tool_call_id(self, func_name, idx) -> str
    def get_engine_think_end_token_ids(self) -> list[int]
```

| 实现 | 渲染（v1 `_preprocess_chat` 的分支） | 输出解析 |
| --- | --- | --- |
| `DeepSeekV32/V4/V41ChatEncoding` | `use_deepseek_v32/v4/v41_encoding` → `encoding_dsv32/4/41`（V4.1 含图像） | `DeepSeekV*OutputParser` |
| `DelegatingChatEncoding` | Kimi K3 置 `use_kimi_k3_encoding`；其余走 HF 模板、Mistral、多模态插件（含 Kimi K2.5） | `_NATIVE_OUTPUT_PARSERS` 中有原生 parser 的组合（目前是 `hermes` + `qwen3` → `HermesOutputParser`）用原生 parser，否则 `OutputParser(旧 ReasoningParser, 旧 ToolParser)` |
| `PlainChatEncoding` | 同 Delegating | 不解析思考和工具，只保留 named/required 的 JSON |

`create_output_parser` 中工具部分的选择规则：

| 条件 | 工具部分 |
| --- | --- |
| `tool_choice` 为具名函数或 `required`，且没有原生 structural tag | `JsonToolParser`，由 `OutputParser(思考 parser, JsonToolParser)` 组合 |
| `auto`/省略，或者有原生 structural tag | 模型自己的工具格式 |
| `none`，或者没有 tools | 不解析工具 |

v2 不再有自己的渲染代码：`KsanaOpenAIServingChatV2` 继承 `KsanaOpenAIServing`，构造时按 `v1_encoding_flag` 置位 v1 开关，`render()` 以与 v1 相同的参数调用 `_preprocess_chat`。v1 的渲染修复因此自动对 v2 生效；删除 v1 时（§12）再把 `_preprocess_chat` 迁入 encoding。

`use_structural_tag` 的判断与 v1 `_uses_model_structural_tag` 相同：strict 工具、`parallel_tool_calls=false`、带原生文法的 required/named 用原生文法；auto 时 JSON `response_format` 优先。

## 6. 输出解析器

### 6.1 接口与事件

```python
class BaseOutputParser:                     # 每个 choice 一个实例
    def feed(self, delta_text: str, delta_token_ids: Sequence[int]) -> list[ParserEvent]
    def finish(self) -> list[ParserEvent]   # 只生效一次，吐出全部暂存内容

class ParserEventType(Enum):
    REASONING_DELTA, CONTENT_DELTA,
    TOOL_CALL_START,            # tool_index、name，以及协议自带的 tool_call_id（可选）
    TOOL_CALL_ARGUMENTS_DELTA,  # tool_index、参数 JSON 片段（只追加，不回改）
    TOOL_CALL_END               # tool_index、complete（False 表示截断或格式错误）
```

约定：

- 同一输入按任意方式切分后喂入，折叠出的结果必须相同；
- 参数片段只追加；
- 解析异常打 warning 日志并计入 `PARSER_METRICS`（`missing_reasoning_end`、`malformed_tool_call`、`undeclared_tool_name`），不作为事件下发。

### 6.2 类层次

```mermaid
classDiagram
  class BaseOutputParser { +feed() +finish() }
  class OutputParser { 思考 parser + ToolParser }
  class BaseFormatOutputParser { 标记驱动的状态机 +parse_tool_call() +stream_tool_call() }
  class DeepSeekV32OutputParser
  class DeepSeekV4OutputParser
  class DeepSeekV41OutputParser
  class HermesOutputParser
  class JsonToolParser { ToolParser 子类 }
  BaseOutputParser <|-- OutputParser
  BaseOutputParser <|-- BaseFormatOutputParser
  BaseFormatOutputParser <|-- DeepSeekV32OutputParser
  DeepSeekV32OutputParser <|-- DeepSeekV4OutputParser
  DeepSeekV32OutputParser <|-- DeepSeekV41OutputParser
  BaseFormatOutputParser <|-- HermesOutputParser
  OutputParser o-- JsonToolParser
```

- **`OutputParser(reasoning_parser, tool_parser, request)`**：默认组合，语义同 vLLM 的 `DelegatingParser`。思考部分可以是：
  - 旧 `ReasoningParser`：交接逻辑与 v1 流式路径相同，现有 `reasoning/`、`tool_parsers/` 直接复用；
  - 原生 `BaseOutputParser`：只用它的思考部分，正文事件交给 `tool_parser`。DeepSeek 和 Qwen3 的 named/required 就是这样组合的。

  旧 ToolParser 在 `DeltaToolCall` 上给出的 tool id 照常透传，与 v1 一致；Kimi 的 id 按对话历史生成，不透传。
- **`BaseFormatOutputParser`**：带标记格式的基类，见 §6.3。
- **`JsonToolParser(ToolParser)`**：处理由请求决定的 JSON 输出，所有模型共用，对应 SGLang 的 `JsonArrayParser`。没有原生文法时，named/required 用 JSON schema 约束生成：具名函数输出参数对象，`required` 输出 `[{"name", "parameters"}]`。

### 6.3 BaseFormatOutputParser

**职责划分**：这是它和 SGLang `BaseFormatDetector` 的关键区别。

| | 基类负责 | 子类负责 |
| --- | --- | --- |
| 内容 | 边界与生命周期：思考起止、工具区起止、单个调用起止；标记跨 chunk 暂存；调用编号；截断（`complete=False`）；格式错误跳过后继续；隐式结束思考；出区后回到正文；调用间分隔符 | 调用体：`parse_tool_call(text) -> (name, arguments)`，可选 `stream_tool_call(text) -> (name, 新增参数, 已消费长度)` |
| 是否假设调用体格式 | 否 | 是 |

SGLang 的通用 `parse_streaming_increment` 假设“起始标记后面紧跟 JSON 数组”，所以 Hermes、DeepSeek V3/V3.2、Qwen3-Coder、GLM-4.7、Kimi K2、Mistral 都整段重写了它。本设计的约束是：**子类不覆盖 `feed`/`finish`**。如果某个格式需要覆盖，说明基类缺一个配置项，应该补配置。

**声明方式**：每个标记可以是一个字符串或多个候选，可以跨多个 token，按解码后的文本匹配。标记中在词表里是单个 token 的部分（`</think>`、`｜DSML｜`、`<tool_call>`）按 token id 识别：`IncrementalDetokenizer` 把这些 id 写成占位符（`BaseOutputParser.token_markers`），命中即可，不需要猜。

自由生成时，模型用普通 token 拼出的同样文本保持为文字，与 deepseek-recipe 的 token 识别规则一致。模型原生工具文法使用字符串约束 DSML，允许普通 token 拼写相同标记，因此 ChatEncoding 将 `use_structural_tag` 传给 DSML parser 的 `parse_text_tools`，在该路径中同时识别普通拼写和标记 token。thinking 标记仍按 token 身份处理。没有占位符的部分照常按文本匹配，未构成标记的占位符输出时还原为原文。

| 类属性 | 含义 |
| --- | --- |
| `think_start_token` / `think_end_token` | 思考起止。起始标记只在输出开头识别一次。只声明这两个时，就是只解析思考的 parser |
| `tool_calls_start_token` / `tool_calls_end_token` | 工具区起止（DSML 的 `<｜DSML｜ calls>`）。不声明结束标记时，工具区持续到输出结束 |
| `tool_call_start_token` / `tool_call_end_token` | 单个调用起止。`tool_call_start_token` 留空表示无外层包裹：每个 `tool_calls_start_token … tool_call_end_token` 是一个调用（Hermes）；`tool_call_end_token` 也留空表示调用持续到输出结束（Llama `<\|python_tag\|>`） |
| `tool_calls_prefix` | 格式在工具区前放的分隔符（DSML 是 `\n\n`，Hermes 是 `\n`），随标记一起丢掉 |
| `tool_calls_start_ends_reasoning` | 缺思考结束标记时，工具区起始视为思考结束，并记录 `missing_reasoning_end`。**协议规则，按格式开启**：目前只有 DSML 开；Hermes 不开，因为 `<tool_call>` 可能作为示例出现在思考里 |
| `drop_extra_think_end` | 思考结束后正文里再次出现的思考结束标记（模型连续输出两次 `</think>`）直接丢掉，不进入 content，并计入 `extra_reasoning_end`。协议规则，与 deepseek-recipe 的 `ExtraEndOfThinking` 一致，目前只有 DSML 开启 |

**调用间分隔符**：紧挨着工具调用、只含空白的正文视为分隔符，丢掉。包括第一个调用之前、两个调用之间、最后一个调用之后的空白。含其他字符的正文原样保留，包括其中的空白。例如 `Sure.\n<tool_call>…</tool_call>\n<tool_call>…</tool_call>\n` 的正文是 `Sure.`。这对应 SGLang 的 `tool_call_separator`（Qwen2.5 detector 用 `"\n"`）。SGLang 的 Hermes detector 流式时会把 `\n` 发进正文、非流式又 strip 掉，两者不一致；v2 两者一致。

**状态机**：

```mermaid
stateDiagram-v2
  [*] --> REASONING: enable_thinking 或输出以 think_start 开头
  [*] --> CONTENT
  REASONING --> CONTENT: think_end
  REASONING --> TOOLS: 工具区起始（仅当 tool_calls_start_ends_reasoning）
  CONTENT --> TOOLS: 工具区起始
  TOOLS --> TOOLS: 调用起始 / 调用结束（有外层包裹）
  TOOLS --> CONTENT: 工具区结束，或无外层包裹时一个调用结束
```

**复杂度**：缓冲区只保留“可能是标记前缀的尾部”和“未闭合调用中未消费的部分”（`stream_tool_call` 返回已消费长度）。每个字符只扫描常数次，单个 choice 的总开销对 N 线性。

**适用范围**（按仓库现有注册名）：

| 形态 | 格式 | 状态 |
| --- | --- | --- |
| 外层区包多个调用 | DeepSeek V3.2/V4/V4.1（DSML）、DeepSeek V3/V3.1、Kimi K2 | DSML 已原生实现，其余待迁移 |
| 每个调用自带标记 | Hermes/Qwen3、Qwen3.5、GLM-4.7、InternLM | Hermes + Qwen3 已原生接入，其余待迁移 |
| 只有起始标记 | Mistral、Llama3/4 JSON | 基类已支持；Mistral 的调用体是多个调用组成的数组，迁移时需要让 `parse_tool_call` 能返回多个调用 |
| 不适用 | pythonic、llama4_pythonic（无标记）；Kimi K3（多通道 XTML） | 继续用旧 parser，或者直接实现 `BaseOutputParser` |

调用体在模型间复用时用继承。例如 InternLM 的 JSON 调用体可以继承 `HermesOutputParser`，只改标记。

### 6.4 DSML（DeepSeek V3.2/V4/V4.1）

- 三个版本只有标签名不同：`function_calls`、`tool_calls`、` calls`（带前导空格）。
- 参数逐字符流式输出：`string="true"` 的值按 JSON 字符串转义后增量输出，`string="false"` 的值原样输出。最终参数与 SGLang + deepseek-recipe 0.2.0 **逐字节一致**，`string="true"` 保留原始空白。
- calls、invoke、parameter 标记内部容忍额外空白（`</｜DSML｜  parameter>`），完整匹配与跨增量前缀匹配使用同一规则，无固定空白长度上限。调用体与外层工具标记采用相同的 token／文本策略，字符串中的普通标记拼写在自由输出路径保持为值内容。
- 也接受 invoke 内直接写 JSON 的参数。
- 文本中的 EOS（单个 token）在入口处丢掉。
- 思考结束后正文中多余的 `</think>` 丢掉（`drop_extra_think_end`）。

### 6.5 Hermes（Qwen3）

- 调用体是 `{"name": …, "arguments": {…}}`。`name` 在 `arguments` 之前时，参数按生成的原文流式输出；顺序相反时，等调用闭合后一次输出。
- 只在 `--tool-call-parser hermes --reasoning-parser qwen3` 时接入。Qwen3 的 `<think>`、`<tool_call>` 不是会被 `skip_special_tokens` 去掉的 token，所以不需要改解码参数。

## 7. 服务层组件

- **`EngineOutputStream`**：包装 `PyAsyncStreamingIterator`（非流式时包装单个输出），把每个 choice 的累计快照转成 `EngineOutputDelta(choice_index, token_ids, logprobs)`。全部结束后，为每个 choice 发一个带 `finish_reason` 的空 delta。`finish_status` 出错时抛 `EngineError`。`abort()` 透传给引擎迭代器。
- **`IncrementalDetokenizer`**：vLLM 式的前缀窗口增量 decode，只 decode 最近一个窗口；以 `�` 结尾的不完整 UTF-8 字符会暂存。
- **`ChatStreamProcessor`**（每个 choice 一个）：把 `ParserEvent` 合并成 `DeltaMessage`，负责：
  - tool id：协议或 parser 给出的优先，否则用 `ChatEncoding.make_tool_call_id`；Kimi 按对话历史中的调用数接着编号；
  - `parallel_tool_calls=false` 时只保留 index 0；
  - logprobs：解析器暂存期间积攒，附到下一个输出的 delta 上；
  - finish_reason：引擎原因为 `stop` 且至少有一个完整调用时为 `tool_calls`，其余原样保留。
- **`ChatCompletionFormatter`**：`format_stream_chunk()` 生成 SSE，`format_response()` 把 delta 折叠成 `ChatCompletionResponse`。

## 8. encoding 选择

```mermaid
flowchart TD
  A{"--chat-encoding 不是 auto?"} -->|是| N["按名字创建"]
  A -->|否| B{"给了 --tool-call-parser / --reasoning-parser?"}
  B -->|tool 是 deepseek_v32/v4/v41| DS["DeepSeek*ChatEncoding（reasoning 名字沿用参数）"]
  B -->|其它| DG["DelegatingChatEncoding(参数)"]
  B -->|都没给| C["ChatEncodingManager.detect"]
  C -->|encoding.detect 命中| N2["该 encoding"]
  C -->|chat template 命中识别表| DG2["DelegatingChatEncoding(识别出的 parser)"]
  C -->|未命中| P["PlainChatEncoding + warning"]
```

- **识别表 `_TEMPLATE_RULES`**：按 Kimi K2 → GLM → Qwen3.5 → Hermes 的顺序匹配，越具体越靠前。只有词表里有 `<think>` 时才配 reasoning parser。DeepSeek V4/V4.1 共用词表，必须显式指定。
- **启动日志与引擎思考结束 id**：选中的 encoding 及选择依据写入启动日志。v2 下，引擎的思考结束 id 来自 `ChatEncoding.get_engine_think_end_token_ids()`；原生 parser 对标记做 encode，支持多 token 标记。

## 9. 对外行为

与 v1 的差异全部登记在 MR 描述和 `python/tests/openaiapi_v2/test_v1_v2_diff.py` 中。主要有：

- **finish_reason**：只有 `stop` 且有完整调用时才是 `tool_calls`；`length` 等原因保留。
- **截断**：被截断的调用保留名字和已生成的参数，finish_reason 为 `length`。
- **DSML 缺 `</think>`**：工具区隐式结束思考（修复）。
- **DSML 字符串参数**：保留原始空白。
- **非流式**：不再 strip；`required` 的 content 为 null（v1 为 `""`）。
- **logprobs**：解析器暂存期间不丢失。
- **调用间分隔符**：见 §6.3。
- **Qwen3 + Hermes 流式参数**：v1 会随切分方式变化，并可能输出非法 JSON；v2 总是完整 JSON。

保持不变：

- 继续使用 `reasoning_content` 字段；
- 孤立的 invoke 不恢复为调用；
- 标记中的单 token 部分只认 token id，模型用普通 token 拼出的 `</think>`、DSML 文本保留为正文（与 v1 相同，并与 recipe、SGLang 一致）。

## 10. 扩展：新增一个模型

| 情况 | 做法 |
| --- | --- |
| 现有 `reasoning/` + `tool_parsers/` 已经够用 | 不写代码，`DelegatingChatEncoding` 自动组合；需要 auto 识别时在 `_TEMPLATE_RULES` 加一行 |
| 带标记的格式，想要原生流式、截断、隐式结束思考 | 继承 `BaseFormatOutputParser`，声明标记并实现 `parse_tool_call`，需要参数级流式时再实现 `stream_tool_call`；在 `_NATIVE_OUTPUT_PARSERS` 加一行；需要 v1 专用渲染分支时再写 `ChatEncoding` 子类并设置 `v1_encoding_flag` |
| 多通道等特殊协议 | 直接实现 `BaseOutputParser.feed/finish` |

新增格式必须通过的通用测试：

- 切分不变性：整段、逐字符、每 7 字符、随机两组；
- `finish()` 幂等；
- 截断；
- render → parse 往返；
- 与 v1 对拍。

## 11. 测试

`python/tests/openaiapi_v2/`：

| 文件 | 内容 |
| --- | --- |
| `test_output_parser.py` | 切分不变性；29 条缺 `</think>` 的 DSML bad case（28 条恢复，参数与 SGLang 逐字节一致）；DSML 合成场景；无外层包裹、分隔符、持续到输出结束、多候选或多 token 标记 |
| `test_render.py` | v2 选中的 v1 渲染分支与 v1 一致：prompt ids 逐 id 相等（真实 tokenizer 由 `KSANA_V2_MODEL_DIRS` 开启）；render → parse 往返 |
| `test_engine_request.py` | v1 与 v2 交给引擎的请求逐字段相同：DSML 各版本 × 思考/工具/JSON/采样参数，Kimi K2.5 多模态交给插件的 `messages`（真实 tokenizer 由 `KSANA_V2_MODEL_DIRS` 开启） |
| `test_v1_v2_diff.py` | v1 流式与 v2 对拍，差异必须属于登记的行为变化 |
| `test_serving_chat_v2.py` | 假引擎服务级测试：SSE 顺序、多 choice、usage、logprobs、取消、错误、Qwen3 + Hermes |
| `test_structural_tag.py` | 原生文法路径：v2 发给引擎的文法与 v1 相同，并按模型格式解析（需要 XGrammar 的纯 Python 模块，`KSANA_XGRAMMAR_PYTHON_PATH`） |
| `bench_decode_parse.py` | v1 与 v2 decode + 解析的 CPU 基准（不由 pytest 收集） |

v1 的服务测试 `entrypoints/openai/chat_completion/test_tool_choice.py`、`test_parallel_tool_calls.py`、`test_kimi_k3_serving.py` 按 `impl` 对 v1、v2 参数化。只测试 v1 私有方法的用例保留为只测 v1。

## 12. 替代 v1 的路线

1. 本 MR：v2 完整可用，默认仍为 v1。
2. 在测试环境和灰度上使用 `KSANA_ENABLE_OPENAI_V2=1`，补齐 GPU 冒烟，以及 Kimi K3、Mistral 的真实 tokenizer 对拍。
3. 单独提小 MR，把默认值切到 v2。
4. 观察一个周期后删除 v1：`serving_chat.py`；把 `_preprocess_chat` 的模型分支迁入对应 encoding。各模型逐个迁移为 `BaseFormatOutputParser` 子类后，删除对应的旧 parser 和 `OutputParser` 中的旧接口适配。

第二期的 Responses/Messages 在同一组 `ParserEvent` 上新增 `ResponsesFormatter`、`MessagesFormatter`。请求先转换成 `ChatCompletionRequest`，与 SGLang `serving_responses.py` 的做法相同。
