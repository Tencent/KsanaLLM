## 0. Summary Card【必读】

- 检索是否命中：命中；命中文档数：3（另 1 篇弱相关）
- 关键结论数：6；待确认缺口数：4
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】

以 `tool_parser` / `reasoning_parser` / `chat_template` / `DSML` / `structural tag` / `OpenAI` 关键词检索 `ai_docs/`：

- **强命中** `ai_docs/code_wiki/2.3. 函数调用与结构化输出.md` — 本需求的主要机制来源：
  - §2.1/2.2 `ToolParser` 抽象基类与 `ToolParserManager`（`get_tool_parser` 按注册名返回、未注册抛 `KeyError`、支持 `import_tool_parser` 外部加载）；
  - §2.3 各模型解析器注册表：`DeepSeekV32ToolParser`（`deepseek_v32`，DSML `<｜function_calls>` + `<｜invoke name=…>`，参数支持 XML 或直接 JSON）、`DeepSeekV4ToolParser`（外层块改 `<｜tool_calls>`）；
  - §3.2 `ReasoningParser` 契约与 `ReasoningParserManager`（`register_module` 支持一次注册多个别名）；§3.3.1 明确 `Qwen3ReasoningParser` 当前注册 `qwen3`/`glm45`/`deepseek_v4`，用 `<think>`/`</think>` 切分；
  - §1.4 `tool_call_parser`/`reasoning_parser` 配置项与 `response_format` 共同决定解析路径；
  - §4.3/4.4 OpenAI 消息 → 模型模板的转换与 chat_templates 工具模板。
- **强命中** `ai_docs/code_wiki/2.2. OpenAI兼容API.md` — 服务侧接入点：`OpenAIConfig` 承载 `tool_call_parser`/`reasoning_parser` 等开关（§行 108），`add_openai_routes` 先 `load_chat_template` 再构造 `OpenAIAdapter` 并 `register_all_routes`（§行 119）。
- **命中** `ai_docs/code_wiki/2.1. 推理服务入口与端点.md`、`12.1. 配置体系与部署构建.md`（弱相关：服务入口与配置体系，用于定位 `tool_call_parser` 配置来源，不含解析器细节）。
- **未命中**：`encoding_dsv41`、`DSML 空格标签`、`reasoning effort`、`V4.1` 相关文档 0 命中；`ai_docs/modules.md` 仅作为子域匹配索引（命中 `main` 兜底），不计入知识命中。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】

1. **解析器必须走注册表，不能硬编码分支**（2.3 §2.1/2.2）：新格式要么注册到 `ToolParserManager`（`@ToolParserManager.register_module("deepseek_v41")`），要么被 `get_tool_parser` 抛 `KeyError`；本次做法是新增 `DeepSeekV41ToolParser` 并让 `tool_parsers/__init__.py` 导入，与既有 V3/V3.1/V3.2/V4 家族一致。
2. **解析器家族的复用方式是继承 + 类属性覆盖**（2.3 §2.3）：V4 只改外层块名、V4.1 再加前导空格，因此正确做法是把 token/regex 表驱动化后由子类只声明名字；这解释了本次 `deepseekv32_tool_parser.py` 的重构动机（若在子类重写 `__init__`，streaming 与非 streaming 的两套 regex 会重复维护）。
3. **reasoning 解析器是按名注册的别名集合**（2.3 §3.3.1）：`Qwen3ReasoningParser` 已经服务 `qwen3`/`glm45`/`deepseek_v4`，V4.1 复用同一 `<think>` 约定时**只需把 `deepseek_v41` 加进注册列表**，不要新建解析器。
4. **thinking 是否开启由请求字段决定**（2.3 §1.4 + `python/openaiapi/utils.py`）：`chat_template_kwargs.thinking` 是 V3/V4 系的显式开关，新增模型类型时必须同步 `get_enable_thinking_from_request` 的白名单，否则 reasoning 解析器存在但永远拿不到 `thinking=True`。
5. **structural tag 与解析器是同一注册项的两面**（2.3 §1.2/§1.4：两段式协作「Python 入参 → 运行时生成」）：`tool_parsers/structural_tag.py` 通过解析器类的 `structural_tag_model` 反查 XGrammar 的模型名，`None` 表示该类没有 native tag 能力 —— 因此`structural_tag_model` 是「是否走 native 约束」的唯一开关，改它等于改约束行为。
6. **chat template 有两条路**（2.2 §行 119 + 2.3 §4.3）：非 DeepSeek 系走 `apply_hf_chat_template` / `parse_chat_messages_futures`；DeepSeek 系（v3.2/v4）走自带的 `encoding_dsv*` 编码器，由 `serving_chat` 按 `tool_call_parser` 置开关。V4.1 属于后者，且必须**新增第三个开关**而不是复用 `use_deepseek_v4_encoding`（三种格式互不兼容）。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】

1. **`structural_tag_model = None` 的实际后果** — ai_docs 未描述「无 native tag 时会回落到 legacy generic-JSON 约束」这一行为 — 假设：`request_converter` 的 `_get_model_tool_structural_tag` 返回 None 后，`_get_guided_json_from_tool` 会接管并设置 `json_schema` — 影响：见 §D 与 go_only 报告 C-1，若假设成立则 `tool_choice="required"`/named 在 V4.1 上不可用，而代码注释把它描述为 "unconstrained"。
2. **图片内容块的线上可达性** — ai_docs 未覆盖 V4.1 的图片占位符设计 — 假设：`openai_adapter` 的多模态早退分支（`image_url`/`video_url`/`audio_url` 无插件即报错）会先于编码器拦下真实图片请求，编码器内的 image 块路径主要用于 golden fixture — 影响：若客户端能用别的块类型绕过早退分支，图片会只变成占位符而没有任何图像数据。
3. **XGrammar 升级的联动点** — ai_docs 未覆盖 `python/openaiapi/_xgrammar` 的按路径加载 — 假设：bump `GIT_TAG` 后上游三个模块的相对路径不变 — 影响：若上游改了目录，升级时会出现「tag 升了但模块加载不到」的新故障点（cmake 注释已提醒）。
4. **V4.1 引擎侧对占位符 token 的处理** — 属 `support_dsv41_flash` / 后续 module 需求，本需求假设 `<｜deepseek_image｜>` 只是普通文本 token — 影响：若引擎侧将来加视觉支持，需要重新对齐占位符与多模态数据的传递方式（当前 `mm_data_future = None`）。

## D. 供 review 核对的约束清单【必填，可为空】

- V3.2 / V4 的 token 与 regex 在表驱动重构后必须与重构前逐字符一致（`bot_token` / `eot_token` / `function_calls_regex` / `invoke_begin_regex` / `parameter_regex` / streaming regex）。
- V4.1 解析器只接受带空格的 DSML 标签；无空格形式在两个方向上都必须解析不出 tool call。
- `encode_messages` 对官方 release 的 5 个 golden fixture 逐字节一致。
- reasoning effort 只接受 `low`/`high`/`max` 或 `[1,100]` 整数，非法值回落 `high` 并 warning；前缀只在 thinking 模式 + 首条消息渲染。
- V4.1 只在确有 tools 时补空 system 消息；无 tools 的对话不得多出 `<｜System｜>`。
- `DeepSeekV41ToolParser.structural_tag_model` 必须是 `None`（与 XGrammar pin 未升级一致），且**不得**因此让 `tool_choice="required"`/named 走入与 DSML 冲突的 legacy JSON 约束（见 FIX-1）。
- tool 上的 `namespace` 被丢弃、`search::lookup` 整串透传，属有意的 sglang 对齐行为，不得在解析两侧单独改动。
