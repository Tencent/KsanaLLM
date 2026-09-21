---
spec_version: "1"
spec_type: change
id: "no-tapd-qwen35-tool-call-parser-20260918"
status: ready
subdomain: main
cross_subdomains: []
complexity: L
work_type: feature
---

# Qwen3.5 XML 工具调用解析支持

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（为 Qwen3.5 增加可用的 ToolParser，打通 auto tool choice 的约束与解析）。

### B. 目标（goal）

Qwen3.5 的对话模板已经在 system 段里原生教了一套 XML 工具调用格式
（`<tool_call><function=NAME><parameter=NAME>value</parameter></function></tool_call>`），
XGrammar v0.2.5 也提供了对应的约束模板键 `qwen_3_5`。但 KsanaLLM 的
`python/openaiapi/tool_parsers/` 里没有任何 Qwen3.5 的 ToolParser，注册表中不存在
`qwen35` 这个名字，`--tool-call-parser` 没有可填值。因此给 Qwen3.5 开
`--enable-auto-tool-choice` 时，约束侧没有模板可挂、解码侧没有 parser 可解，工具调用只能
以裸文本形式吐进 `content`。

本次移植 vLLM v0.12.0 的 `qwen3xml_tool_parser.py`，注册为 `qwen35`，并把四个环节都实测通过：
prompt 模板（模型侧已原生支持）、约束（`structural_tag_model = "qwen_3_5"`）、解码
（`<tool_call>` 的词表 id 248058 且 `special: False`）、解析（新增 parser）。

**结论：为 Qwen3.5 补齐注册名 `qwen35` 的 ToolParser，使 auto tool choice 具备完整的约束与解析能力，不改动 C++ 与既有 parser。**

### C. 非目标（non_goals）

- 不改 C++：约束侧复用既有的 `ToolParser.structural_tag_model → XGrammar 模型键`通道。
- 不适配 Qwen3 / Qwen3-Coder 等其它型号：其 chat template 是否也教这套 XML 未做验证。
- 不改 `serving_chat.py` 的 `finish_reason`、reasoning 拆分等既有逻辑。
- 不动上游状态机的解析逻辑：`StreamingXMLToolCallParser`（文件前 1/3 部分）与上游保持逐字节一致以便同步上游修复；唯一偏离是 3 处宽捕获收窄为具体异常类型（见 §E I1、§J R5）。

### D. 影响面（impact_surface）

- `python/openaiapi/tool_parsers/qwen35_tool_parser.py`（新增）
- `python/openaiapi/tool_parsers/__init__.py`
- `python/tests/tool_parsers/test_qwen35_tool_parser.py`（新增）
- `csrc/runtime/structured_generation/README.md`

### E. 行为不变量（invariants）

- I1 `python/openaiapi/tool_parsers/qwen35_tool_parser.py` 的 `StreamingXMLToolCallParser` 类体与 vLLM v0.12.0 同名文件逐字节一致，**例外为 3 处 `except Exception` 收窄为具体异常类型**（见 §J R5）；除这 3 行外不得出现其它差异。
- I2 `<function=` 与 `<parameter=` 不是单 token，逐字符流式输入与一次性输入必须得到相同的 `(name, arguments)`。
- I3 不含工具调用标记的纯文本输出不产生 tool_calls，`content` 与输入逐字节相同。
- I4 一次响应内多个 `<tool_call>` 的 `DeltaToolCall.index` 互不相同且从 0 递增。
- I5 参数值按 tool schema 还原类型：`days` 声明为 `integer` 时输出 JSON 数字 `3`，不是字符串 `"3"`。
- I6 `Qwen35ToolParser.prev_tool_call_arr` 的对外语义仅为「非空/长度」，仓库内没有按字段读取它的调用方。
- I7 注册名 `qwen35` 与 `structural_tag_model = "qwen_3_5"` 同时存在，`ToolParserManager.get_tool_parser("qwen35")` 可取到该类。

### F. 功能分支（functional_branches）

- F1 非流式：`extract_tool_calls(model_output, request)` 一次性解析。
- F2 流式：`extract_tool_calls_streaming(...)`，标记跨 chunk 拆分。
- F3 `tool_choice=none`：不产生 tool_calls。
- F4 `tool_choice` 指定具体函数名：强制产生该函数的调用。
- F5 `tool_choice=auto` 且 tool 未声明 `strict`：正常约束且不报错。
- F6 失败路径：模型在 `</tool_call>` 之后继续输出文本时，该文本不发射（上游 `text_content_buffer` 仅在 `tool_call_index == 0` 时发射）。
- F7 失败路径：模型输出非本格式的工具调用（如 `<function_calls>` / `<invoke>`），全部落入 `content`，tool_calls 为空。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 直接喂模型真实输出（含 `</think>` 与一段 `<tool_call>`）
  expect: `tools_called=True`、1 个 tool_call、`arguments == '{"city": "Beijing"}'`、`content` 保留 `</think>` 前的推理文本
  covers: I3 / F1
  check_type: unit
  check_id: test_real_model_output_yields_tool_call_and_keeps_reasoning

- id: T02
  scenario: 纯文本回答
  expect: `tools_called=False`、`tool_calls == []`、`content` 原样
  covers: I3 / F1
  check_type: unit
  check_id: test_plain_answer_is_not_a_tool_call

- id: T03
  scenario: 一个调用含 `city`(string) 与 `days`(integer) 两个参数
  expect: `arguments == '{"city": "上海", "days": 3}'`（数字不带引号）
  covers: I5 / F1
  check_type: unit
  check_id: test_parameter_types_follow_the_tool_schema

- id: T04
  scenario: 一次响应两个 `<tool_call>`
  expect: 两个 tool_call，`arguments` 分别为北京/上海
  covers: I4 / F1
  check_type: unit
  check_id: test_two_tool_calls_in_one_response

- id: T05
  scenario: 逐字符流式喂入 T01 的真实输出
  expect: 结果与一次性解析一致（`[("get_weather", '{"city": "Beijing"}')]`），且 `content` 等于第一个 `<tool_call>` 之前的文本
  covers: I2 / F2
  check_type: unit
  check_id: test_characterwise_stream_matches_one_shot

- id: T06
  scenario: `</tool_call>` 之后再跟一句自然语言
  expect: `content == ""`（上游限制，钉住已知行为）
  covers: F6
  check_type: unit
  check_id: test_text_after_the_tool_call_is_dropped_upstream_behaviour

- id: T07
  scenario: 流式喂入两个 tool_call
  expect: 两个调用按 index 区分且内容正确
  covers: I4 / F2
  check_type: unit
  check_id: test_multi_tool_call_stream_indices_are_distinct

- id: T08
  scenario: 流式最后一步 `delta_text` 为空但携带 token id，且工具调用已全部闭合
  expect: 返回 `content == ""` 的 DeltaMessage（外层据此补出 tool_call 字段）；若仍有未闭合调用则返回 None
  covers: F2
  check_type: unit
  check_id: test_empty_delta_after_closed_calls_returns_empty_content / test_empty_delta_with_open_call_returns_none

- id: T09
  scenario: 真实服务上按 F3/F4/F5 发请求
  expect: `tool_choice=none` 无 tool_calls；named 命中指定函数；auto+非 strict 正常返回
  covers: F3 / F4 / F5
  check_type: sandbox
  check_id: 端到端 5 场景（见 3-verify-report.md §C）

- id: T10
  scenario: 评审反馈「用例偏简单」后扩充的回归集（24 个函数 / 25 个用例）
  expect: 全过；新增覆盖此前未测的路径——boolean 参数类型 / 值含 `< > & " '` 的 XML 转义往返 /
    object·array 走 `ast.literal_eval` / string 型参数不被当 JSON 重解析 / 多行值与空值 /
    漏 `</parameter>` 自动补闭合 / 漏外层 `<tool_call>` / 退化输入不抛异常 /
    分片切在标记 token 中间 / 流式多参数与一次性逐字节一致 / 前置文本先出 content /
    实例复用不串状态 / 生成被截断时产出非法 JSON（见 §J R6）
  covers: I2 / I3 / I5 / I6 / F1 / F2 / F6 / F7
  check_type: unit
  check_id: python/tests/tool_parsers/test_qwen35_tool_parser.py（25 项全量）

### I. 回退方案（rollback）

- 代码侧：删除新增的 `qwen35_tool_parser.py` 与 `test_qwen35_tool_parser.py`，revert `tool_parsers/__init__.py` 与 `README.md` 的 3 行改动。
- 运行期：`qwen35` 不是默认值，启动时不传 `--tool-call-parser qwen35` 即不受影响；已启动服务改回原 parser 重启即可。

### J. 风险备注（risk_notes）

- R1 冷进程内首个挂 structural tag 的请求，`content` 会残留 `'tool_call>\n'` 片段（`tool_calls` 始终正确）；三个探针确认与 ToolParser 无关、普通请求免疫，缓解方式是服务起来后先发一个废约束请求。
- R2 上游会丢弃 `</tool_call>` 之后的文本（F6）；模型模板本身写明调用后不得再有文本，属已知限制。
- R3 外部压测 319 个请求期间出现 398 条 `qwen35_tool_parser.py` 的 `not well-formed (invalid token)` 告警，位于逐字节上游代码段；离线用 9 类畸形流未复现，影响面未定量。
- R4 复杂类型参数走 `ast.literal_eval` 延迟解析，非法字面量会退化为字符串，不报错。
- R5 与上游的偏离：上游状态机有 3 处 `except Exception`（解析失败兜底／XML 解析兜底／字面量解析兜底），CI 静态检查判 `broad-except`。处理方式是**收窄为具体异常类型**而非加 lint 抑制注释——仓库其余 16 个 ToolParser 均为具体类型元组，收窄后风格与之统一。代价：收窄了失败路径的兜底范围，上游段不再是逐字节一致（除这 3 行仍一致）；已用探针验证非法字面量仍走兜底（`{"q": "\\n{'a': }\\n"}`）。
- R6 **已确认的已知限制，本次不修**（等与同事确认后单独立项）：生成在 `</function>` 之前被截断时，`arguments` 不是合法 JSON（如 `{"path": "/a.txt", "body": "hello`），而 `tools_called` 仍为 `True`。触发条件是 `max_tokens` / `max_token_len` 截断——约束解码只保证每个前缀合法，不保证生成跑完。已用 2 条参数化用例钉住。定位难点在于本仓库 `finish_reason` 恒为 `"stop"`、从不报 `length`，客户端无从判断；其他 parser 的处理也不统一（`deepseek_v32` 不发、`deepseek_v3`/`v31`/`kimi_k2` 只告警、`pythonic` 家族补右括号、我们不处理），根因应另立一项。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [ ] [?] 是否在别人维护的 `python/tests/test_xgrammar_request_converter.py` 补 2 行参数（约束命中与往返各一处，作者 ethanyczeng/winminkong；当前决定一律不动别人的测试文件）。
- [ ] [?] 是否删除 `Qwen35ToolParser.__init__` 里的 `logger.info("Successfully import tool parser ...")`：全仓仅此一处，且 `serving_chat.py` 每请求实例化 parser 两次，等于每请求刷 2 行；两个独立 review 均建议删除。
- [x] 类名 `Qwen35ToolParser`：对外契约是注册名 `qwen35`；文件内上游状态机段（`StreamingXMLToolCallParser`）仍与 vLLM v0.12.0 逐字节一致，便于后续对上游 diff。
