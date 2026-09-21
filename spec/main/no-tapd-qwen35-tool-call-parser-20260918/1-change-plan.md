# 1-change-plan：Qwen3.5 XML 工具调用解析支持

### A. 问题分析与方案总述【必填】

- 问题分析（代码调研）：
  - `python/openaiapi/tool_parsers/` 共 16 个 parser 模块，注册名覆盖 `hermes` / `pythonic` / `mistral` /
    `llama3_json` / `kimi_k2` / `glm47` / `deepseek_v3|v31|v32|v4` 等，没有 Qwen3.5 对应的注册名。
  - `structural_tag.py` 与 `serving_chat.py:1405` 已经提供了「parser 类属性 `structural_tag_model` → XGrammar 模型键」
    的现成通道，Qwen3.5 只需提供类属性，无需改 C++。
  - Qwen3.5 的 chat template（`chat_template.jinja` 的 tools 分支）原生教授
    `<tool_call><function=NAME><parameter=NAME>value</parameter></function></tool_call>`，与 XGrammar
    `qwen_3_5` 模板同构；因此不需要在 Python 侧改写 prompt 或请求。
  - 解码侧：`<tool_call>` 在词表中是 id 248058 的**普通** token（`special: False`），`skip_special_tokens=True`
    不会把它吞掉，也不需要在 `adjust_request` 里做特殊处理。
- 方案总体思路：**移植 vLLM v0.12.0 的 `qwen3xml_tool_parser.py`，只改外层适配**。
  选它的理由：a) 上游状态机已经处理了这套 XML 最麻烦的部分（标记跨 token 拆分、参数类型还原、多 tool_call 分段、
  复杂字面量延迟解析），自研等于重写一遍；b) 保持上游状态机逐字节一致后，后续可以持续对上游 diff 拉修复；
  c) 与仓库既有 parser 的组织方式（`ToolParserManager.register_module` + 类属性 `structural_tag_model`）天然对齐，
  改动面只有 Python 侧的 4 个文件，C++ 零改动。
  比选过的另一条路是「在 `serving_chat.py` 里内联解析」——被否，因为会绕开仓库既有的 parser 注册与约束通道，
  且无法被 `--tool-call-parser` 选择。

### B. 代码定位【必填】

- `python/openaiapi/tool_parsers/qwen35_tool_parser.py`（新增，1240 行）—
  移植上游文件；`StreamingXMLToolCallParser`（前 1/3 部分）除 3 处宽捕获收窄为具体异常类型外与上游逐字节一致；仅外层
  `Qwen35ToolParser(ToolParser)` 改为本地接口 — 涉及：`extract_tool_calls(self, model_output, request)`、
  `extract_tool_calls_streaming(self, previous_text, current_text, delta_text, previous_token_ids,
  current_token_ids, delta_token_ids, request)`、类属性 `structural_tag_model = "qwen_3_5"`、
  `@ToolParserManager.register_module("qwen35")`。
- `python/openaiapi/tool_parsers/__init__.py` — 注册模块到包命名空间 — 涉及：新增 1 行 import、
  `__all__` 新增 `"Qwen35ToolParser"`。
- `python/tests/tool_parsers/test_qwen35_tool_parser.py`（新增，309 行）— 回归测试，25 个用例（24 个函数，1 个参数化 ×2），覆盖
  `0-clarification.md` §G 的 T01–T08 与 T10 — 涉及：`make_parser()` / `drive()` / `assemble()` 三个测试辅助函数。
- `csrc/runtime/structured_generation/README.md` — §4 模型映射表补一行 — 涉及：表格行
  `| qwen35 | qwen_3_5 |`。

### C. 调用链影响【必填】

- `ToolParserManager.get_tool_parser("qwen35")` — 调用方：`python/openaiapi/serving_chat.py:97`
  （服务初始化时按 `--tool-call-parser` 取类），失败会抛 KeyError 导致服务起不来。
- `structural_tag_model` — 调用方：`python/openaiapi/serving_chat.py:1405-1407`（读 `getattr(self.tool_parser,
  "structural_tag_model", None)`），再经 `python/openaiapi/tool_parsers/structural_tag.py:36/57/62/89` 决定
  是否启挂 XGrammar 模板。
- parser 实例化 — 调用方：`python/openaiapi/serving_chat.py:297`（判定是否需要结构化约束）与 `:1232`
  （非流式解析），均为每请求 `self.tool_parser()`；因此 `__init__` 会被每请求调用两次。
- `prev_tool_call_arr` — 调用方：`python/openaiapi/serving_chat.py:706-707` 与 `:785-786`，两处都只做
  `len(...) > 0` 判断，用于产出 `finish_reason="tool_calls"`；另有
  `python/tests/test_xgrammar_request_converter.py:761` 做真值断言。
- `csrc/runtime/structured_generation/README.md` — 纯文档，无代码调用方。

### E. 测试要点【必填】

- T01–T08 逐条落在 `python/tests/tool_parsers/test_qwen35_tool_parser.py`（映射关系见 `0-clarification.md` §G），
  运行方式：仓库根目录下 `PYTHONPATH=python:python/tests python -m pytest --noconftest -q python/tests/tool_parsers/test_qwen35_tool_parser.py`。
- T09 端到端：起真实 Qwen3.5-4B 服务，分别以 `tool_choice=none` / 指定函数名 / `auto` + 非 strict 发请求，
  断言 `tool_calls` 的有无与内容。
- 本阶段补充的边界场景：
  - 参数值含裸 `<` / `&` / 多行 JSON：`arguments` 必须仍是合法 JSON 字符串（离线验证已过）。
  - 模型输出非本格式（`<function_calls>` / `<invoke>`）：必须全部落入 `content`，`tool_calls` 为空。
  - 流式最后一步 `delta_text` 为空但带 token id：返回空 content 的 DeltaMessage，而不是崩或重复发。
- 判定标准均为二元：用例通过/不通过，或 `arguments` 字符串逐字节相等。

### G. 风险待办【必填，可为空】

- R1 冷进程首个挂 structural tag 的请求会在 `content` 残留 `'tool_call>\n'` 片段；已确认与本 parser 无关
  （普通请求免疫、parser 拿到该文本时 `<` 已缺失），但根因在 xgrammar 触发路径，未修，属遗留。
- R3 外部压测出现 398 条 `not well-formed (invalid token)` 告警，落在逐字节上游代码段；离线用 9 类畸形流未复现，
  需要后续用真实响应体（responses.jsonl）定位，未阻塞本次合入。
- R5 与上游的偏离：3 处 `except Exception` 收窄为具体异常类型（160 行兜底 / 295 行 XML 解析兜底 /
  819 行字面量解析兜底），原因见 `0-clarification.md §J R5`。收窄后该段不再是逐字节一致，
  后续同步上游时需把这 3 行一并核对。
- 待办：`python/tests/test_xgrammar_request_converter.py` 的 2 行参数补充与他人测试文件里的 4 个既有红用例，
  按「不动别人的文件」原则挂起，见 `0-clarification.md` §K。

### Env 执行环境提示【必填，本项目新增】

- 能否在编码环境内做语法/类型级自检？**能**。改动全在 Python 侧，仓库 `python/` 目录下可直接跑 pytest；
  本地已跑 `25 passed`。另用仓内 `.pylintrc` 跑过 pylint，整文件 `10.00/10`（首轮报出上游段 3 条
  `broad-except`，已按仓库其余 parser 的写法把 `except Exception` 收窄为具体异常类型，见 §G R5）。
- 是否涉及需要容器内才能验证的行为？**涉及**。T09 需要起真实服务（GPU + 模型权重 + 已编译的运行时），
  以及 4B / 35B 模型的端到端请求。
- 建议的验证范围（增量单测目标）：`python/tests/tool_parsers/test_qwen35_tool_parser.py` 全部 25 个用例。
  实测行覆盖 85.5%（上游状态机段 85.0%、其中新增的 wrapper 段 95.2%）。
- 是否预判需要集成测试：**是**。解析器的最终正确性取决于模型真实输出与约束共同作用，单测只能覆盖
  解析链路。建议自动化程度：可全自动（脚本起服务 + curl 三类 tool_choice + 断言响应体）。
