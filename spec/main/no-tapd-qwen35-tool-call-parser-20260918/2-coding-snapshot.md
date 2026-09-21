## Summary Card【必读】

- 改动范围（implementation_scope）：已完成 `1-change-plan.md §B` 的 4/4 个改动点。新增
  `python/openaiapi/tool_parsers/qwen35_tool_parser.py`（注册名 `qwen35`，类属性
  `structural_tag_model = "qwen_3_5"`）；`tool_parsers/__init__.py` 补 import 与 `__all__`；
  新增 `python/tests/tool_parsers/test_qwen35_tool_parser.py`（接入 master 的公共测试框架：`TestQwen35ToolParser` 继承 `ToolParserTests`/`ParallelToolParserTests`，另加模型专项用例；`44 passed, 1 skipped`）；`csrc/runtime/structured_generation/README.md`
  §4 映射表补 `qwen35 → qwen_3_5`。C++ 零改动。
- 调用链摘要（call_chain_summary）：`POST /v1/chat/completions` → `OpenAIAdapter.chat_completions()` →
  `KsanaOpenAIServingChat.create_chat_completion()` → 约束：`_should_use_structural_tag()`（读
  `structural_tag_model`）→ `get_model_structural_tag()` → C++ 约束编译；解析：流式走
  `extract_tool_calls_streaming()`、非流式走 `extract_tool_calls()` → `DeltaMessage.tool_calls` /
  `ExtractedToolCallInformation.tool_calls` → `prev_tool_call_arr` 长度决定 `finish_reason="tool_calls"`。
- 兼容风险（compat_risks）：不新增对外字段、不改 CLI 语义、不改既有 parser；`qwen35` 只有在显式传
  `--tool-call-parser qwen35` 时才生效，默认行为不变。回滚关注点是两个新文件与两处 3 行内的改动。
- 测试前置（test_prep）：必须从仓库 `python/` 目录设置 `PYTHONPATH=.` 运行 pytest；
  `python/tests/conftest.py` 注册了 `atexit` 钩子，只看 shell 退出码可能漏掉 collection error，
  需同时看 pytest 输出的 passed/error 摘要。端到端验证需要 GPU、模型权重与已编译运行时。
- 需回源（needs_reread）：端到端三类 `tool_choice` 的请求形态回读 `0-clarification.md` §F T09；
  增量单测范围与集成测试判定回读 `1-change-plan.md §E` 与 Env 节。

## Implementation Mapping

1. `python/openaiapi/tool_parsers/qwen35_tool_parser.py`（新增）：移植 vLLM v0.12.0 的
   `qwen3xml_tool_parser.py`；`StreamingXMLToolCallParser` 除 3 处宽捕获收窄为具体异常类型外与上游逐字节一致，外层
   `Qwen35ToolParser(ToolParser)` 改为本地接口（不收 tokenizer、`__init__` 自建 parser 实例、
   新增 `@register_module("qwen35")` 与 `structural_tag_model`），并只保留
   `serving_chat` 实际消费的 `prev_tool_call_arr` 长度语义。
2. `python/openaiapi/tool_parsers/__init__.py`：新增 1 行 import 与 `__all__` 中 1 行类名。
3. `python/tests/tool_parsers/test_qwen35_tool_parser.py`（新增，426 行）：公共框架用例（渲染器 + `ToolParserTestConfig`，随 `test_registry.py` 与注册表对账）与模型专项用例（真实模型输出、纯文本、参数类型、多调用、逐字符流式、空 delta 分支与上游已知限制）；另补一条 reasoning（qwen3）× tool（qwen35）交接用例，覆盖工具测试 README §10 自述的未覆盖点（同一段输出里思考段进 reasoning_content、工具段进 tool_calls、协议标记不泄漏）。公共框架抓出移植段的 3 处上游缺陷——null 退化空串、流式布尔按部分文本判成 false、流式 object 吐 Python 字面量——均已**本地修复**（`_convert_for_json_streaming` 把 None 与空串分开输出 null；非字符串标量与可空字符串整体延迟到参数收尾再转换；延迟分支补 `json.loads` 兜底、字符串类型不做字面量解析），当前 `44 passed, 1 skipped`（无 xfail）。因这 3 处修复 + 3 处宽捕获收窄，本文件与上游 vLLM v0.12.0 不再逐字节一致，其余上游代码仍一致。覆盖 `0-clarification.md` §G 的 T01–T08 与 T10，
   含真实模型输出、纯文本、参数类型、多调用、逐字符流式、空 delta 分支与上游已知限制。
4. `csrc/runtime/structured_generation/README.md`：§4 映射表补一行 `| qwen35 | qwen_3_5 |`。

## Local Self-Check Evidence

- 定向回归：`PYTHONPATH=python:python/tests python -m pytest --noconftest -q python/tests/tool_parsers/test_qwen35_tool_parser.py`，输出 `44 passed, 1 skipped`。
- 整组回归：`PYTHONPATH=python:python/tests python -m pytest --noconftest -q python/tests/tool_parsers`，输出 `310 passed, 11 skipped, 39 xfailed, 15 failed`；其中 15 个失败与纯净 `upstream/master` 完全一致（`internlm` 缺测试模块 + deepseek 既有红），非本次改动引入。
- 静态检查：以仓内 `.pylintrc` 运行 pylint，整文件 **10.00/10**。首轮报出的 3 条 `broad-except`
  落在上游状态机段（160/295/819 行），已把 `except Exception` **收窄为具体异常类型**——与仓库其余
  16 个 ToolParser 的写法一致（它们均为具体类型元组，全仓 parser 无一使用 `except Exception`），
  未加任何 lint 抑制注释。这 3 行因此与上游不再逐字节一致，其余上游代码仍一致。无超长行、无行尾空格、有末行换行。
- 失败路径复验：非法字面量仍走兜底不抛异常（`{"q": "\n{'a': }"}` → 字符串原样返回），
  合法字面量与单引号复杂类型解析结果不变。
- 覆盖率：自建 `sys.settrace` 驱动测得整文件 85.5%（上游状态机段 85.0%），本次新增的 wrapper 段 95.2%。
- 未执行：未做 C++ 编译（本次无 C++ 改动）；端到端服务级验证不在编码环境执行，见下节。

## Verification Handoff【必填，本项目新增】

- 本地自检能力：部分自检。Python 侧单测、静态检查、覆盖率均已完成；真实服务级验证需要 GPU 与模型权重。
- 增量单测范围（unit_test_targets）：`python/tests/tool_parsers/test_qwen35_tool_parser.py`；从 `python/` 目录运行。
- 覆盖缺口对照：
  - `§E T01–T08 单元回归`：已覆盖，25 个用例全过。
  - `§E T09 端到端`：本轮编码环境未覆盖，交由集成验证。
  - `§E 边界场景（裸 < / & / 多行 JSON / 非本格式输出）`：已全部固化为用例——特殊字符 XML 往返、
    多行值、非本格式输出落入 content（F7）。
- 是否需要集成测试：是。需要真实 Qwen3.5-4B 服务与三类 `tool_choice` 请求。
- 已知不确定项（供容器侧失败归因参考）：
  - 验证消费的是分支 `feat/qwen35-tool-call`（基点 `40a089df`）上的工作区/提交；12 个文件共 1 个 commit。
  - 启动服务时 `--tool-call-parser qwen35` 必须与 `--enable-auto-tool-choice` 同时给出，
    否则只走解析、不挂约束，auto 场景的结论不成立。
  - 冷进程首个约束请求会在 `content` 残留 trigger 片段，属已知现象，不应作为本次失败依据。
