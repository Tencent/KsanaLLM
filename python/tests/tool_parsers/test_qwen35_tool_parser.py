# Copyright 2026 Tencent Inc.  All rights reserved.

from typing import Any, Sequence

import pytest

from openaiapi.openai_protocol import ChatCompletionRequest

from .common_tests import (
    ParallelToolParserTests,
    ToolParserTestConfig,
    ToolParserTests,
)
from .utils import (
    CallSpec,
    make_request,
    make_tool_parser,
)

# ---------------------------------------------------------------------------
# 模型渲染器与公共测试配置
# ---------------------------------------------------------------------------


def _render_value(value: Any) -> str:
    """按模型实际输出形态渲染参数值：标量用字面量，容器用 Python 字面量（单引号）。"""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (list, dict)):
        return repr(value)
    return str(value)


def render_qwen35(content: str, calls: Sequence[CallSpec]) -> str:
    rendered = content
    for name, arguments in calls:
        rendered += f"<tool_call>\n<function={name}>\n"
        for key, value in arguments.items():
            rendered += f"<parameter={key}>\n{_render_value(value)}\n</parameter>\n"
        rendered += "</function>\n</tool_call>"
    return rendered


CONFIG = ToolParserTestConfig(
    parser_name="qwen35",
    renderer=render_qwen35,
    # <function= / <parameter= 不是单 token（只有 <tool_call>/</tool_call> 是），
    # 被拆开的标记流式进入时仍须还原，因此这里全部列为协议标记。
    protocol_markers=(
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
    ),
)


class TestQwen35ToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 Qwen3.5 XML 工具调用格式的完整/流式解析能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        return CONFIG


# ---------------------------------------------------------------------------
# 模型专项：Qwen3.5 真实输出样本与上游已知限制
# ---------------------------------------------------------------------------

# qwen3.5-35B-A3B 在 get_weather 提问上的原始输出（thinking 开着）。
REAL_OUTPUT = (
    "1.  **Identify User Intent**: call get_weather.\n"
    "</think>\n\n"
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n"
    "</function>\n</tool_call>"
)

TWO_CALLS = ("<tool_call>\n<function=get_weather>\n<parameter=city>\n北京\n</parameter>\n"
             "</function>\n</tool_call>\n"
             "<tool_call>\n<function=get_weather>\n<parameter=city>\n上海\n</parameter>\n"
             "</function>\n</tool_call>")

# 覆盖 string / object / array / integer / boolean 五种参数类型。
SEARCH_REQUEST = ChatCompletionRequest(
    messages=[],
    model="test-model",
    tools=[{
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "opts": {"type": "object"},
                    "tags": {"type": "array"},
                    "limit": {"type": "integer"},
                    "flag": {"type": "boolean"},
                },
                "required": ["query"],
            },
        },
    }],
)


def wrap(body: str) -> str:
    """把参数块包成一次 search 调用。"""
    return f"<tool_call>\n<function=search>\n{body}</function>\n</tool_call>"


# 两个参数的完整调用，供截断用例从中切前缀。
FULL_CALL = wrap("<parameter=query>\nhello world\n</parameter>\n<parameter=limit>\n7\n</parameter>")


@pytest.fixture
def parser(monkeypatch):
    parser_instance, markers = make_tool_parser(CONFIG, monkeypatch)
    return parser_instance, markers


def drive(parser_instance, chunks, request=None):
    """按 chunk 依次喂入，收集流式正文与工具调用片段。"""
    content = ""
    tool_calls = []
    full_text = ""
    for chunk in chunks:
        previous_text = full_text
        full_text += chunk
        message = parser_instance.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=full_text,
            delta_text=chunk,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=request or make_request(),
        )
        if message is None:
            continue
        if message.content:
            content += message.content
        if message.tool_calls:
            tool_calls.extend(message.tool_calls)
    return content, tool_calls


def assemble(tool_calls):
    """Merge streamed DeltaToolCall chunks by index into (name, arguments)."""
    merged: dict[int, tuple[str | None, str]] = {}
    for call in tool_calls:
        name, arguments = merged.get(call.index, (None, ""))
        if call.function is not None:
            if call.function.name:
                name = call.function.name
            if call.function.arguments:
                arguments += call.function.arguments
        merged[call.index] = (name, arguments)
    return [merged[index] for index in sorted(merged)]


def test_real_model_output_yields_tool_call_and_keeps_reasoning(parser):
    """真实 35B 输出（带 thinking 前缀）只消费工具段，推理内容留在正文。"""
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(REAL_OUTPUT, make_request())

    assert result.tools_called is True
    assert [call.function.name for call in result.tool_calls] == ["get_weather"]
    assert result.tool_calls[0].function.arguments == '{"city": "Beijing"}'
    assert result.content == "1.  **Identify User Intent**: call get_weather.\n</think>\n\n"


def test_plain_answer_is_not_a_tool_call(parser):
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls("北京今天晴，25 度。", make_request())

    assert result.tools_called is False
    assert result.tool_calls == []
    assert result.content == "北京今天晴，25 度。"


def test_two_tool_calls_in_one_response(parser):
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(TWO_CALLS, make_request())

    assert [call.function.arguments for call in result.tool_calls] == \
        ['{"city": "北京"}', '{"city": "上海"}']


def test_boolean_parameter_follows_the_tool_schema(parser):
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(
        wrap("<parameter=query>\nx\n</parameter>\n<parameter=flag>\ntrue\n</parameter>"), SEARCH_REQUEST)

    assert result.tool_calls[0].function.arguments == '{"query": "x", "flag": true}'


def test_special_characters_survive_the_xml_round_trip(parser):
    """值里的 < > & " ' 会被预处理器转义后再交给 XML 解析，最终必须原样还原。"""
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(
        wrap('<parameter=query>\nA&B <C> "D" \'E\'\n</parameter>'), SEARCH_REQUEST)

    assert result.tool_calls[0].function.arguments == \
        '{"query": "A&B <C> \\"D\\" \'E\'"}'


def test_object_and_array_parameters_use_python_literals(parser):
    """object / array 型参数由模型以 Python 字面量给出（单引号），走 ast.literal_eval 还原。"""
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(
        wrap("<parameter=query>\nx\n</parameter>\n<parameter=opts>\n{'a': 1, 'b': [2, 3]}\n"
             "</parameter>\n<parameter=tags>\n['p', 'q']\n</parameter>"), SEARCH_REQUEST)

    assert result.tool_calls[0].function.arguments == \
        '{"query": "x", "opts": {"a": 1, "b": [2, 3]}, "tags": ["p", "q"]}'


def test_string_typed_parameter_is_not_reparsed_as_json(parser):
    """声明为 string 的参数即使内容长得像 JSON，也必须原样当字符串。"""
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(
        wrap('<parameter=query>\n{"a": 1}\n</parameter>'), SEARCH_REQUEST)

    assert result.tool_calls[0].function.arguments == '{"query": "{\\"a\\": 1}"}'


def test_multiline_value_keeps_its_newlines(parser):
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(
        wrap("<parameter=query>\nline1\nline2\nline3\n</parameter>"), SEARCH_REQUEST)

    assert result.tool_calls[0].function.arguments == '{"query": "line1\\nline2\\nline3"}'


def test_empty_parameter_value_yields_empty_string(parser):
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(
        wrap("<parameter=query>\n\n</parameter>"), SEARCH_REQUEST)

    assert result.tool_calls[0].function.arguments == '{"query": ""}'


def test_missing_parameter_close_tag_is_recovered(parser):
    """模型漏掉 </parameter> 直接给 </function>：自动补闭合后仍须是合法 JSON。"""
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(
        "<tool_call>\n<function=search>\n<parameter=query>\nabc\n</function>\n</tool_call>",
        SEARCH_REQUEST)

    assert result.tool_calls[0].function.arguments == '{"query": "abc"}'


def test_function_tag_without_tool_call_wrapper(parser):
    """模型偶尔漏掉外层 <tool_call>，只给 <function=...>。"""
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(
        "<function=search>\n<parameter=query>\nx\n</parameter>\n</function>", SEARCH_REQUEST)

    assert result.tools_called is True
    assert result.tool_calls[0].function.arguments == '{"query": "x"}'


@pytest.mark.parametrize("cut, arguments", [
    (FULL_CALL.index("world") + 3, '{"query": "hello wor'),          # 截在参数值中途
    (FULL_CALL.index("</function>"), '{"query": "hello world", "limit": 7'),  # 截在 </function> 前
])
def test_generation_truncated_before_function_end_yields_unparseable_arguments(parser, cut, arguments):
    """钉住上游限制：生成在 </function> 之前被截断时，arguments 不是合法 JSON。

    约束解码只保证每个前缀合法，不保证生成跑完；本仓库的 finish_reason 也不报 length，
    所以这种调用会以 tools_called=True + 非法 arguments 的形式静默返回。
    """
    parser_instance, _ = parser
    result = parser_instance.extract_tool_calls(FULL_CALL[:cut], SEARCH_REQUEST)

    assert result.tools_called is True
    assert result.tool_calls[0].function.arguments == arguments


def test_degenerate_inputs_do_not_raise(parser):
    """空输入 / 只有起始标记 / 只有一串结束标记：不许抛异常，也不许凭空造 tool_call。"""
    parser_instance, _ = parser
    for text in ("", "<tool_call>", "</tool_call></function></parameter>"):
        result = parser_instance.extract_tool_calls(text, SEARCH_REQUEST)
        assert result.tools_called is False
        assert result.tool_calls == []


def test_characterwise_stream_matches_one_shot(parser):
    """<function= / <parameter= 不是单 token，标记会被拆开送达。"""
    parser_instance, _ = parser
    content, tool_calls = drive(parser_instance, list(REAL_OUTPUT))

    assert assemble(tool_calls) == [("get_weather", '{"city": "Beijing"}')]
    assert content == REAL_OUTPUT.split("<tool_call>")[0]


def test_text_after_the_tool_call_is_dropped_upstream_behaviour(parser):
    """钉住上游 vLLM v0.12.0 的限制：</tool_call> 之后的文本只进缓冲，永不发射。"""
    parser_instance, _ = parser
    chunks = ['<tool_call>\n<function=get_weather>\n<parameter=city>\n北京\n'
              '</parameter>\n</function>\n</tool_call>\n', '祝你好运！']
    content, tool_calls = drive(parser_instance, chunks)

    assert assemble(tool_calls) == [("get_weather", '{"city": "北京"}')]
    assert content == ""


def test_multi_tool_call_stream_indices_are_distinct(parser):
    parser_instance, _ = parser
    _, tool_calls = drive(parser_instance, list(TWO_CALLS))

    assert assemble(tool_calls) == [("get_weather", '{"city": "北京"}'),
                                    ("get_weather", '{"city": "上海"}')]


def test_empty_delta_after_closed_calls_returns_empty_content(parser):
    """模型分次输出时 delta_text 为空但仍有 token id：无未闭合调用则回空 content。"""
    parser_instance, _ = parser
    drive(parser_instance, list(TWO_CALLS))
    message = parser_instance.extract_tool_calls_streaming(
        previous_text=TWO_CALLS, current_text=TWO_CALLS, delta_text="",
        previous_token_ids=[], current_token_ids=[0], delta_token_ids=[0],
        request=make_request())

    assert message is not None
    assert message.content == ""


def test_empty_delta_with_open_call_returns_none(parser):
    parser_instance, _ = parser
    partial = "<tool_call>\n<function=get_weather>\n<parameter=city>\n北京\n</parameter>\n"
    drive(parser_instance, [partial])
    message = parser_instance.extract_tool_calls_streaming(
        previous_text=partial, current_text=partial, delta_text="",
        previous_token_ids=[], current_token_ids=[0], delta_token_ids=[0],
        request=make_request())

    assert message is None


def test_chunks_split_inside_marker_tokens(parser):
    """分片切在 <tool_call> 与 <function= 的中间。"""
    parser_instance, _ = parser
    chunks = ["<tool", "_call>\n<func", "tion=search>\n<param",
              "eter=query>\nhi\n</parameter>\n</function>\n</tool_call>"]
    _, tool_calls = drive(parser_instance, chunks, request=SEARCH_REQUEST)

    assert assemble(tool_calls) == [("search", '{"query": "hi"}')]


def test_streamed_multi_parameter_matches_one_shot(parser):
    """逐字符流式喂一个多参数调用，结果须与一次性解析逐字节相同。"""
    parser_instance, _ = parser
    text = wrap("<parameter=query>\n你好\n</parameter>\n<parameter=limit>\n7\n</parameter>")
    expected = parser_instance.extract_tool_calls(text, SEARCH_REQUEST) \
        .tool_calls[0].function.arguments
    _, tool_calls = drive(parser_instance, list(text), request=SEARCH_REQUEST)

    assert assemble(tool_calls) == [("search", expected)]


def test_text_before_the_call_is_streamed_as_content(parser):
    parser_instance, _ = parser
    chunks = ["让我查一下。\n",
              "<tool_call>\n<function=search>\n<parameter=query>\nx\n"
              "</parameter>\n</function>\n</tool_call>"]
    content, tool_calls = drive(parser_instance, chunks, request=SEARCH_REQUEST)

    assert content == "让我查一下。\n"
    assert assemble(tool_calls) == [("search", '{"query": "x"}')]


def test_second_call_starting_before_the_first_closes(parser):
    """两个调用连写、前一个忘了收尾：须被自动补闭合切成两个独立调用。"""
    parser_instance, _ = parser
    text = ("<tool_call>\n<function=search>\n<parameter=query>\na\n</parameter>\n"
            "<tool_call>\n<function=search>\n<parameter=query>\nb\n</parameter>\n"
            "</function>\n</tool_call>")
    _, tool_calls = drive(parser_instance, list(text), request=SEARCH_REQUEST)

    assert assemble(tool_calls) == [("search", '{"query": "a"}'),
                                    ("search", '{"query": "b"}')]


def test_reasoning_and_tool_call_are_split_between_fields(monkeypatch):
    """交付链路交接：同一段输出先过 reasoning parser（qwen3）再过 tool parser（qwen35）。

    与 `serving_chat` 非流式路径一致（先 extract_reasoning_content，再对剩余 content
    调 extract_tool_calls）：思考段只进 reasoning_content，工具段只进 tool_calls，
    content 里不再残留任何协议标记。
    """
    from reasoning.common_tests import ReasoningParserTestConfig
    from reasoning.utils import make_reasoning_parser

    reasoning_parser = make_reasoning_parser(
        ReasoningParserTestConfig(
            parser_name="qwen3",
            output="<think>plan</think>answer",
            reasoning="plan",
            content="answer",
            truncated_output="<think>plan",
            needs_token_ids=True,
        ),
        monkeypatch,
    )
    tool_parser, _ = make_tool_parser(CONFIG, monkeypatch)

    text = ("<think>\n用户要查天气，调用 get_weather。\n</think>\n\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n"
            "</function>\n</tool_call>")
    request = make_request()

    reasoning_content, content = reasoning_parser.extract_reasoning_content(text)
    info = tool_parser.extract_tool_calls(content, request)

    # 起始标记后的首个换行由 reasoning parser 吃掉（与 qwen3 既有行为一致）。
    assert reasoning_content == "用户要查天气，调用 get_weather。\n"
    assert [call.function.name for call in info.tool_calls] == ["get_weather"]
    assert info.tool_calls[0].function.arguments == '{"city": "Beijing"}'
    assert not (info.content or "").strip()

    visible = [reasoning_content or "", info.content or ""] + [
        call.function.arguments for call in info.tool_calls
    ]
    for marker in CONFIG.protocol_markers + ("<think>", "</think>"):
        for text_field in visible:
            assert marker not in text_field


def test_parser_instance_reuse_does_not_leak_state(parser):
    """serving_chat 每次请求新建实例，但实例被复用时第二次不能带上第一次的状态。"""
    parser_instance, _ = parser
    first = wrap("<parameter=query>\nfirst\n</parameter>")
    second = wrap("<parameter=query>\nsecond\n</parameter>")

    assert assemble(drive(parser_instance, list(first), request=SEARCH_REQUEST)[1]) == \
        [("search", '{"query": "first"}')]
    assert assemble(drive(parser_instance, list(second), request=SEARCH_REQUEST)[1]) == \
        [("search", '{"query": "second"}')]
    # 每次请求只记一条，说明 prev_tool_call_arr 在请求起始被重置。
    assert len(parser_instance.prev_tool_call_arr) == 1
