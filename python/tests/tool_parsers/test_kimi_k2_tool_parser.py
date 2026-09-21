# Copyright 2026 Tencent Inc.  All rights reserved.

import json
from typing import Sequence

import pytest

from .common_tests import (
    CommonContentMismatch,
    ExpectedFailure,
    ParallelToolParserTests,
    ToolParserTestConfig,
    ToolParserTests,
)
from .utils import (
    CONTENT,
    CallSpec,
    make_request,
    make_tool_parser,
    run_tool_extraction,
)


def render_kimi_k2(content: str, calls: Sequence[CallSpec]) -> str:
    rendered = content + "<|tool_calls_section_begin|>"
    for index, (name, arguments) in enumerate(calls):
        rendered += (
            "<|tool_call_begin|>"
            f"functions.{name}:{index}"
            "<|tool_call_argument_begin|>"
            f"{json.dumps(arguments)}"
            "<|tool_call_end|>"
        )
    return rendered + "<|tool_calls_section_end|>"


CONFIG = ToolParserTestConfig(
    parser_name="kimi_k2",
    renderer=render_kimi_k2,
    protocol_markers=(
        "<|tool_calls_section_begin|>",
        "<|tool_calls_section_end|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
    ),
    xfail_streaming={
        "test_streaming_whole_tool_output": ExpectedFailure(
            reason="a whole delta drops content before the tool section",
            raises=CommonContentMismatch,
        ),
    },
    xfail_nonstreaming={
        "test_parallel_calls": (
            "the current tool-call id regex consumes adjacent calls"
        )
    },
)


class TestKimiK2ToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 Kimi-K2 的 tool_calls_section 格式解析与流式/非流式能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 Kimi-K2 测试所需的配置项（标签渲染规则、协议控制标记列表及流式已知差异）。"""
        return CONFIG


@pytest.mark.parametrize("streaming", [False, True], ids=["full", "stream"])
def test_badcase_kimi_k26_tool_markers_are_not_exposed(
    monkeypatch, streaming
):
    """【测试场景】：Kimi-K2 协议标签剥离与清洗——验证非流式和流式均不向可见字段泄漏标签。

    【背景与目的】：
    模型输出了标准的 Kimi-K2 工具调用段 `<|tool_calls_section_begin|>...<|tool_calls_section_end|>`。
    验证：
    1. 正确提取出 `get_weather` 工具调用及其参数 `{"city": "Tokyo"}`；
    2. 遍历所有协议标签（section、begin、end、argument_begin 等），断言它们绝不会出现在正文或参数字符串中。
    """
    parser, markers = make_tool_parser(CONFIG, monkeypatch)
    output = render_kimi_k2("", [("get_weather", {"city": "Tokyo"})])

    content, calls, tools_called = run_tool_extraction(
        parser, output, markers, streaming
    )

    assert tools_called is True
    assert content is None
    assert [call["name"] for call in calls] == ["get_weather"]
    assert [json.loads(call["arguments"]) for call in calls] == [
        {"city": "Tokyo"}
    ]
    exposed_text = "".join(
        [content or "", *(call["arguments"] for call in calls)]
    )
    for marker in (
        "<|tool_calls_section_begin|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
        "<|tool_calls_section_end|>",
    ):
        assert marker not in exposed_text


def test_badcase_kimi_k26_tool_choice_none_keeps_special_tokens_filtered(
    monkeypatch
):
    """【测试场景】：tool_choice="none" 禁用工具调用时的请求解码参数自适应调整。

    【背景与目的】：
    当用户显式传递 `tool_choice="none"` 时，说明本轮对话不使用工具调用。
    验证 `parser.adjust_request` 会保留 `skip_special_tokens=True`，
    继续过滤模型输出中的特殊控制 token，防止未经解析的协议标签被直接吐给用户。
    """
    parser, _ = make_tool_parser(CONFIG, monkeypatch)
    request = make_request()
    request.tool_choice = "none"
    request.skip_special_tokens = True

    adjusted_request = parser.adjust_request(request)

    assert adjusted_request.skip_special_tokens is True


# --- Kimi-K2 专项回归测试 --------------------------------------------------------
# 以下用例覆盖公共套件(common_tests.py)结构上打不到、或被 strict xfail 记为
# 已知缺陷的场景。它们只加断言,不改动 kimi_k2_tool_parser.py 的生产语义。

MARKERS = (
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>",
    "<|tool_call_argument_begin|>",
    "<|tool_call_end|>",
    "<|tool_calls_section_end|>",
)


def _assert_no_marker_leak(*texts: str) -> None:
    """协议 marker 不得进入任何对客户端可见的字段。"""
    joined = "".join(text or "" for text in texts)
    for marker in MARKERS:
        assert marker not in joined


def _marker_token_ids(text: str, markers: dict) -> list[int]:
    """把一段文本切成 token id:已知 marker 原子化,其余按码点。

    与 utils._token_deltas 的切分口径一致,只是这里按“整块”返回 id,便于
    我们自己控制流式 chunk 的边界。
    """
    ordered = sorted(markers, key=len, reverse=True)
    ids: list[int] = []
    cursor = 0
    while cursor < len(text):
        for marker in ordered:
            if text.startswith(marker, cursor):
                ids.append(markers[marker])
                cursor += len(marker)
                break
        else:
            ids.append(ord(text[cursor]))
            cursor += 1
    return ids


def _stream_custom_chunks(parser, markers, chunks):
    """用调用方给定的 chunk 边界驱动流式解析,并重建 content/tool_calls。

    公共套件按单个 marker/字符切分,永远不会把
    ``<|tool_call_end|><|tool_call_begin|>`` 放进同一个 delta;本 helper 允许
    我们刻意构造这种“相邻调用挤在一个 chunk”的输入。
    """
    request = make_request()
    previous_text = ""
    previous_token_ids: list[int] = []
    deltas = []
    for chunk in chunks:
        delta_token_ids = _marker_token_ids(chunk, markers)
        current_text = previous_text + chunk
        current_token_ids = previous_token_ids + delta_token_ids
        delta = parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            chunk,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )
        if delta is not None:
            deltas.append(delta)
        previous_text = current_text
        previous_token_ids = current_token_ids
    final_delta = parser.flush_streaming(previous_text)
    if final_delta is not None:
        deltas.append(final_delta)

    content = ""
    calls: dict[int, dict] = {}
    for delta in deltas:
        content += delta.content or ""
        for tool_delta in delta.tool_calls:
            call = calls.setdefault(
                tool_delta.index, {"id": "", "name": "", "arguments": ""}
            )
            if tool_delta.id and not call["id"]:
                call["id"] = tool_delta.id
            function = tool_delta.function
            if function is None:
                continue
            if function.name:
                call["name"] = function.name
            call["arguments"] += function.arguments or ""
    return content or None, [calls[index] for index in sorted(calls)]


@pytest.mark.xfail(
    reason=(
        "extract_tool_calls drops text after the tool section while the "
        "streaming path keeps it; the two paths disagree on trailing content"
    ),
    strict=True,
)
def test_badcase_kimi_k26_trailing_content_parity(monkeypatch):
    """【测试场景】：工具段之后的尾随正文 (trailing content) 在流式与非流式下的行为对齐。

    【背景与目的】：
    模型在输完工具段后继续输出了尾随正文 "bye"（例如 `Hi<tool_section>...bye`）。
    验证在流式与非流式模式下，提取的正文内容是否具备严格的一致性。
    （注：当前实现中 extract_tool_calls 会丢弃尾随正文而流式会保留，以 xfail 记录已知差异）。
    """
    parser_full, markers = make_tool_parser(CONFIG, monkeypatch)
    parser_stream, _ = make_tool_parser(CONFIG, monkeypatch)
    output = render_kimi_k2("Hi", [("get_weather", {"city": "Tokyo"})]) + "bye"

    full_content, full_calls, _ = run_tool_extraction(
        parser_full, output, markers, False
    )
    stream_content, stream_calls, _ = run_tool_extraction(
        parser_stream, output, markers, True
    )

    # 无论正文如何处理,单个调用都应被干净地还原。
    assert [call["name"] for call in full_calls] == ["get_weather"]
    assert [call["name"] for call in stream_calls] == ["get_weather"]
    # 缺口本身:尾随的 "bye" 只在其中一条路径里存活。
    assert full_content == stream_content


def test_badcase_kimi_k26_adjacent_calls_delivered_in_one_chunk(monkeypatch):
    """【测试场景】：相邻工具调用（`<|tool_call_end|><|tool_call_begin|>`）在同一流式 chunk 中到达。

    【背景与目的】：
    流式传输时，上一个调用的结束标签与下一个调用的开始标签跨在同一个数据包中返回。
    验证解析器内部针对相邻标签的快速处理分支，能够准确将两个连续调用还原为两个独立的工具调用，
    且 ID 唯一、参数完整、无标签泄漏。
    """
    parser, markers = make_tool_parser(CONFIG, monkeypatch)
    chunks = [
        "<|tool_calls_section_begin|>"
        "<|tool_call_begin|>functions.get_weather:0"
        '<|tool_call_argument_begin|>{"city": "Tokyo"}',
        "<|tool_call_end|>"
        "<|tool_call_begin|>functions.get_time:1"
        '<|tool_call_argument_begin|>{"zone": "UTC"}',
        "<|tool_call_end|><|tool_calls_section_end|>",
    ]

    content, calls = _stream_custom_chunks(parser, markers, chunks)

    assert [call["name"] for call in calls] == ["get_weather", "get_time"]
    assert [json.loads(call["arguments"]) for call in calls] == [
        {"city": "Tokyo"},
        {"zone": "UTC"},
    ]
    ids = [call["id"] for call in calls]
    assert all(ids)
    assert len(ids) == len(set(ids))
    _assert_no_marker_leak(content, *(call["arguments"] for call in calls))


@pytest.mark.parametrize("streaming", [False, True], ids=["full", "stream"])
def test_badcase_kimi_k26_cjk_arguments_round_trip(monkeypatch, streaming):
    """【测试场景】：中日韩 (CJK) 与 Emoji 多字节复杂 Unicode 字符参数解析保真性。

    【背景与目的】：
    参数值中包含多字节中文、日文平假名及复合 Emoji（如 `{"city": "东京都", "note": "晴れ☀", "emoji": "🌦️"}`）。
    验证在分词切分、流式拼接及 JSON 解析全流程中，Unicode 编码不发生乱码或截断错位。
    """
    parser, markers = make_tool_parser(CONFIG, monkeypatch)
    arguments = {"city": "东京都", "note": "晴れ☀", "emoji": "🌦️"}
    output = render_kimi_k2(CONTENT, [("get_weather", arguments)])

    content, calls, tools_called = run_tool_extraction(
        parser, output, markers, streaming
    )

    assert tools_called is True
    assert [call["name"] for call in calls] == ["get_weather"]
    assert [json.loads(call["arguments"]) for call in calls] == [arguments]
    _assert_no_marker_leak(content, *(call["arguments"] for call in calls))


@pytest.mark.parametrize("streaming", [False, True], ids=["full", "stream"])
def test_badcase_kimi_k26_malformed_arguments_do_not_crash(
    monkeypatch, streaming
):
    """【测试场景】：非法/破损 JSON 参数格式下的异常防御与健壮性。

    【背景与目的】：
    模型输出了语法非法的 JSON（例如 `{"city": }` 缺少 value）。
    验证解析器不会因 JSON 语法错误而崩溃抛出未捕获异常，同时保持对协议标签的清洗过滤，不泄漏内部标签。
    """
    parser, markers = make_tool_parser(CONFIG, monkeypatch)
    output = (
        "<|tool_calls_section_begin|>"
        "<|tool_call_begin|>functions.get_weather:0"
        '<|tool_call_argument_begin|>{"city": }'
        "<|tool_call_end|><|tool_calls_section_end|>"
    )

    content, calls, tools_called = run_tool_extraction(
        parser, output, markers, streaming
    )

    assert tools_called is True
    assert [call["name"] for call in calls] == ["get_weather"]
    _assert_no_marker_leak(content, *(call["arguments"] for call in calls))
