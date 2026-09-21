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
    CallSpec,
    _reconstruct_tool_deltas,
    assert_no_marker_leak,
    make_request,
    make_tool_parser,
    render_dsml,
    stream_tool_chunks,
)


def render_deepseek_v32(content: str, calls: Sequence[CallSpec]) -> str:
    return render_dsml(content, calls, "function_calls")


CONFIG = ToolParserTestConfig(
    parser_name="deepseek_v32",
    renderer=render_deepseek_v32,
    protocol_markers=(
        "<｜DSML｜function_calls>",
        "</｜DSML｜function_calls>",
        "<｜DSML｜invoke",
        "</｜DSML｜invoke>",
    ),
    xfail_streaming={
        "test_similar_marker_is_returned_as_plain_text": ExpectedFailure(
            reason="a DSML look-alike is retained after it stops matching",
            raises=CommonContentMismatch,
        ),
        "test_streaming_releases_disproved_marker_prefix": ExpectedFailure(
            reason="a disproved DSML prefix is discarded from the buffer",
            raises=CommonContentMismatch,
        ),
        "test_streaming_whole_tool_output": ExpectedFailure(
            reason="a whole delta drops content before the DSML section",
            raises=CommonContentMismatch,
        ),
    },
)


class TestDeepSeekV32ToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 DeepSeek-V3.2 的 DSML `<｜DSML｜function_calls>` 格式解析与流式/非流式能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 DeepSeek-V3.2 测试所需的配置项（DSML 标签渲染规则、协议控制标记列表以及已知预期差异）。"""
        return CONFIG


# 方案 DS32-01…07。现场提供丢失的前段；续段为最小测试构造。
# 不调用 flush_streaming：本组检查普通 auto 路径的实际逐段返回。
PLAIN_TEXT_CASES = [
    pytest.param(
        ("渐变配色。\n\n```<", "yyb-product>内容"),
        "渐变配色。\n\n```<yyb-product>内容",
        id="DS32-01-markdown",
    ),
    pytest.param(
        ("光之海.png](<", "image.png>)"),
        "光之海.png](<image.png>)",
        id="DS32-02-image-link",
    ),
]

BEGIN = "<｜DSML｜function_calls>"
END = "</｜DSML｜function_calls>"
INVOKE_END = "</｜DSML｜invoke>"
PROTOCOL_MARKERS = (BEGIN, END, INVOKE_END, "<｜DSML｜invoke", "<｜DSML｜parameter")
TAIL = "\n\n查询完成。\n"


class ContentMismatch(AssertionError):
    """让正文丢失的已知失败标记不掩盖工具参数等其他错误。"""


class EndMarkerLeak(AssertionError):
    """只标记异常返回中的协议结束标签泄漏。"""


@pytest.fixture
def ds32_parser(monkeypatch):
    parser, markers = make_tool_parser(CONFIG, monkeypatch)
    assert markers == {}  # DSML 文字使用模拟字符编号，不伪造原子 special token。
    return parser


@pytest.fixture(params=["json", "xml"])
def invoke_pair(request):
    if request.param == "json":
        weather_body = '{"city":"Tokyo"}'
        time_body = '{"zone":"UTC"}'
    else:
        weather_body = '<｜DSML｜parameter name="city" string="true">Tokyo</｜DSML｜parameter>'
        time_body = '<｜DSML｜parameter name="zone" string="true">UTC</｜DSML｜parameter>'
    weather = f'<｜DSML｜invoke name="get_weather">{weather_body}{INVOKE_END}'
    time = f'<｜DSML｜invoke name="get_time">{time_body}{INVOKE_END}'
    return weather, time


def _emitted(deltas):
    return [delta for delta in deltas if delta is not None]


def _assert_content(deltas, expected):
    actual = "".join(delta.content or "" for delta in _emitted(deltas))
    if actual != expected:
        raise ContentMismatch(f"expected content {expected!r}, got {actual!r}")


def _assert_calls(deltas, expected):
    emitted = _emitted(deltas)
    _, calls = _reconstruct_tool_deltas(emitted)
    assert [call["name"] for call in calls] == [name for name, _ in expected]
    assert [json.loads(call["arguments"]) for call in calls] == [args for _, args in expected]
    assert all(call["id"] for call in calls)
    assert len({call["id"] for call in calls}) == len(calls)
    ids = {}
    for delta in emitted:
        assert delta.reasoning_content is None
        for call in delta.tool_calls:
            assert 0 <= call.index < len(expected)
            # serving 使用 exclude_unset=True；参数续段内部生成的默认 ID 不会发给客户端。
            if "id" in call.model_fields_set:
                assert ids.setdefault(call.index, call.id) == call.id
            else:
                assert call.index in ids
            if call.function and call.function.name:
                assert call.function.name == expected[call.index][0]
            if call.function:
                assert_no_marker_leak(PROTOCOL_MARKERS, call.function.arguments or "")


@pytest.mark.parametrize("chunks, expected", PLAIN_TEXT_CASES)
def test_full_text_preserves_reported_plain_text(ds32_parser, chunks, expected):
    """【测试场景】：DS32-01/02 线上 Badcase——非流式全文下带 `<` 的 Markdown 代码块或图片链接保真。

    【背景与目的】：
    测试模型输出诸如 `渐变配色。\n\n```<yyb-product>内容` 或 `光之海.png](<image.png>)` 这类包含 `<` 字符的普通文本。
    验证非流式解析器不会将其误判为 DSML 标签，`tools_called` 为 False，正文内容完整无损。
    """
    result = ds32_parser.extract_tool_calls("".join(chunks), make_request())
    assert result.tools_called is False
    assert result.tool_calls == []
    assert result.content == expected


@pytest.mark.parametrize("chunks, expected", PLAIN_TEXT_CASES)
@pytest.mark.parametrize("split", [
    pytest.param("reported", marks=pytest.mark.xfail(
        strict=True, raises=ContentMismatch, reason="DS32-01/02: pending prefix content is lost")),
    "whole",
    pytest.param("characters", marks=pytest.mark.xfail(
        strict=True, raises=ContentMismatch, reason="DS32-01/02: pending '<' is lost")),
])
def test_streaming_preserves_reported_plain_text(ds32_parser, chunks, expected, split):
    """【测试场景】：DS32-01/02 线上 Badcase——流式传输下被证伪的 `<` 前缀普通文本无损释放。

    【背景与目的】：
    覆盖整段、按上报分块及逐字符传输三种切分模式。
    验证当流式接收到 `<` 后后续字符表明其不是 DSML 协议标签时，
    解析器必须将缓冲的普通文本正确吐出，不得丢失正文字符，且严防标签泄漏。
    """
    if split == "whole":
        chunks = ("".join(chunks),)
    elif split == "characters":
        chunks = tuple("".join(chunks))
    deltas = stream_tool_chunks(ds32_parser, chunks, {})
    _assert_calls(deltas, [])
    for delta in _emitted(deltas):
        assert_no_marker_leak(PROTOCOL_MARKERS, delta.content or "")
    _assert_content(deltas, expected)


def test_plain_text_before_and_after_an_ordinary_tag(ds32_parser):
    """【测试场景】：普通 HTML/XML 风格标签前后普通正文与空白符流式保真。

    【背景与目的】：
    输入包含普通非 DSML 标签 `正文\n<product>内容</product>\n尾部 `。
    验证解析器在流式分块中能完整保留标签前后的换行与空格，正文不被吞咽或格式破坏。
    """
    deltas = stream_tool_chunks(ds32_parser, ("正文\n", "<product>内容</product>", "\n尾部 "), {})
    _assert_calls(deltas, [])
    _assert_content(deltas[:1], "正文\n")
    _assert_content(deltas[:2], "正文\n<product>内容</product>")
    _assert_content(deltas, "正文\n<product>内容</product>\n尾部 ")


@pytest.mark.xfail(strict=True, raises=ContentMismatch, reason="DS32-03: content before DSML is lost")
def test_streaming_preserves_content_before_split_tool_marker(ds32_parser, invoke_pair):
    """【测试场景】：DS32-03 线上 Badcase——前置正文末尾与工具起始标签切断在 `<` 处时的前置文本保真。

    【背景与目的】：
    分两块输入：第一块为 `前置正文<`，第二块为补齐的工具段。
    验证即使暂存的 `<` 最终确实组成了 DSML 工具标签，前面的 `前置正文` 也必须安全流出，严禁被误吞。
    """
    weather, _ = invoke_pair
    deltas = stream_tool_chunks(ds32_parser, ("前置正文<", BEGIN[1:] + weather + END), {})
    _assert_calls(deltas, [("get_weather", {"city": "Tokyo"})])
    _assert_content(deltas, "前置正文")


@pytest.mark.xfail(strict=True, raises=ContentMismatch, reason="DS32-04/05: content after DSML is retained")
@pytest.mark.parametrize("position", ["same-chunk", "next-chunk", "separate-end"])
def test_streaming_preserves_content_after_tools(ds32_parser, invoke_pair, position):
    """【测试场景】：DS32-04/05 线上 Badcase——DSML 工具段之后的尾随正文 (TAIL) 在流式下的释放。

    【背景与目的】：
    覆盖尾随正文与工具段在同一 chunk、在下一个 chunk、或跨独立结束标签 chunk 三种位置。
    验证工具调用结束后紧随的正文回答不会被永久截留在流式缓冲区中。
    """
    weather, _ = invoke_pair
    if position == "same-chunk":
        chunks = (BEGIN + weather + END + TAIL,)
    elif position == "next-chunk":
        chunks = (BEGIN + weather + "\n  " + END, TAIL)
    else:
        chunks = (BEGIN + weather, "\n  " + END, TAIL)
    deltas = stream_tool_chunks(ds32_parser, chunks, {})
    _assert_calls(deltas, [("get_weather", {"city": "Tokyo"})])
    _assert_content(deltas, TAIL)


@pytest.mark.parametrize("split_second", [False, True], ids=["same-chunk", "unfinished-second"])
def test_multiple_invokes_are_returned_once(ds32_parser, invoke_pair, split_second):
    """【测试场景】：DS32-06 线上 Badcase——第二个 invoke 未闭合时第一个调用不被提前清理或重发。

    【背景与目的】：
    在一个 DSML 块内调用 weather 和 time 两个工具。
    当第二个调用尚未生成完毕中断在半截时，验证已闭合的第一个调用正常输出，
    待第二个调用完整生成后，两个调用均仅发射一次，参数正确，ID 唯一。
    """
    weather, time = invoke_pair
    if split_second:
        chunks = (BEGIN + weather + time[:-len(INVOKE_END)], INVOKE_END + "\n  " + END)
    else:
        chunks = (BEGIN + weather + time + END,)
    deltas = stream_tool_chunks(ds32_parser, chunks, {})
    if split_second:
        first_calls = [call for delta in _emitted(deltas[:1]) for call in delta.tool_calls]
        first_args = "".join(call.function.arguments or "" for call in first_calls if call.index == 0)
        assert json.loads(first_args) == {"city": "Tokyo"}
        assert not any(call.function.arguments for call in first_calls if call.index == 1)
    _assert_calls(deltas, [("get_weather", {"city": "Tokyo"}), ("get_time", {"zone": "UTC"})])
    _assert_content(deltas, "")


@pytest.mark.xfail(strict=True, raises=EndMarkerLeak, reason="DS32-07: exception path leaks DSML end markers")
def test_error_response_does_not_leak_dsml_end_marker(ds32_parser, invoke_pair, monkeypatch, caplog):
    """【测试场景】：DS32-07 线上 Badcase——参数解析异常分支防范 DSML 结束标签向客户端泄漏。

    【背景与目的】：
    模拟注入参数解析异常（ValueError）。
    验证在异常发生且打日志报警时，流式降级逻辑绝不能把 `</｜DSML｜function_calls>` 或 `</｜DSML｜invoke>`
    作为普通 content 字符串发给客户端。
    """
    parse_attempts = []

    def fail_parameters(text):
        parse_attempts.append(text)
        raise ValueError("injected parameter failure")

    monkeypatch.setattr(ds32_parser, "_parse_parameters_from_xml", fail_parameters)
    weather, _ = invoke_pair
    deltas = stream_tool_chunks(ds32_parser, (BEGIN + weather + END,), {})
    assert len(parse_attempts) == 1
    assert "Error trying to handle streaming tool call" in caplog.text
    _assert_calls(deltas, [])
    content = "".join(delta.content or "" for delta in _emitted(deltas))
    if END in content or INVOKE_END in content:
        raise EndMarkerLeak(f"DSML end marker leaked in error content: {content!r}")
