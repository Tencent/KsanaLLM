# Copyright 2026 Tencent Inc.  All rights reserved.

"""Tool Parser 公共测试。测试输入、执行过程和结果说明见同目录 README.md。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Sequence

import pytest

from .utils import (
    ALL_JSON_TYPES_ARGS,
    COMMON_ARGS,
    CONTENT,
    ESCAPED_ARGS,
    PLAIN_TEXT,
    SECOND_ARGS,
    CallSpec,
    _reconstruct_tool_deltas,
    assert_no_marker_leak,
    make_tool_parser,
    run_tool_extraction,
    stream_tool_chunks,
)


ToolRenderer = Callable[[str, Sequence[CallSpec]], str]


class CommonContentMismatch(AssertionError):
    """Known content loss must not hide a broken tool call."""


class CommonToolCallMismatch(AssertionError):
    """Known tool reconstruction failures are marked independently."""


@dataclass(frozen=True)
class ExpectedFailure:
    reason: str
    raises: type[BaseException]


FailureSpec = str | ExpectedFailure


@dataclass(frozen=True)
class ToolParserTestConfig:
    """Parser-owned inputs and expected exceptions for the common contract."""

    parser_name: str
    renderer: ToolRenderer
    protocol_markers: tuple[str, ...] | None
    markerless_reason: str | None = None
    protocol_renderer: ToolRenderer | None = None
    preserves_content: bool = True
    atomic_markers: tuple[str, ...] = ()
    xfail_streaming: dict[str, FailureSpec] = field(default_factory=dict)
    xfail_nonstreaming: dict[str, FailureSpec] = field(default_factory=dict)


class ToolParserTests:
    """Common full-response and streaming contract for every tool parser."""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """要求各 Parser 测试子类提供该模型测试所需的配置项（文本渲染函数、控制标签列表、异常豁免等）。"""
        raise NotImplementedError("Parser tests must provide test_config")

    @pytest.fixture(params=[False, True], ids=["full", "stream"])
    def streaming(self, request) -> bool:
        return request.param

    @pytest.fixture
    def parser_bundle(self, test_config, monkeypatch):
        return make_tool_parser(test_config, monkeypatch)

    @staticmethod
    def _apply_xfail(request, config, test_name: str, streaming: bool) -> None:
        reasons = (
            config.xfail_streaming if streaming else config.xfail_nonstreaming
        )
        failure = reasons.get(test_name)
        if failure:
            if isinstance(failure, ExpectedFailure):
                request.node.add_marker(pytest.mark.xfail(
                    reason=failure.reason,
                    raises=failure.raises,
                    strict=True,
                ))
            else:
                request.node.add_marker(pytest.mark.xfail(
                    reason=failure,
                    strict=True,
                ))

    @staticmethod
    def _expected_content(config):
        return CONTENT if config.preserves_content else None

    @staticmethod
    def _protocol_markers(config) -> tuple[str, ...]:
        if config.protocol_markers is None:
            assert config.markerless_reason
            return ()
        assert config.protocol_markers
        assert config.markerless_reason is None
        assert len(config.protocol_markers) == len(set(config.protocol_markers))
        return config.protocol_markers

    @staticmethod
    def _assert_tool_result(calls, expected) -> None:
        try:
            names = [call["name"] for call in calls]
            actual_arguments = [
                json.loads(call["arguments"]) for call in calls
            ]
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise CommonToolCallMismatch(str(error)) from error
        if names != [name for name, _ in expected]:
            raise CommonToolCallMismatch(
                f"expected tool names {[name for name, _ in expected]!r}, "
                f"got {names!r}"
            )
        expected_arguments = [arguments for _, arguments in expected]
        if actual_arguments != expected_arguments:
            raise CommonToolCallMismatch(
                f"expected arguments {expected_arguments!r}, "
                f"got {actual_arguments!r}"
            )

    @staticmethod
    def _assert_content(actual, expected) -> None:
        if actual != expected:
            raise CommonContentMismatch(
                f"expected content {expected!r}, got {actual!r}"
            )

    def test_protocol_marker_contract(self, test_config):
        """【测试场景】：各模型工具解析器协议控制标签配置自检。

        【背景与目的】：
        每个工具解析器在声明 `test_config` 时必须显式声明自身依赖的协议控制标签集合（如 `<|open|>tools` 等），
        或者在无控制标记时显式指明 `markerless_reason`。
        本用例断言渲染的测试样例中必须包含所有声明的协议标签，且标签集合中不得有重复项。
        """
        markers = self._protocol_markers(test_config)
        if not markers:
            return
        renderer = test_config.protocol_renderer or test_config.renderer
        output = renderer(CONTENT, [("get_weather", {"city": "Tokyo"})])
        missing = [marker for marker in markers if marker not in output]
        assert missing == []

    def test_no_tool_calls(
        self, request, test_config, parser_bundle, streaming
    ):
        """【测试场景】：纯文本输出无工具调用——模型未触发任何函数调用。

        【背景与目的】：
        输入普通无工具调用的文本，覆盖全量解析（非流式）与流式增量解析两条链路。
        验证：
        1. `tools_called` 判定为 False；
        2. 工具调用列表 `calls` 为空；
        3. 正文内容 `content` 原样保留，不得丢失任何字符或发生误判。
        """
        self._apply_xfail(request, test_config, "test_no_tool_calls", streaming)
        parser, markers = parser_bundle

        content, calls, tools_called = run_tool_extraction(
            parser, PLAIN_TEXT, markers, streaming
        )

        assert tools_called is False
        assert calls == []
        assert content == PLAIN_TEXT

    def test_protocol_markers_are_not_exposed(
        self, request, test_config, parser_bundle, streaming
    ):
        """【测试场景】：协议控制标记清洗彻底性验证——防范内部控制标签向正文或参数泄漏。

        【背景与目的】：
        渲染包含真实工具调用的文本。
        验证解析器在非流式与流式下，必须彻底清洗并剥除所有模型协议控制标记，
        绝不能让任何内部标记（如 `<tool_call>` 等）泄漏在用户的回答正文或函数的 JSON 参数字符串中。
        """
        markers = self._protocol_markers(test_config)
        if not markers:
            pytest.skip(test_config.markerless_reason)
        self._apply_xfail(
            request,
            test_config,
            "test_protocol_markers_are_not_exposed",
            streaming,
        )
        parser, token_markers = parser_bundle
        renderer = test_config.protocol_renderer or test_config.renderer
        output = renderer(CONTENT, [("get_weather", {"city": "Tokyo"})])

        content, calls, tools_called = run_tool_extraction(
            parser, output, token_markers, streaming
        )

        if not tools_called or [call["name"] for call in calls] != ["get_weather"]:
            raise CommonToolCallMismatch(
                f"expected one get_weather call, got {calls!r}"
            )
        assert_no_marker_leak(
            markers,
            content or "",
            *(call["arguments"] for call in calls),
        )

    def test_similar_marker_is_returned_as_plain_text(
        self, request, test_config, parser_bundle, streaming
    ):
        """【测试场景】：近似控制标签的普通文本防误伤——正文中包含与协议标签仅差一个字符的字面量。

        【背景与目的】：
        输入诸如 `Before <|too?ls|> after.` 这类与协议标签高度相似但并不是真正标签的普通文本。
        验证解析器具备精准匹配边界，绝不能将相似文本误认为工具标签而错误切分或吞噬。
        """
        markers = self._protocol_markers(test_config)
        if not markers:
            pytest.skip(test_config.markerless_reason)
        self._apply_xfail(
            request,
            test_config,
            "test_similar_marker_is_returned_as_plain_text",
            streaming,
        )
        parser, token_markers = parser_bundle
        marker = markers[0]
        similar = marker[:-1] + "?" + marker[-1]
        plain_text = f"Before {similar} after."

        content, calls, tools_called = run_tool_extraction(
            parser, plain_text, token_markers, streaming
        )

        assert tools_called is False
        assert calls == []
        self._assert_content(content, plain_text)

    def test_streaming_releases_disproved_marker_prefix(
        self, request, test_config, parser_bundle
    ):
        """【测试场景】：流式前缀伪匹配回退释放——暂存的前缀被后续字符证伪后立即释放为普通文本。

        【背景与目的】：
        分两块 chunk 流式输入：第一块送入标签前缀（如 `Before <|open`），此时解析器暂存该前缀；
        第二块送入后续字符发现并非合法标签（如 `?tools...`）。
        验证解析器能及时从前缀匹配状态回退，将先前缓冲的前缀字符无损吐出为普通文本，不丢字。
        """
        markers = self._protocol_markers(test_config)
        if not markers:
            pytest.skip(test_config.markerless_reason)
        self._apply_xfail(
            request,
            test_config,
            "test_streaming_releases_disproved_marker_prefix",
            True,
        )
        parser, token_markers = parser_bundle
        marker = markers[0]
        chunks = (f"Before {marker[:-1]}", f"?{marker[-1]} after.")
        deltas = [
            delta
            for delta in stream_tool_chunks(parser, chunks, token_markers)
            if delta is not None
        ]
        content, calls = _reconstruct_tool_deltas(deltas)

        assert calls == []
        self._assert_content(content, "".join(chunks))

    def test_streaming_literal_marker_with_plain_token_ids(
        self, request, test_config, parser_bundle
    ):
        """【测试场景】：普通字符组成的字面量文本与 Special Token 协议标记区分。

        【背景与目的】：
        当用户输入或正文中包含与 Special Token 文本完全一致的字符串、但其底层 Token ID 为普通文本 Token 时，
        验证解析器不能将其当作特殊控制 Token 错误剔除，仍须作为普通文本保留。
        """
        protocol_markers = self._protocol_markers(test_config)
        parser, token_markers = parser_bundle
        identity_markers = [
            marker
            for marker in protocol_markers
            if marker in token_markers and marker not in test_config.atomic_markers
        ]
        if not identity_markers:
            pytest.skip("this parser does not expose a protocol token ID")
        self._apply_xfail(
            request,
            test_config,
            "test_streaming_literal_marker_with_plain_token_ids",
            True,
        )
        plain_text = identity_markers[0] + " is documentation."
        deltas = [
            delta
            # An empty marker map deliberately encodes the surface as characters.
            for delta in stream_tool_chunks(parser, (plain_text,), {})
            if delta is not None
        ]
        content, calls = _reconstruct_tool_deltas(deltas)

        assert calls == []
        self._assert_content(content, plain_text)

    def test_streaming_whole_tool_output(
        self, request, test_config, parser_bundle
    ):
        """【测试场景】：单 Chunk 完整工具调用流式传输——全量输出一次性到达流式接口。

        【背景与目的】：
        整个工具调用的生成文本在单个 delta 中一次性返回。
        验证流式接口在单 chunk 场景下的解析行为与全量非流式解析完全一致，
        能够正确提取函数名称与 JSON 参数，并产出预期的 content。
        """
        self._apply_xfail(
            request,
            test_config,
            "test_streaming_whole_tool_output",
            True,
        )
        parser, token_markers = parser_bundle
        expected = [("get_weather", {"city": "Tokyo"})]
        output = test_config.renderer(CONTENT, expected)
        deltas = [
            delta
            for delta in stream_tool_chunks(parser, (output,), token_markers)
            if delta is not None
        ]
        content, calls = _reconstruct_tool_deltas(deltas)

        self._assert_tool_result(calls, expected)
        self._assert_content(content, self._expected_content(test_config))

    def test_typed_arguments(
        self, request, test_config, parser_bundle, streaming
    ):
        """【测试场景】：JSON 全类型参数支持验证——字符串、数值、布尔、null、数组和嵌套对象。

        【背景与目的】：
        构建包含各种 JSON 基础数据类型的复合参数对象。
        验证在非流式与流式提取下，解析器能将模型输出准确还原为合法的 JSON 字典，各字段类型不失真。
        """
        self._apply_xfail(
            request, test_config, "test_typed_arguments", streaming
        )
        parser, markers = parser_bundle
        expected = [("get_weather", ALL_JSON_TYPES_ARGS)]
        output = test_config.renderer(CONTENT, expected)

        content, calls, tools_called = run_tool_extraction(
            parser, output, markers, streaming
        )

        assert tools_called is True
        assert content == self._expected_content(test_config)
        assert [call["name"] for call in calls] == ["get_weather"]
        assert [json.loads(call["arguments"]) for call in calls] == [
            ALL_JSON_TYPES_ARGS
        ]

    def test_empty_arguments(
        self, request, test_config, parser_bundle, streaming
    ):
        """【测试场景】：空参数工具调用（无参函数）。

        【背景与目的】：
        模型调用无参数函数 `get_weather()`（参数为空字典 `{}`）。
        验证解析器能够正确识别调用，并将 arguments 字段规范化构建为空 JSON 字典 `{}` 或等价空串。
        """
        self._apply_xfail(
            request, test_config, "test_empty_arguments", streaming
        )
        parser, markers = parser_bundle
        output = test_config.renderer(CONTENT, [("get_weather", {})])

        content, calls, tools_called = run_tool_extraction(
            parser, output, markers, streaming
        )

        assert tools_called is True
        assert content == self._expected_content(test_config)
        assert [call["name"] for call in calls] == ["get_weather"]
        arguments = calls[0]["arguments"]
        assert arguments == "" or json.loads(arguments) == {}

    def test_escaped_strings(
        self, request, test_config, parser_bundle, streaming
    ):
        """【测试场景】：特殊字符与转义序列保真性（引号、反斜杠、换行符、制表符等）。

        【背景与目的】：
        工具参数包含带有各种转义字符的复杂字符串。
        验证在非流式和流式解析后，JSON 反序列化能精确还原原始转义字符，不发生二次转义破坏或漏转义。
        """
        self._apply_xfail(
            request, test_config, "test_escaped_strings", streaming
        )
        parser, markers = parser_bundle
        output = test_config.renderer(
            CONTENT, [("get_weather", ESCAPED_ARGS)]
        )

        content, calls, tools_called = run_tool_extraction(
            parser, output, markers, streaming
        )

        assert tools_called is True
        assert content == self._expected_content(test_config)
        assert [call["name"] for call in calls] == ["get_weather"]
        assert [json.loads(call["arguments"]) for call in calls] == [ESCAPED_ARGS]

    def test_truncated_output(
        self, request, test_config, parser_bundle, streaming
    ):
        """【测试场景】：异常输出容错——工具输出在协议闭合前因长度或异常突然截断。

        【背景与目的】：
        输入完整工具调用文本但在末尾截断 1 个字符，模拟生成中途中断。
        验证不论流式还是非流式，解析器均能平稳处理截断异常，不抛出未捕获的崩溃异常。
        """
        self._apply_xfail(
            request, test_config, "test_truncated_output", streaming
        )
        parser, markers = parser_bundle
        complete = test_config.renderer(
            CONTENT, [("get_weather", COMMON_ARGS)]
        )

        run_tool_extraction(parser, complete[:-1], markers, streaming)


class ParallelToolParserTests:
    """多工具并发调用 (Parallel Tool Calls) 通用测试基类。"""

    def test_parallel_calls(
        self, request, test_config, parser_bundle, streaming
    ):
        """【测试场景】：并发多工具调用顺序、参数及唯一 Call ID 验证。

        【背景与目的】：
        模型在一次响应中依次输出两个工具调用：get_weather 和 get_time。
        验证：
        1. 两个工具调用的名称与参数严格保持先后调用顺序；
        2. 为每个工具调用分配非空且全局唯一的 Call ID；
        3. 流式与非流式下 content 与 tool_calls 均正确提取。
        """
        self._apply_xfail(
            request, test_config, "test_parallel_calls", streaming
        )
        parser, markers = parser_bundle
        expected = [
            ("get_weather", COMMON_ARGS),
            ("get_time", SECOND_ARGS),
        ]
        output = test_config.renderer(CONTENT, expected)

        content, calls, tools_called = run_tool_extraction(
            parser, output, markers, streaming
        )

        assert tools_called is True
        if streaming:
            assert content == self._expected_content(test_config)
        assert [call["name"] for call in calls] == [name for name, _ in expected]
        assert [json.loads(call["arguments"]) for call in calls] == [
            arguments for _, arguments in expected
        ]
        ids = [call["id"] for call in calls]
        assert all(ids)
        assert len(ids) == len(set(ids))
