# Copyright 2026 Tencent Inc.  All rights reserved.

"""Mistral 工具调用解析器 (MistralToolParser) 单元测试。

验证 Mistral 基于 `[TOOL_CALLS]` 标签与 JSON 数组格式在流式与非流式下的解析功能。
"""

import json
from typing import Sequence

import pytest

from .common_tests import (
    CommonContentMismatch,
    CommonToolCallMismatch,
    ExpectedFailure,
    ParallelToolParserTests,
    ToolParserTestConfig,
    ToolParserTests,
)
from .utils import CallSpec


def render_mistral(content: str, calls: Sequence[CallSpec]) -> str:
    payload = [
        {"name": name, "arguments": arguments} for name, arguments in calls
    ]
    return content + "[TOOL_CALLS]" + json.dumps(payload)


STREAMING_REASON = "fragmented arguments are not reconstructed as valid JSON"
CONFIG = ToolParserTestConfig(
    parser_name="mistral",
    renderer=render_mistral,
    protocol_markers=("[TOOL_CALLS]",),
    xfail_streaming={
        "test_streaming_literal_marker_with_plain_token_ids": ExpectedFailure(
            reason="the streaming parser matches the marker surface, not its token ID",
            raises=CommonContentMismatch,
        ),
        "test_streaming_whole_tool_output": ExpectedFailure(
            reason="a whole delta does not emit the tool call",
            raises=CommonToolCallMismatch,
        ),
        "test_typed_arguments": STREAMING_REASON,
        "test_escaped_strings": STREAMING_REASON,
        "test_parallel_calls": STREAMING_REASON,
    },
)


class TestMistralToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 Mistral 的 `[TOOL_CALLS]` 格式解析与流式/非流式能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 Mistral 测试所需的配置项（`[TOOL_CALLS]` 标签渲染规则、控制标记列表及流式已知差异）。"""
        return CONFIG
