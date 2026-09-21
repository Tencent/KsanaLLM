# Copyright 2026 Tencent Inc.  All rights reserved.

"""Hermes 工具调用解析器 (HermesToolParser) 单元测试。

验证 Hermes 采用的 `<tool_call>{"name": ..., "arguments": ...}</tool_call>` JSON 包装格式在流式与非流式下的解析功能。
"""

import json
from typing import Sequence

import pytest

from .common_tests import (
    CommonToolCallMismatch,
    ExpectedFailure,
    ParallelToolParserTests,
    ToolParserTestConfig,
    ToolParserTests,
)
from .utils import CallSpec


def render_hermes(content: str, calls: Sequence[CallSpec]) -> str:
    rendered = content
    for name, arguments in calls:
        payload = json.dumps({"name": name, "arguments": arguments})
        rendered += f"<tool_call>{payload}</tool_call>"
    return rendered


STREAMING_REASON = "fragmented arguments are not reconstructed as valid JSON"
CONFIG = ToolParserTestConfig(
    parser_name="hermes",
    renderer=render_hermes,
    protocol_markers=("<tool_call>", "</tool_call>"),
    xfail_streaming={
        "test_streaming_whole_tool_output": ExpectedFailure(
            reason="a whole delta does not emit the tool call",
            raises=CommonToolCallMismatch,
        ),
        "test_typed_arguments": STREAMING_REASON,
        "test_escaped_strings": STREAMING_REASON,
        "test_parallel_calls": STREAMING_REASON,
    },
)


class TestHermesToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 Hermes 的 tool_call JSON 包装格式解析与流式/非流式能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 Hermes 测试所需的配置项（JSON 包装标签渲染规则、协议控制标记列表及流式已知差异）。"""
        return CONFIG
