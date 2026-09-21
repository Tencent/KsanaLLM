# Copyright 2026 Tencent Inc.  All rights reserved.

"""DeepSeek-V3 工具调用解析器 (DeepSeekV3ToolParser) 单元测试。

验证 DeepSeek-V3 专用工具通道标记 `<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>`
及 markdown json 代码块格式的提取与流式/非流式解析正确性。
"""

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
from .utils import CallSpec


def render_deepseek_v3(content: str, calls: Sequence[CallSpec]) -> str:
    rendered = content + "<｜tool▁calls▁begin｜>"
    for name, arguments in calls:
        rendered += (
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>"
            f"{name}\n```json\n{json.dumps(arguments)}\n```"
            "<｜tool▁call▁end｜>"
        )
    return rendered + "<｜tool▁calls▁end｜>"


STREAMING_REASON = "streaming arguments retain the closing JSON fence"
CONFIG = ToolParserTestConfig(
    parser_name="deepseek_v3",
    renderer=render_deepseek_v3,
    protocol_markers=(
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁call▁end｜>",
        "<｜tool▁sep｜>",
    ),
    xfail_streaming={
        "test_streaming_whole_tool_output": ExpectedFailure(
            reason="a whole delta drops content before the tool section",
            raises=CommonContentMismatch,
        ),
        "test_typed_arguments": STREAMING_REASON,
        "test_empty_arguments": STREAMING_REASON,
        "test_escaped_strings": STREAMING_REASON,
        "test_parallel_calls": STREAMING_REASON,
    },
)


class TestDeepSeekV3ToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 DeepSeek-V3 专用工具调用标签格式及并行调用的解析能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 DeepSeek-V3 测试所需的配置项（代码块文本渲染规则、专用协议控制标签及流式已知差异）。"""
        return CONFIG
