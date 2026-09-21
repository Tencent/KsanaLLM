# Copyright 2026 Tencent Inc.  All rights reserved.

"""DeepSeek-V3.1 工具调用解析器 (DeepSeekV31ToolParser) 单元测试。

验证 DeepSeek-V3.1 格式下内联工具调用的流式与非流式解析正确性。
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


def render_deepseek_v31(content: str, calls: Sequence[CallSpec]) -> str:
    rendered = content + "<｜tool▁calls▁begin｜>"
    for name, arguments in calls:
        rendered += (
            f"<｜tool▁call▁begin｜>{name}<｜tool▁sep｜>"
            f"{json.dumps(arguments)}<｜tool▁call▁end｜>"
        )
    return rendered + "<｜tool▁calls▁end｜>"


CONFIG = ToolParserTestConfig(
    parser_name="deepseek_v31",
    renderer=render_deepseek_v31,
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
    },
)


class TestDeepSeekV31ToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 DeepSeek-V3.1 专用工具标记与流式/非流式解析能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 DeepSeek-V3.1 测试所需的配置项（内联 JSON 文本渲染规则、专用协议控制标签及流式已知差异）。"""
        return CONFIG
