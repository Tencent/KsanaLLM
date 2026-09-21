# Copyright 2026 Tencent Inc.  All rights reserved.

"""GLM-4.7 工具调用解析器 (Glm47ToolParser) 单元测试。

验证 GLM-4.7 自定义 XML 标签格式（`<tool_call>`、`<arg_key>`、`<arg_value>`）在流式与非流式模式下的工具解析功能。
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


def render_glm47(content: str, calls: Sequence[CallSpec]) -> str:
    rendered = content
    for name, arguments in calls:
        rendered += f"<tool_call>{name}\n"
        for key, value in arguments.items():
            value_text = value if isinstance(value, str) else json.dumps(value)
            rendered += (
                f"<arg_key>{key}</arg_key>"
                f"<arg_value>{value_text}</arg_value>"
            )
        rendered += "</tool_call>"
    return rendered


TYPED_ARGUMENT_REASON = "GLM47 converts JSON null arguments to the string 'null'"
CONFIG = ToolParserTestConfig(
    parser_name="glm47",
    renderer=render_glm47,
    protocol_markers=(
        "<tool_call>",
        "</tool_call>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
    ),
    xfail_streaming={
        "test_streaming_literal_marker_with_plain_token_ids": ExpectedFailure(
            reason="the streaming parser matches the marker surface, not its token ID",
            raises=CommonContentMismatch,
        ),
        "test_typed_arguments": TYPED_ARGUMENT_REASON,
    },
    xfail_nonstreaming={
        "test_typed_arguments": TYPED_ARGUMENT_REASON,
    },
)


class TestGlm47ToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 GLM-4.7 XML 标签格式（支持单次调用、多工具并行调用、流式增量解析及控制标签过滤）。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 GLM-4.7 测试所需的格式配置（包括文本渲染规则、协议控制标签列表以及已知预期差异）。"""
        return CONFIG
