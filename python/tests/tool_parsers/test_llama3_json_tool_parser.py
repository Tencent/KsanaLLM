# Copyright 2026 Tencent Inc.  All rights reserved.

"""Llama3 JSON 工具调用解析器 (Llama3JsonToolParser) 单元测试。

验证 Llama3 规范下基于 `<|python_tag|>` 标记与 JSON 调用的流式与非流式解析正确性。
"""

import pytest

from .common_tests import (
    CommonContentMismatch,
    CommonToolCallMismatch,
    ExpectedFailure,
    ParallelToolParserTests,
    ToolParserTestConfig,
    ToolParserTests,
)
from .utils import render_llama_json


CONFIG = ToolParserTestConfig(
    parser_name="llama3_json",
    renderer=render_llama_json,
    protocol_markers=("<|python_tag|>",),
    preserves_content=False,
    xfail_streaming={
        "test_streaming_literal_marker_with_plain_token_ids": ExpectedFailure(
            reason="a leading marker surface is treated as a special token",
            raises=CommonContentMismatch,
        ),
        "test_streaming_whole_tool_output": ExpectedFailure(
            reason="a whole delta does not emit the tool call",
            raises=CommonToolCallMismatch,
        ),
    },
)


class TestLlama3JsonToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 Llama3 格式（`<|python_tag|>` 与 JSON 字典）的工具解析能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 Llama3 测试所需的配置项（JSON 文本渲染规则、`<|python_tag|>` 控制标记列表及流式已知差异）。"""
        return CONFIG
