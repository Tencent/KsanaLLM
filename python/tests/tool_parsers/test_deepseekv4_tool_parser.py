# Copyright 2026 Tencent Inc.  All rights reserved.

"""DeepSeek-V4 工具调用解析器 (DeepSeekV4ToolParser) 单元测试。

验证 DeepSeek-V4 的 DSML `<｜DSML｜tool_calls>` 格式在流式与非流式下的解析正确性。
"""

from typing import Sequence

import pytest

from .common_tests import (
    CommonContentMismatch,
    ExpectedFailure,
    ParallelToolParserTests,
    ToolParserTestConfig,
    ToolParserTests,
)
from .utils import CallSpec, render_dsml


def render_deepseek_v4(content: str, calls: Sequence[CallSpec]) -> str:
    return render_dsml(content, calls, "tool_calls")


CONFIG = ToolParserTestConfig(
    parser_name="deepseek_v4",
    renderer=render_deepseek_v4,
    protocol_markers=(
        "<｜DSML｜tool_calls>",
        "</｜DSML｜tool_calls>",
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


class TestDeepSeekV4ToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 DeepSeek-V4 的 DSML tool_calls 格式解析与流式/非流式能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 DeepSeek-V4 测试所需的配置项（DSML 标签渲染规则、协议控制标记列表以及已知预期差异）。"""
        return CONFIG
