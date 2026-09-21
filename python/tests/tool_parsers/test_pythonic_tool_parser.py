# Copyright 2026 Tencent Inc.  All rights reserved.

"""Pythonic 工具调用解析器 (PythonicToolParser) 单元测试。

验证无协议控制标记的直接 Python 函数调用表达式（通过 AST 解析）在流式与非流式下的解析功能。
"""

import pytest

from .common_tests import (
    ParallelToolParserTests,
    ToolParserTestConfig,
    ToolParserTests,
)
from .utils import render_pythonic


CONTINUATION_REASON = (
    "continuation deltas construct DeltaToolCall with id=None, which the "
    "current protocol rejects"
)
CONFIG = ToolParserTestConfig(
    parser_name="pythonic",
    renderer=render_pythonic,
    protocol_markers=None,
    markerless_reason=(
        "the Python expression format has no protocol control marker"
    ),
    preserves_content=False,
    xfail_streaming={
        "test_typed_arguments": CONTINUATION_REASON,
        "test_escaped_strings": CONTINUATION_REASON,
        "test_parallel_calls": CONTINUATION_REASON,
        "test_truncated_output": (
            "truncated streaming AST errors escape the parser"
        ),
    },
)


class TestPythonicToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证纯 Python 代码风格函数调用的 AST 解析能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 Pythonic 测试所需的配置项（无特殊控制标记，基于 Python 语法树解析）。"""
        return CONFIG
