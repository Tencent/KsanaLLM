# Copyright 2026 Tencent Inc.  All rights reserved.

"""Llama4 Pythonic 工具调用解析器 (Llama4PythonicToolParser) 单元测试。

验证 Llama4 基于 `<|python_start|>` 和 `<|python_end|>` 的 Python 代码风格函数调用在流式与非流式下的解析功能。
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


def render_llama4_pythonic(content, calls):
    return "<|python_start|>" + render_pythonic(content, calls) + "<|python_end|>"


CONFIG = ToolParserTestConfig(
    parser_name="llama4_pythonic",
    renderer=render_pythonic,
    protocol_markers=("<|python_start|>", "<|python_end|>"),
    protocol_renderer=render_llama4_pythonic,
    atomic_markers=("<|python_start|>", "<|python_end|>"),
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


class TestLlama4PythonicToolParser(
    ToolParserTests, ParallelToolParserTests
):
    """【测试场景】：复用公共测试基类，验证 Llama4 Pythonic 风格函数调用的解析能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 Llama4 Pythonic 测试所需的配置项（代码块文本渲染规则、`<|python_start|>` 标签及流式已知差异）。"""
        return CONFIG
