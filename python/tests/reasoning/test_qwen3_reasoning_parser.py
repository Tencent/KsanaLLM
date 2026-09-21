# Copyright 2026 Tencent Inc.  All rights reserved.

"""Qwen-3 推理思考解析器 (Qwen3ReasoningParser) 单元测试。

验证 Qwen-3 规范下的思考与正文标签解析能力。
"""

import pytest

from .common_tests import ReasoningParserTestConfig, ReasoningParserTests

CONFIG = ReasoningParserTestConfig(
    parser_name="qwen3",
    output="<think>plan</think>answer",
    reasoning="plan",
    content="answer",
    truncated_output="<think>plan",
    needs_token_ids=True,
)


class TestQwen3ReasoningParser(ReasoningParserTests):
    """【测试场景】：复用公共测试基类，验证 Qwen-3 思考标签剥离与流式/非流式解析能力。"""

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """提供 Qwen-3 测试所需的 think 标记配置与预期切分文本。"""
        return CONFIG
