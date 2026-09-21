# Copyright 2026 Tencent Inc.  All rights reserved.

"""GLM-4.5 推理思考解析器 (Glm45ReasoningParser) 单元测试。

验证 GLM-4.5 规范下的思考与正文标签解析能力。
"""

import pytest

from .common_tests import ReasoningParserTestConfig, ReasoningParserTests

CONFIG = ReasoningParserTestConfig(
    parser_name="glm45",
    output="<think>plan</think>answer",
    reasoning="plan",
    content="answer",
    truncated_output="<think>plan",
    needs_token_ids=True,
)


class TestGlm45ReasoningParser(ReasoningParserTests):
    """【测试场景】：复用公共测试基类，验证 GLM-4.5 思考标签剥离与流式/非流式解析能力。"""

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """提供 GLM-4.5 测试所需的 think 标记配置与预期切分文本。"""
        return CONFIG
