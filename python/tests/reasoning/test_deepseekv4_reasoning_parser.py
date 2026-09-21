# Copyright 2026 Tencent Inc.  All rights reserved.

"""DeepSeek-V4 推理思考解析器 (DeepSeekV4ReasoningParser) 单元测试。

验证 DeepSeek-V4 标准 `<think>plan</think>answer` 思考与正文标签切分及 Token 边界判断。
"""

import pytest

from .common_tests import (
    ReasoningParserTestConfig,
    ReasoningParserTests,
    TokenBoundaryReasoningParserTests,
)

CONFIG = ReasoningParserTestConfig(
    parser_name="deepseek_v4",
    output="<think>plan</think>answer",
    reasoning="plan",
    content="answer",
    truncated_output="<think>plan",
    needs_token_ids=True,
)


class TestDeepSeekV4ReasoningParser(
    ReasoningParserTests, TokenBoundaryReasoningParserTests
):
    """【测试场景】：复用公共测试基类，验证 DeepSeek-V4 思考标签剥离与 Token 级边界判定能力。"""

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """提供 DeepSeek-V4 测试所需的 think 标签配置及 Token ID 边界参数。"""
        return CONFIG
