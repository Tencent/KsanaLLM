# Copyright 2026 Tencent Inc.  All rights reserved.

"""ARC-Hunyuan-Video-v2 推理思考解析器单元测试。

验证 ARC-Hunyuan-Video-v2 规范下的 `<think>plan</think><answer>answer</answer>` 思考与正式回答标签解析能力。
"""

import pytest

from .common_tests import ReasoningParserTestConfig, ReasoningParserTests

CONFIG = ReasoningParserTestConfig(
    parser_name="arc_hunyuan_video_v2",
    output="<think>plan</think><answer>answer</answer>",
    reasoning="plan",
    content="answer",
    truncated_output="<think>plan",
    xfail_nonstreaming={
        "test_truncated_thinking": (
            "ARC-Hunyuan-Video-v2 full extraction treats an unclosed think "
            "block as content"
        )
    },
)


class TestArcHunyuanVideoV2ReasoningParser(ReasoningParserTests):
    """【测试场景】：复用公共测试基类，验证 ARC-Hunyuan-Video-v2 的双标签 (think/answer) 解析与切分能力。"""

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """提供 ARC-Hunyuan-Video-v2 测试所需的双标签格式配置与预期切分文本。"""
        return CONFIG
