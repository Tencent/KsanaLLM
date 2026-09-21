# Copyright 2026 Tencent Inc.  All rights reserved.

"""ARC-Hunyuan-Video-v1.1 推理思考解析器单元测试。

验证 ARC-Hunyuan-Video-v1.1 中文思考引导词规范（"思考中:\nplan\n\n总结如下:\nanswer"）的提取与切分功能。
"""

import pytest

from .common_tests import ReasoningParserTestConfig, ReasoningParserTests

CONFIG = ReasoningParserTestConfig(
    parser_name="arc_hunyuan_video_v1.1",
    output="思考中:\nplan\n\n总结如下:\nanswer",
    reasoning="plan",
    content="answer",
    truncated_output="思考中:\nplan",
)


class TestArcHunyuanVideoV11ReasoningParser(ReasoningParserTests):
    """【测试场景】：复用公共测试基类，验证 ARC-Hunyuan-Video-v1.1 中文提示语格式的流式与非流式切分能力。"""

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """提供 ARC-Hunyuan-Video-v1.1 测试所需的中文引导词配置与预期切分文本。"""
        return CONFIG
