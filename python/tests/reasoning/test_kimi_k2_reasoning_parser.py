# Copyright 2026 Tencent Inc.  All rights reserved.

"""Kimi-K2/Kimi-K2.5 推理思考解析器 (KimiK2ReasoningParser) 单元测试。

Kimi-K2 与 DeepSeek-V3 共用 `<think>` / `</think>` 思考边界，本模块用同一组
公共用例验证 `kimi_k2` 注册名复用的确实是 V3 的解析语义。
"""

import pytest

from openaiapi.reasoning import ReasoningParserManager
from openaiapi.reasoning.deepseek_v3_reasoning_parser import (
    DeepSeekV3ReasoningParser,
)
from openaiapi.reasoning.kimi_k2_reasoning_parser import KimiK2ReasoningParser

from .common_tests import (
    ReasoningParserTestConfig,
    ReasoningParserTests,
    TokenBoundaryReasoningParserTests,
)
from .utils import make_reasoning_parser, stream_reasoning_output


CONFIG = ReasoningParserTestConfig(
    parser_name="kimi_k2",
    output="<think>plan</think>answer",
    reasoning="plan",
    content="answer",
    truncated_output="<think>plan",
    needs_token_ids=True,
)


class TestKimiK2ReasoningParser(
    ReasoningParserTests, TokenBoundaryReasoningParserTests
):
    """继承通用思考解析与 Token 边界测试套件，执行 Kimi-K2 的基准用例。"""

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """向公共测试套件注入 Kimi-K2 的 think 标签与 token 边界测试配置。"""
        return CONFIG


def test_kimi_k2_registration_reuses_v3_semantics():
    """【测试场景】：`kimi_k2` 注册名映射到 DeepSeek-V3 解析器。

    【背景与目的】：
    Kimi-K2/K2.5 的思考边界与 DeepSeek-V3 一致，启动时必须支持
    `--reasoning-parser kimi_k2`，并且解析行为与 `deepseek_v3` 完全相同。
    """
    assert issubclass(KimiK2ReasoningParser, DeepSeekV3ReasoningParser)
    assert (
        ReasoningParserManager.get_reasoning_parser("kimi_k2")
        is KimiK2ReasoningParser
    )


@pytest.mark.xfail(
    reason=(
        "Kimi-K2 inherits DeepSeek-V3 extraction: full extraction strips the "
        "delimiter newline but streaming does not"
    ),
    strict=True,
)
def test_streaming_matches_full_response_with_delimiter_newline(monkeypatch):
    """【测试场景】：思考结束标签 `</think>` 与正式回答 `answer` 之间存在分隔换行符 `\n`。

    【背景与目的】：
    与 DeepSeek-V3 相同，非流式实现会把结束标签后紧随的换行符视作协议分隔符消费掉，
    而逐字符流式输入时该换行符会保留。此处以 xfail 记录继承来的已知差异。
    """
    parser = make_reasoning_parser(CONFIG, monkeypatch)
    deltas = stream_reasoning_output(
        parser, "<think>plan</think>\nanswer"
    )

    content = "".join(delta.content or "" for delta in deltas)
    assert content == "answer"
