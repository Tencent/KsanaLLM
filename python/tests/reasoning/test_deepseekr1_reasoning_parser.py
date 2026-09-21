# Copyright 2026 Tencent Inc.  All rights reserved.

"""DeepSeek-R1 推理思考解析器 (DeepSeekR1ReasoningParser) 单元测试。

验证 DeepSeek-R1 规范下的 `<think>` 和 `</think>` 标签切分、Token 边界判断，
以及思考结束标签与正式回答之间的分隔换行符在流式与非流式下的边界行为。
"""

import pytest

from .common_tests import (
    ReasoningParserTestConfig,
    ReasoningParserTests,
    TokenBoundaryReasoningParserTests,
)
from .utils import make_reasoning_parser, stream_reasoning_output


CONFIG = ReasoningParserTestConfig(
    parser_name="deepseek_r1",
    output="<think>plan</think>answer",
    reasoning="plan",
    content="answer",
    truncated_output="<think>plan",
    needs_token_ids=True,
)


class TestDeepSeekR1ReasoningParser(
    ReasoningParserTests, TokenBoundaryReasoningParserTests
):
    """继承通用思考解析与 Token 边界测试套件，执行 DeepSeek-R1 规范的基准用例。"""

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """向公共测试套件注入 DeepSeek-R1 的 think 标签与 token 边界测试配置。"""
        return CONFIG


@pytest.mark.xfail(
    reason=(
        "DeepSeek-R1 full extraction consumes the delimiter newline but "
        "streaming does not"
    ),
    strict=True,
)
def test_streaming_matches_full_response_with_delimiter_newline(monkeypatch):
    """【测试场景】：思考结束标签 `</think>` 与正式回答 `answer` 之间存在分隔换行符 `\n`。

    【背景与目的】：
    模型输出结构为 `<think>plan</think>\nanswer`，非流式实现会将结束标签后紧随的换行符视作协议分隔符消费掉，
    仅将 "answer" 作为正文。但在逐字符流式输入场景下，该换行符会延迟到达，
    需要验证流式解析行为是否能与非流式保持严格一致。
    （注：当前实现流式仍会保留该换行符，此处以 xfail 记录已知差异场景以待后续修复对齐）。
    """
    parser = make_reasoning_parser(CONFIG, monkeypatch)
    deltas = stream_reasoning_output(
        parser, "<think>plan</think>\nanswer"
    )

    # 收集解析器实际发出的正文内容，严格校验是否泄漏协议分隔换行
    content = "".join(delta.content or "" for delta in deltas)
    assert content == "answer"
