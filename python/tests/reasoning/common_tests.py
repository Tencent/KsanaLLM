# Copyright 2026 Tencent Inc.  All rights reserved.

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from openaiapi.reasoning import ReasoningParserManager

from .utils import (
    PLAIN_TEXT,
    make_reasoning_parser,
    reconstruct_reasoning_deltas,
    stream_reasoning_chunks,
    stream_reasoning_output,
)


@dataclass(frozen=True)
class ReasoningParserTestConfig:
    """Parser-owned inputs and expected exceptions for the common contract."""

    parser_name: str
    output: str
    reasoning: str
    content: str
    truncated_output: str
    needs_token_ids: bool = False
    streaming_content: str | None = None
    xfail_streaming: dict[str, str] = field(default_factory=dict)
    xfail_nonstreaming: dict[str, str] = field(default_factory=dict)


class ReasoningParserTests:
    """同一组场景由各模型的测试类继承执行，CONFIG 提供该模型的标签写法和预期正文。

    测试直接调用真实解析器，不让模型生成文本；plan 代表思考过程，answer 代表正式回答。
    """

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """要求各具体 Parser 测试提供当前模型 reasoning 测试所需的标签与文本配置。"""
        raise NotImplementedError("Parser tests must provide test_config")

    @pytest.fixture
    def reasoning_parser(self, test_config, monkeypatch):
        return make_reasoning_parser(test_config, monkeypatch)

    @staticmethod
    def _apply_xfail(request, config, test_name: str, streaming: bool) -> None:
        reasons = (
            config.xfail_streaming if streaming else config.xfail_nonstreaming
        )
        reason = reasons.get(test_name)
        if reason:
            request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))

    def test_full_response(self, test_config, reasoning_parser):
        """【测试场景】：非流式完整响应解析——输入包含完整的“思考通道 + 结束标记 + 回答通道”。

        【背景与目的】：
        验证解析器的非流式核心解析能力：
        一次性输入各模型规范的完整输出样本（例如 DeepSeek-R1 的 `<think>plan</think>answer`），
        解析器必须将思考部分（plan）剥离到 reasoning_content，并将正文部分（answer）保留在 content，
        两端均不得残留协议控制标签或前后多余的包装。
        """
        reasoning, content = reasoning_parser.extract_reasoning_content(
            test_config.output
        )

        assert reasoning == test_config.reasoning
        assert content == test_config.content

    def test_plain_content(self, reasoning_parser):
        """【测试场景】：纯文本输出响应——模型未触发思考模式，未生成任何思考标签。

        【背景与目的】：
        验证当模型输出纯正文内容（不含任何 think/response 标记）时，
        解析器能识别出思考过程不存在，返回 reasoning 为 None，并将全文原样置于 content，
        防止在普通回复场景下出现误切分或空思考字段。
        """
        reasoning, content = reasoning_parser.extract_reasoning_content(
            PLAIN_TEXT
        )

        assert reasoning is None
        assert content == PLAIN_TEXT

    def test_streaming_char_deltas(self, test_config, reasoning_parser):
        """【测试场景】：逐字符流式输入极限测试——协议标签被按单字符拆分传输。

        【背景与目的】：
        模拟最极端的流式网络分块，每个数据包仅传输 1 个字符。
        验证解析器内部的前缀缓存与流式状态机：在收到部分标签字符（如 '<'、'</'）时进行暂存，
        决不能将未完整的协议标签作为思考正文泄漏给客户端；
        完整拼接所有流式 delta 后，reasoning 与 content 必须与一次性完整解析结果严格一致。
        """
        deltas = stream_reasoning_output(reasoning_parser, test_config.output)

        reasoning, content = reconstruct_reasoning_deltas(deltas)
        assert reasoning == test_config.reasoning
        assert content == (test_config.streaming_content or test_config.content)
        assert all(
            "<think>" not in (delta.reasoning_content or "")
            for delta in deltas
        )
        assert all(
            "</think>" not in (delta.reasoning_content or "")
            for delta in deltas
        )

    def test_streaming_multi_token_deltas(
        self, test_config, reasoning_parser
    ):
        """【测试场景】：可变长度分块流式测试——模拟真实 LLM 生成中的非定长 token 字符串到达。

        【背景与目的】：
        将样本在指定下标位置（如 3、11、19）切分，产生包含长短不一的 chunk 序列。
        部分 chunk 可能恰好横跨标签和正文，或者截断在标签正中间。
        验证在此类任意长度分块下，解析器不会出现字符丢失、顺序错乱或标签泄漏。
        """
        output = test_config.output
        chunks = [output[:3], output[3:11], output[11:19], output[19:]]

        deltas = stream_reasoning_chunks(
            reasoning_parser, [chunk for chunk in chunks if chunk]
        )

        reasoning, content = reconstruct_reasoning_deltas(deltas)
        assert reasoning == test_config.reasoning
        assert content == (test_config.streaming_content or test_config.content)

    @pytest.mark.parametrize("streaming", [False, True], ids=["full", "stream"])
    def test_truncated_thinking(
        self,
        request,
        test_config,
        reasoning_parser,
        streaming,
    ):
        """【测试场景】：思考阶段提前截断（如达到 max_tokens 或用户中止）。

        【背景与目的】：
        模型仅生成了思考内容（如 `<think>plan`），尚未生成思考闭合标签便因上下文超长或中断而结束。
        验证不论在非流式还是流式模式下，解析器均能将已生成的 plan 归入 reasoning 思考字段，
        而 content 正确保持为 None，严防将未闭合的思考内容误作为回答正文输出给用户。
        """
        self._apply_xfail(
            request, test_config, "test_truncated_thinking", streaming
        )

        if streaming:
            deltas = stream_reasoning_output(
                reasoning_parser, test_config.truncated_output
            )
            reasoning, content = reconstruct_reasoning_deltas(deltas)
        else:
            reasoning, content = reasoning_parser.extract_reasoning_content(
                test_config.truncated_output
            )

        assert reasoning == "plan"
        assert content is None


class TokenBoundaryReasoningParserTests:
    """基于 Token ID 边界的推理思考解析器通用测试基类。"""

    def test_multi_token_end_marker(self, test_config, monkeypatch):
        """【测试场景】：多 Token 复合结束标记边界识别（如结束标记由连续两个 token 组成）。

        【背景与目的】：
        部分模型的思考闭合标记可能被分词器切分成多个 token（例如 [120002, 120003]）。
        验证：
        1. 当仅接收到第一个 token 时，`is_reasoning_end` 必须判定为 False（未结束）。
        2. 当完整接收到多 token 闭合序列时，判定为 True（已结束）。
        3. 调用 `extract_content_ids` 提取正文 token 时，必须精准剔除全部结束 token，仅返回后续的正文 token。
        """
        parser_class = ReasoningParserManager.get_reasoning_parser(
            test_config.parser_name
        )
        monkeypatch.setattr(parser_class, "think_start_token_id", 120_001)
        monkeypatch.setattr(
            parser_class, "think_end_token_ids", [120_002, 120_003]
        )
        parser = parser_class()

        assert parser.is_reasoning_end([7, 120_002]) is False
        assert parser.is_reasoning_end([7, 120_002, 120_003]) is True
        assert parser.extract_content_ids([7, 120_002, 120_003, 8]) == [8]
