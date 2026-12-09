# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Regression tests for DeepSeek V3.2 / V4 / V4.1 streaming FunctionCallParser.

Migrated from legacy ToolParserManager to openaiapi.function_call.FunctionCallParser
(backed by DeepSeekV32Detector / DeepSeekV4Detector / DeepSeekV41Detector).
"""
import pytest

from openaiapi.function_call import FunctionCallParser
from openaiapi.openai_protocol import ChatCompletionRequest, DeltaFunctionCall, DeltaToolCall


DSML_PARSERS = ("deepseekv32", "deepseekv4", "deepseekv41")

REQUEST = ChatCompletionRequest(
    messages=[],
    model="test-model",
    tools=[
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {}},
        },
        {
            "type": "function",
            "function": {"name": "get_spot", "parameters": {}},
        },
    ],
)


def make_parser(parser_name: str) -> FunctionCallParser:
    return FunctionCallParser(REQUEST.tools, parser_name)


def dsml_tags(parser_name: str):
    """Return (bot, eot, invoke, parameter) tag spellings for a DSML detector."""
    d = make_parser(parser_name).detector
    invoke = getattr(d, "invoke_start_token", "<" + d.invoke_end_token[2:-1])
    parameter = invoke.replace("invoke", "parameter")
    return (
        d.bot_token,
        d.eot_token,
        invoke,
        parameter,
    )


def drive(parser: FunctionCallParser, chunks):
    """Feed chunks one by one and collect streamed content / DeltaToolCall objects."""
    content = ""
    tool_calls = []
    for chunk in chunks:
        normal_text, calls = parser.parse_stream_chunk(chunk)
        if normal_text:
            content += normal_text
        for c in calls:
            tool_calls.append(
                DeltaToolCall(
                    index=c.tool_index,
                    function=DeltaFunctionCall(
                        name=c.name,
                        arguments=c.parameters or None,
                    ),
                )
            )
    end_text, end_calls = parser.parse_stream_end()
    if end_text:
        content += end_text
    for c in end_calls:
        tool_calls.append(
            DeltaToolCall(
                index=c.tool_index,
                function=DeltaFunctionCall(
                    name=c.name,
                    arguments=c.parameters or None,
                ),
            )
        )
    return content, tool_calls


def tool_call_blobs(tool_calls):
    blobs = []
    for call in tool_calls:
        name = call.function.name if call.function is not None else None
        arguments = call.function.arguments if call.function is not None else None
        blobs.append((name, arguments))
    return blobs


@pytest.mark.parametrize("parser_name", DSML_PARSERS)
class TestStreamingWithholdFlush:
    def test_plain_text_with_tag_like_prefix_is_not_lost(self, parser_name):
        """Deltas ending with '<' followed by non-DSML text must not lose content."""
        parser = make_parser(parser_name)
        chunks = [
            "老板，创意图片已生成：数字极光之海——多层波浪叠加出流动的极光纹理，"
            "点缀星点，深蓝到青白的",
            "渐变配色。\n\n```<",
            "yyb-product>\n[极",
            "光之海.png](<",
            "C:\\Users\\output\\极光之海.png>)\n```",
        ]
        content, tool_calls = drive(parser, chunks)
        assert content == "".join(chunks)
        assert tool_calls == []

    def test_pre_tag_text_with_tool_call(self, parser_name):
        """Plain text withheld at '<' followed by a real DSML tool call must be emitted."""
        bot, eot, invoke, _ = dsml_tags(parser_name)
        parser = make_parser(parser_name)
        chunks = [
            "让我查一下",
            "天气。<",
            f'{bot[1:]}\n{invoke} name="get_weather">\n',
            '{"city": "San Francisco"}\n',
            f"</{invoke[1:]}>\n",
            eot,
        ]
        content, tool_calls = drive(parser, chunks)
        assert content.rstrip() == "让我查一下天气。"
        blobs = tool_call_blobs(tool_calls)
        assert blobs[0][0] == "get_weather"
        assert '"city"' in "".join(arg or "" for _, arg in blobs)

    @pytest.mark.xfail(
        reason="SGLang DeepSeekV32Detector keeps eot_token in _buffer so post-call prose stays buffered",
        strict=True,
    )
    def test_trailing_text_after_tool_call(self, parser_name):
        """Text after the tool-call section must be flushed."""
        bot, eot, invoke, _ = dsml_tags(parser_name)
        parser = make_parser(parser_name)
        chunks = [
            f'{bot}\n{invoke} name="get_weather">\n{{}}\n</{invoke[1:]}>'
            f"\n{eot}",
            "调用完成。",
            "以上。",
        ]
        content, tool_calls = drive(parser, chunks)
        assert content.rstrip() == "调用完成。以上。"
        assert any(call.function.name == "get_weather" for call in tool_calls)

    def test_xml_parameter_tool_call(self, parser_name):
        bot, eot, invoke, parameter = dsml_tags(parser_name)
        parser = make_parser(parser_name)
        chunks = [
            f'{bot}\n{invoke} name="get_spot">\n',
            f'{parameter} name="city" string="true">SF'
            f"</{parameter[1:]}>\n",
            f"</{invoke[1:]}>\n{eot}",
        ]
        content, tool_calls = drive(parser, chunks)
        assert content == ""
        blobs = tool_call_blobs(tool_calls)
        assert blobs[0][0] == "get_spot"
        assert '"city": "SF"' in "".join(arg or "" for _, arg in blobs)
