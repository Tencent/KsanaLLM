# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Regression tests for DeepSeek V3.2 / V4 streaming tool parser.

Locks the withhold/flush buffer semantics of
``DeepSeekV32ToolParser.extract_tool_calls_streaming`` (inherited by
``DeepSeekV4ToolParser``), which previously lost content when a delta ended
with a potential DSML tag prefix (e.g. "<").

Run from the repository ``python/`` directory:
    PYTHONPATH=. python3 -m pytest tests/test_deepseekv32_tool_parser.py -q
"""
import pytest

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.tool_parsers.abstract_tool_parser import ToolParserManager
# Importing the abstract_tool_parser submodule loads the tool_parsers
# package __init__, which imports all parser modules and runs their
# @register_module decorators, so get_tool_parser() can find them.

# Outer DSML wrapper per parser: V3.2 uses function_calls, V4 uses tool_calls.
DSML_WRAPPERS = {
    "deepseek_v32": ("<｜DSML｜function_calls>", "</｜DSML｜function_calls>"),
    "deepseek_v4": ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"),
}

REQUEST = ChatCompletionRequest(
    messages=[],
    model="test-model",
    tools=[{
        "type": "function",
        "function": {"name": "get_weather", "parameters": {}},
    }],
)


def make_parser(parser_name: str):
    return ToolParserManager.get_tool_parser(parser_name)()


def drive(parser, chunks):
    """Feed chunks one by one and collect streamed content / tool calls."""
    content = ""
    tool_calls = []
    full_text = ""
    for chunk in chunks:
        previous_text = full_text
        full_text += chunk
        message = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=full_text,
            delta_text=chunk,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=REQUEST,
        )
        if message is None:
            continue
        if message.content:
            content += message.content
        if message.tool_calls:
            tool_calls.extend(message.tool_calls)
    return content, tool_calls


def tool_call_blobs(tool_calls):
    """Extract (name, arguments) pairs from streamed DeltaToolCall list."""
    blobs = []
    for call in tool_calls:
        name = None
        arguments = None
        if call.function is not None:
            name = call.function.get("name") if isinstance(call.function, dict) \
                else call.function.name
            arguments = call.function.get("arguments") if isinstance(call.function, dict) \
                else call.function.arguments
        blobs.append((name, arguments))
    return blobs


@pytest.mark.parametrize("parser_name", list(DSML_WRAPPERS))
class TestStreamingWithholdFlush:
    def test_plain_text_with_tag_like_prefix_is_not_lost(self, parser_name):
        """Replay of the incident log: deltas ending with '<' were withheld
        and then silently dropped. Content must match the input exactly."""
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
        """Plain text withheld at '<' followed by a real DSML tool call:
        the pre-tag text must be flushed and the tool call parsed."""
        bot, eot = DSML_WRAPPERS[parser_name]
        parser = make_parser(parser_name)
        chunks = [
            "让我查一下",
            "天气。<",  # withheld: may start a DSML tag
            f"{bot[1:]}\n<｜DSML｜invoke name=\"get_weather\">\n",
            "{\"city\": \"San Francisco\"}\n",
            "</｜DSML｜invoke>\n",
            eot,
        ]
        content, tool_calls = drive(parser, chunks)
        assert content.rstrip() == "让我查一下天气。"
        blobs = tool_call_blobs(tool_calls)
        assert blobs[0][0] == "get_weather"
        assert "\"city\"" in blobs[1][1]

    def test_trailing_text_after_tool_call(self, parser_name):
        """Text after the tool-call section must not be withheld forever by
        the leftover end tag."""
        bot, eot = DSML_WRAPPERS[parser_name]
        parser = make_parser(parser_name)
        chunks = [
            f"{bot}\n<｜DSML｜invoke name=\"get_weather\">\n{{}}\n</｜DSML｜invoke>\n{eot}",
            "调用完成。",
            "以上。",
        ]
        content, tool_calls = drive(parser, chunks)
        assert content.rstrip() == "调用完成。以上。"
        assert len(tool_calls) == 2

    def test_xml_parameter_tool_call(self, parser_name):
        bot, eot = DSML_WRAPPERS[parser_name]
        parser = make_parser(parser_name)
        chunks = [
            f"{bot}\n<｜DSML｜invoke name=\"get_spot\">\n",
            "<｜DSML｜parameter name=\"city\" string=\"true\">SF</｜DSML｜parameter>\n",
            f"</｜DSML｜invoke>\n{eot}",
        ]
        content, tool_calls = drive(parser, chunks)
        assert content == ""
        blobs = tool_call_blobs(tool_calls)
        assert blobs[0][0] == "get_spot"
        assert "\"city\": \"SF\"" in blobs[1][1]
