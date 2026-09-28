# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Regression tests for the DeepSeek V3.2 / V4 / V4.1 streaming tool parser.

Locks the withhold/flush buffer semantics of
``DeepSeekV32ToolParser.extract_tool_calls_streaming`` (inherited by
``DeepSeekV4ToolParser`` and ``DeepSeekV41ToolParser``), which previously lost
content when a delta ended with a potential DSML tag prefix (e.g. "<").

The three formats differ only in their tag names -- V3.2 uses
``function_calls``, V4 renames the outer block to ``tool_calls``, and V4.1 adds a
leading space to every name -- so the tag spellings are derived from the parser
class attributes instead of being hardcoded per format.

Run from the repository ``python/`` directory:
    PYTHONPATH=. python3 -m pytest tests/test_deepseekv32_tool_parser.py -q
"""
import pytest

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.tool_parsers.abstract_tool_parser import ToolParserManager
# Importing the abstract_tool_parser submodule loads the tool_parsers
# package __init__, which imports all parser modules and runs their
# @register_module decorators, so get_tool_parser() can find them.

DSML_PARSERS = ["deepseek_v32", "deepseek_v4", "deepseek_v41"]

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


def dsml_tags(parser_name: str):
    """Return (bot, eot, invoke, parameter) tag spellings for a DSML parser."""
    parser = make_parser(parser_name)
    dsml = parser.dsml_token
    return (
        parser.bot_token,
        parser.eot_token,
        f"<{dsml}{parser.invoke_tag_name}",
        f"<{dsml}{parser.parameter_tag_name}",
    )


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


@pytest.mark.parametrize("parser_name", DSML_PARSERS)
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
        bot, eot, invoke, _ = dsml_tags(parser_name)
        parser = make_parser(parser_name)
        chunks = [
            "让我查一下",
            "天气。<",  # withheld: may start a DSML tag
            f"{bot[1:]}\n{invoke} name=\"get_weather\">\n",
            "{\"city\": \"San Francisco\"}\n",
            f"</{invoke[1:]}>\n",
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
        bot, eot, invoke, _ = dsml_tags(parser_name)
        parser = make_parser(parser_name)
        chunks = [
            f"{bot}\n{invoke} name=\"get_weather\">\n{{}}\n</{invoke[1:]}>"
            f"\n{eot}",
            "调用完成。",
            "以上。",
        ]
        content, tool_calls = drive(parser, chunks)
        assert content.rstrip() == "调用完成。以上。"
        assert len(tool_calls) == 2

    def test_xml_parameter_tool_call(self, parser_name):
        bot, eot, invoke, parameter = dsml_tags(parser_name)
        parser = make_parser(parser_name)
        chunks = [
            f"{bot}\n{invoke} name=\"get_spot\">\n",
            f"{parameter} name=\"city\" string=\"true\">SF"
            f"</{parameter[1:]}>\n",
            f"</{invoke[1:]}>\n{eot}",
        ]
        content, tool_calls = drive(parser, chunks)
        assert content == ""
        blobs = tool_call_blobs(tool_calls)
        assert blobs[0][0] == "get_spot"
        assert "\"city\": \"SF\"" in blobs[1][1]
