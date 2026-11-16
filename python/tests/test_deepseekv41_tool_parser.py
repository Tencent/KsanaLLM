# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Tests for the DeepSeek-V4.1 tool parser.

V4.1 keeps the V4 DSML body but inserts a space after the DSML marker in every
tag name, so it neither matches V4's tags nor XGrammar's builtin "deepseek_v4"
template. XGrammar uses the corresponding "deepseek_v4_1" model format.

Run from the repository ``python/`` directory:
    PYTHONPATH=. python3 -m pytest tests/test_deepseekv41_tool_parser.py -q
"""
import json

import pytest

from openaiapi.tool_parsers import ToolParserManager
from openaiapi.openai_protocol import ChatCompletionRequest

# The encoder joins the assistant content and its calls block with a blank line.
SPACED_OUTPUT = (
    'reasoning</think>summary\n\n'
    '<｜DSML｜ calls>\n'
    '<｜DSML｜ invoke name="lookup">\n'
    '<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n'
    '</｜DSML｜ calls><｜end▁of▁sentence｜>'
)

# The same body with V4's unspaced tag names.
UNSPACED_OUTPUT = (
    SPACED_OUTPUT.replace("｜DSML｜ calls", "｜DSML｜tool_calls")
    .replace("｜DSML｜ invoke", "｜DSML｜invoke")
    .replace("｜DSML｜ parameter", "｜DSML｜parameter")
)


# ==============================================================================
# Tag derivation
# ==============================================================================


def test_registered_and_derives_spaced_tags():
    parser_cls = ToolParserManager.get_tool_parser("deepseek_v41")
    parser = parser_cls()

    assert parser.bot_token == "<｜DSML｜ calls>"
    assert parser.eot_token == "</｜DSML｜ calls>"
    assert parser.invoke_start_token == "<｜DSML｜ invoke"
    assert parser.invoke_end_token == "</｜DSML｜ invoke>"
    assert parser.parameter_regex.startswith('<｜DSML｜ parameter\\s+name=')


def test_inner_tags_are_spaced_too():
    """The refactor derives every regex from the class attributes, so the inner
    invoke/parameter tags must carry the space as well."""
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()

    body = (
        '\n<｜DSML｜ invoke name="lookup">\n'
        '<｜DSML｜ parameter name="q" string="true">v</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n'
    )
    assert json.loads(
        parser.extract_tool_calls(
            parser.bot_token + body + parser.eot_token, request=None
        ).tool_calls[0].function.arguments
    ) == {"q": "v"}


# ==============================================================================
# Parsing
# ==============================================================================

def test_one_shot_parse_spaced_dsml():
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    result = parser.extract_tool_calls(SPACED_OUTPUT, request=None)

    assert result.tools_called
    assert result.content == "reasoning</think>summary"
    assert result.tool_calls[0].function.name == "lookup"
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "query": "value",
        "limit": 2,
    }


def test_one_shot_parse_ignores_unspaced_v4_dsml():
    """V4.1 tag names are not a substring of the unspaced V4 spellings, so V4
    output must not be parsed by the V4.1 parser."""
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    result = parser.extract_tool_calls(UNSPACED_OUTPUT, request=None)

    assert not result.tools_called
    assert result.tool_calls == []


@pytest.mark.parametrize("tool_parser", ["deepseek_v4", "deepseek_v32"])
def test_unspaced_formats_reject_spaced_v4_dsml(tool_parser):
    parser = ToolParserManager.get_tool_parser(tool_parser)()
    result = parser.extract_tool_calls(SPACED_OUTPUT, request=None)

    assert not result.tools_called
    assert result.tool_calls == []


def test_qualified_tool_name_is_returned_unsplit():
    """Known deviation (see the NOTE in the parser docstring): a namespace never
    reaches the prompt, so a qualified name the model emits stays qualified."""
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    result = parser.extract_tool_calls(
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="search::lookup">\n'
        '<｜DSML｜ parameter name="q" string="true">v</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n</｜DSML｜ calls>',
        request=None,
    )

    assert result.tools_called
    assert result.tool_calls[0].function.name == "search::lookup"


def test_parse_accepts_direct_json_body():
    """The V3.2 lineage parser accepts a bare JSON object as the invoke body,
    which is what the model emits while its calls are unconstrained."""
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    text = (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
        '{"city": "Beijing"}\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    )
    result = parser.extract_tool_calls(text, request=None)

    assert result.tools_called
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "city": "Beijing"
    }


# ==============================================================================
# Streaming
# ==============================================================================


def _streaming_text(parser) -> str:
    """Two invoke blocks separated by a newline, as the model emits them."""
    d = parser.dsml_token
    param = "<" + d + " parameter"
    close_param = "</" + d + " parameter>"
    body = []
    for path in ("a.md", "b.md"):
        body.append(
            parser.invoke_start_token + ' name="read_text">' + "\n"
            + param + ' name="file_path" string="true">' + path + close_param
            + "\n" + parser.invoke_end_token
        )
    return parser.bot_token + "\n" + "\n".join(body) + "\n" + parser.eot_token


def _collect(parser, chunks):
    deltas, previous_text, previous_ids = [], "", []
    for chunk in chunks:
        ids = [ord(ch) for ch in chunk]
        current_text, current_ids = previous_text + chunk, previous_ids + ids
        deltas.append(
            parser.extract_tool_calls_streaming(
                previous_text, current_text, chunk,
                previous_ids, current_ids, ids, None)
        )
        previous_text, previous_ids = current_text, current_ids
    return [delta for delta in deltas if delta is not None]


def test_streaming_does_not_leak_newline_between_invokes():
    """The newline the model writes after </invoke> belongs to the tool-call
    section: it must not be flushed as a content delta carrying the next
    call's name (reported as a stray ``content: "\\n"`` chunk)."""
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    parser._tool_indices = {}
    text = _streaming_text(parser)

    invokes = text.index(parser.invoke_end_token) + len(parser.invoke_end_token)
    chunks = (text[:invokes], text[invokes:])

    deltas = _collect(parser, chunks)
    assert "".join(delta.content or "" for delta in deltas) == ""

    calls = {}
    for delta in deltas:
        for call in delta.tool_calls:
            entry = calls.setdefault(call.index, {"name": "", "arguments": ""})
            if call.function and call.function.name:
                entry["name"] = call.function.name
            if call.function:
                entry["arguments"] += call.function.arguments or ""
    assert [entry["name"] for entry in calls.values()] == ["read_text"] * 2
    assert [
        json.loads(entry["arguments"]) for entry in calls.values()
    ] == [{"file_path": "a.md"}, {"file_path": "b.md"}]


def test_streaming_keeps_content_before_a_wrapper_less_invoke():
    """Text in front of an <invoke> that has no block opener is real content."""
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    parser._tool_indices = {}
    text = _streaming_text(parser)
    body = text[text.index(parser.invoke_start_token):]

    deltas = _collect(parser, ("前置正文", body))
    assert "".join(delta.content or "" for delta in deltas) == "前置正文"


def test_streaming_drops_template_blank_line_before_tool_block():
    """The blank line the chat template inserts before a tool block is filler:
    it must not be emitted as content, whether it arrives alone or with the
    block (sglang trims it the same way)."""
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    parser._tool_indices = {}
    body = _streaming_text(parser)

    deltas = _collect(parser, ("\n\n", body))
    assert "".join(delta.content or "" for delta in deltas) == ""


def test_streaming_keeps_trailing_newlines_of_plain_text():
    """Whitespace held back at the end of plain text is released when the
    stream finishes, so a normal answer that ends with a blank line is intact."""
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    parser._tool_indices = {}

    deltas = _collect(parser, ("你好", "\n\n"))
    tail = parser.flush_streaming("你好\n\n")
    content = "".join(delta.content or "" for delta in deltas)
    content += tail.content if tail else ""
    assert content == "你好\n\n"


# ==============================================================================
# Structural tag
# ==============================================================================

def test_v41_uses_xgrammar_structural_tag():
    parser_cls = ToolParserManager.get_tool_parser("deepseek_v41")
    assert parser_cls.structural_tag_model == "deepseek_v4_1"


@pytest.mark.parametrize("thinking", [False, True])
def test_structural_tag_output_matches_encoder_and_parser(thinking):
    from openaiapi import encoding_dsv41

    tools = [{"type": "function", "function": {
        "name": "lookup", "strict": True,
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query", "limit"], "additionalProperties": False},
    }}]
    mode = "thinking" if thinking else "chat"
    messages = [{"role": "system", "content": "", "tools": tools},
                {"role": "user", "content": "question"}]
    prompt = encoding_dsv41.encode_messages(messages, thinking_mode=mode)
    assert prompt.endswith("<think>" if thinking else "</think>")
    full = encoding_dsv41.encode_messages(
        messages + [{"role": "assistant", "content": "",
          "reasoning_content": "plan" if thinking else "",
          "tool_calls": [{"type": "function", "function": {
              "name": "lookup", "arguments": '{"query":"value","limit":2}'}}]}],
        thinking_mode=mode,
    )
    assert full.startswith(prompt)
    output = full[len(prompt):]
    parser = ToolParserManager.get_tool_parser("deepseek_v41")()
    parser.model_structural_tag_enabled = True
    tool_output = output.split("</think>", 1)[-1] if thinking else output
    parsed = parser.extract_tool_calls(tool_output, request=None)
    assert parsed.tools_called
    assert parsed.tool_calls[0].function.name == "lookup"
    assert json.loads(parsed.tool_calls[0].function.arguments) == {"query": "value", "limit": 2}

    arguments = []
    request = ChatCompletionRequest(model="test-model", messages=[], tools=tools)
    previous = ""
    for char in tool_output:
        current = previous + char
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous, current_text=current, delta_text=char,
            previous_token_ids=[], current_token_ids=[], delta_token_ids=[], request=request,
        )
        previous = current
        if delta and delta.tool_calls:
            for call in delta.tool_calls:
                if call.function and call.function.arguments:
                    arguments.append(call.function.arguments)
    assert json.loads("".join(arguments)) == {"query": "value", "limit": 2}
