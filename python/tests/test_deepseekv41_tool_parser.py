# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Tests for the DeepSeek-V4.1 tool parser (migrated to FunctionCallParser / DeepSeekV41Detector)."""
import json

import pytest

from openaiapi.function_call import FunctionCallParser
from openaiapi.function_call.deepseekv41_detector import DeepSeekV41Detector
from openaiapi.openai_protocol import ChatCompletionRequest


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_text",
            "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search::lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    },
]

TOOL_MODELS = ChatCompletionRequest(model="test-model", messages=[], tools=TOOLS).tools

SPACED_OUTPUT = (
    "reasoning</think>summary\n\n"
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="lookup">\n'
    '<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls><｜end▁of▁sentence｜>"
)

UNSPACED_OUTPUT = (
    SPACED_OUTPUT.replace("｜DSML｜ calls", "｜DSML｜tool_calls")
    .replace("｜DSML｜ invoke", "｜DSML｜invoke")
    .replace("｜DSML｜ parameter", "｜DSML｜parameter")
)


def _make_parser(name: str = "deepseekv41") -> FunctionCallParser:
    return FunctionCallParser(TOOL_MODELS, name)


def test_registered_and_derives_spaced_tags():
    parser = _make_parser("deepseekv41")
    det = parser.detector
    assert isinstance(det, DeepSeekV41Detector)
    assert det.bot_token == "<｜DSML｜ calls>"
    assert det.eot_token == "</｜DSML｜ calls>"
    assert det.invoke_start_token == "<｜DSML｜ invoke"
    assert det.invoke_end_token == "</｜DSML｜ invoke>"
    assert det.parameter_regex.startswith(r"<｜DSML｜ parameter\s+name=")


def test_inner_tags_are_spaced_too():
    parser = _make_parser("deepseekv41")
    det = parser.detector
    body = (
        '\n<｜DSML｜ invoke name="lookup">\n'
        '<｜DSML｜ parameter name="q" string="true">v</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
    )
    normal, calls = parser.parse_non_stream(det.bot_token + body + det.eot_token)
    assert normal == ""
    assert json.loads(calls[0].parameters) == {"q": "v"}


def test_one_shot_parse_spaced_dsml():
    parser = _make_parser("deepseekv41")
    normal, calls = parser.parse_non_stream(SPACED_OUTPUT)

    assert len(calls) == 1
    assert normal == "reasoning</think>summary"
    assert calls[0].name == "lookup"
    assert json.loads(calls[0].parameters) == {"query": "value", "limit": 2}


def test_one_shot_parse_ignores_unspaced_v4_dsml():
    parser = _make_parser("deepseekv41")
    _, calls = parser.parse_non_stream(UNSPACED_OUTPUT)
    assert calls == []


@pytest.mark.parametrize("tool_parser", ["deepseekv4", "deepseekv32"])
def test_unspaced_formats_reject_spaced_v4_dsml(tool_parser):
    parser = _make_parser(tool_parser)
    _, calls = parser.parse_non_stream(SPACED_OUTPUT)
    assert calls == []


def test_qualified_tool_name_is_returned_unsplit():
    parser = _make_parser("deepseekv41")
    _, calls = parser.parse_non_stream(
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="search::lookup">\n'
        '<｜DSML｜ parameter name="q" string="true">v</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    )
    assert len(calls) == 1
    assert calls[0].name == "search::lookup"


def test_parse_accepts_direct_json_body():
    parser = _make_parser("deepseekv41")
    text = (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
        '{"city": "Beijing"}\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    )
    _, calls = parser.parse_non_stream(text)
    assert len(calls) == 1
    assert json.loads(calls[0].parameters) == {"city": "Beijing"}


def _streaming_text(det) -> str:
    param = det.invoke_start_token.replace("invoke", "parameter")
    close_param = "</" + param[1:] + ">"
    body = []
    for path in ("a.md", "b.md"):
        body.append(
            det.invoke_start_token
            + ' name="read_text">'
            + "\n"
            + param
            + ' name="file_path" string="true">'
            + path
            + close_param
            + "\n"
            + det.invoke_end_token
        )
    return det.bot_token + "\n" + "\n".join(body) + "\n" + det.eot_token


def _collect(parser: FunctionCallParser, chunks):
    normal = ""
    calls_by_idx = {}
    for chunk in chunks:
        n, cs = parser.parse_stream_chunk(chunk)
        normal += n
        for c in cs:
            entry = calls_by_idx.setdefault(c.tool_index, {"name": "", "arguments": ""})
            if c.name:
                entry["name"] = c.name
            entry["arguments"] += c.parameters
    n_end, cs_end = parser.parse_stream_end()
    normal += n_end
    for c in cs_end:
        entry = calls_by_idx.setdefault(c.tool_index, {"name": "", "arguments": ""})
        if c.name:
            entry["name"] = c.name
        entry["arguments"] += c.parameters
    return normal, calls_by_idx


def test_streaming_does_not_leak_newline_between_invokes():
    parser = _make_parser("deepseekv41")
    text = _streaming_text(parser.detector)
    invokes = text.index(parser.detector.invoke_end_token) + len(
        parser.detector.invoke_end_token
    )
    normal, calls = _collect(parser, (text[:invokes], text[invokes:]))
    assert normal == ""
    assert [calls[i]["name"] for i in sorted(calls)] == ["read_text", "read_text"]
    assert [json.loads(calls[i]["arguments"]) for i in sorted(calls)] == [
        {"file_path": "a.md"},
        {"file_path": "b.md"},
    ]


def test_streaming_drops_template_blank_line_before_tool_block():
    parser = _make_parser("deepseekv41")
    body = _streaming_text(parser.detector)
    normal, _ = _collect(parser, ("summary\n\n<", body[1:]))
    assert normal == "summary"


def test_streaming_keeps_trailing_newlines_of_plain_text():
    parser = _make_parser("deepseekv41")
    normal, _ = _collect(parser, ("你好", "\n\n"))
    assert normal == "你好\n\n"


def test_v41_uses_xgrammar_structural_tag():
    det = _make_parser("deepseekv41").detector
    assert det.get_structural_tag_name() == "deepseek_v4_1"


@pytest.mark.parametrize("thinking", [False, True])
def test_structural_tag_output_matches_encoder_and_parser(thinking):
    from openaiapi.chat_encoding import encoding_dsv41

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query", "limit"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    mode = "thinking" if thinking else "chat"
    messages = [
        {"role": "system", "content": "", "tools": tools},
        {"role": "user", "content": "question"},
    ]
    prompt = encoding_dsv41.encode_messages(messages, thinking_mode=mode)
    assert prompt.endswith("<think>" if thinking else "</think>")
    full = encoding_dsv41.encode_messages(
        messages
        + [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "plan" if thinking else "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"query":"value","limit":2}',
                        },
                    }
                ],
            }
        ],
        thinking_mode=mode,
    )
    assert full.startswith(prompt)
    output = full[len(prompt):]
    req_tools = ChatCompletionRequest(model="test-model", messages=[], tools=tools).tools
    tool_output = output.split("</think>", 1)[-1] if thinking else output

    parser = FunctionCallParser(req_tools, "deepseekv41")
    _, parsed_calls = parser.parse_non_stream(tool_output)
    assert len(parsed_calls) == 1
    assert parsed_calls[0].name == "lookup"
    assert json.loads(parsed_calls[0].parameters) == {"query": "value", "limit": 2}

    stream_parser = FunctionCallParser(req_tools, "deepseekv41")
    arguments = []
    for char in tool_output:
        _, calls = stream_parser.parse_stream_chunk(char)
        for call in calls:
            if call.parameters:
                arguments.append(call.parameters)
    _, end_calls = stream_parser.parse_stream_end()
    for call in end_calls:
        if call.parameters:
            arguments.append(call.parameters)
    assert json.loads("".join(arguments)) == {"query": "value", "limit": 2}


@pytest.mark.parametrize("thinking", [False, True])
def test_auto_json_or_tool_constraint_preserved(thinking):
    parser = _make_parser("deepseekv41")
    rf = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": {"result": {"type": "integer"}},
                "required": ["result"],
                "additionalProperties": False,
            },
        },
    }
    kind, tag = parser.get_structure_constraint(
        "auto", thinking_mode=thinking, response_format=rf
    )
    assert kind == "structural_tag"
    d = tag.model_dump()
    if thinking:
        assert d["format"]["type"] == "sequence"
        _, branch = d["format"]["elements"]
        assert branch["type"] == "or"
    else:
        assert d["format"]["type"] == "or"
        branch = d["format"]
    assert "<｜DSML｜ calls>" in json.dumps(branch["elements"][0], ensure_ascii=False)
    assert branch["elements"][1]["type"] == "json_schema"
