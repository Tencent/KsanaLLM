# Copyright 2026 Tencent Inc.  All rights reserved.

"""Regression tests for the SGLang-alignment scan fixes (KSAN-1014, 2026-12-09)."""

import json

from openaiapi.function_call.json_array_parser import JsonArrayParser
from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    Function,
    Tool,
)
from openaiapi.parser.hunyuan_reasoning import maybe_normalize_hunyuan_reasoning_effort
from openaiapi.parser.reasoning_parser import Qwen3Detector
from openaiapi.request_converter import RequestConverter
from .chat_completion.utils import make_request, make_serving


def _tool(name="get_weather", parameters=None):
    return Tool(
        type="function",
        function=Function(
            name=name,
            parameters=parameters
            or {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        ),
    )


def test_hunyuan_reasoning_effort_is_normalized_from_template():
    """The Hunyuan effort mapping must run, not silently fall into the except."""
    template = "reasoning_effort reasoning_mode_token no_think"
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="medium",
    )

    maybe_normalize_hunyuan_reasoning_effort(
        request, reasoning_parser="hunyuan", chat_template=template
    )

    assert request.reasoning_effort == "high"
    assert request.chat_template_kwargs["reasoning_effort"] == "high"


def test_json_array_parser_finish_drains_one_shot_arguments():
    """A call that arrives complete in one chunk still flushes its arguments."""
    tools = [_tool()]
    parser = JsonArrayParser()
    first = parser.parse_streaming_increment(
        '[{"name":"get_weather","parameters":{"city":"Tokyo"}}]', tools
    )
    # The increment only announces the name; arguments wait for the next step.
    assert [call.name for call in first.calls] == ["get_weather"]

    end = parser.finish(tools)

    assert end.calls
    assert end.calls[0].parameters == '{"city": "Tokyo"}'


def test_reasoning_end_wins_over_tool_marker_non_stream():
    """`</think>` present later must close reasoning; a tool marker must not."""
    detector = Qwen3Detector(force_reasoning=True)
    text = '<think>think<tool_call>{"name":"f1"}</tool_call></think>answer'

    result = detector.detect_and_parse(text)

    assert "<tool_call>" in result.reasoning_text
    assert result.normal_text == "answer"


def test_reasoning_end_wins_over_tool_marker_stream():
    detector = Qwen3Detector(force_reasoning=True)
    text = '<think>think<tool_call>{"name":"f1"}</tool_call></think>answer'

    result = detector.parse_streaming_increment(text)

    assert "<tool_call>" in result.reasoning_text
    assert result.normal_text == "answer"


def test_completion_stream_logprobs_keep_content():
    """`/v1/completions` streaming must not drop the text chunk when logprobs exist."""
    converter = RequestConverter()
    logprobs = [[[(65, -0.1)], [(66, -0.2)]]]

    chunk = converter.format_completion_stream_chunk(
        "cmpl-test",
        "test-model",
        content="hi",
        logprobs=logprobs,
        token_ids=[65, 66],
        num_output_top_logprobs=1,
    )

    payload = json.loads(chunk[len("data: "):])
    choice = payload["choices"][0]
    assert choice["text"] == "hi"
    assert choice["logprobs"]["tokens"] == ["<token_65>", "<token_66>"]
    assert choice["logprobs"]["token_logprobs"] == [-0.1, -0.2]


def test_completion_stream_logprobs_without_token_ids_keep_content():
    converter = RequestConverter()
    logprobs = [[[(65, -0.1)]]]

    chunk = converter.format_completion_stream_chunk(
        "cmpl-test", "test-model", content="hi", logprobs=logprobs
    )

    payload = json.loads(chunk[len("data: "):])
    assert payload["choices"][0]["text"] == "hi"
    assert payload["choices"][0]["logprobs"]["tokens"] == ["<token_65>"]


class _IncompleteParser:
    detector = type("Detector", (), {"incomplete_tool_call_indices": {0}})()


def test_stream_finish_reason_keeps_stop_for_incomplete_call():
    serving = make_serving()

    assert (
        serving._finalize_stream_finish_reason(
            "stop",
            function_name_returned=False,
            has_tool_calls=True,
            parser=_IncompleteParser(),
        )
        == "stop"
    )
    assert (
        serving._finalize_stream_finish_reason(
            "stop",
            function_name_returned=False,
            has_tool_calls=True,
            parser=None,
        )
        == "tool_calls"
    )


def test_named_tool_choice_serializes_json_arguments():
    serving = make_serving(tool_parser="qwen25")
    request = make_request(
        tools=[_tool()],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )

    message, finish_reason = serving._build_non_streaming_tool_message(
        request=request,
        role="assistant",
        reasoning_content=None,
        content='{"city":"Tokyo"}',
        finish_reason="stop",
        uses_model_structural_tag=False,
        effective_tools=request.tools,
        tool_parser_name="qwen25",
        tokenizer=serving.tokenizer,
        history_tool_call_cnt=0,
    )

    assert finish_reason == "tool_calls"
    assert message.tool_calls
    assert message.tool_calls[0].function.arguments == '{"city":"Tokyo"}'


def test_named_tool_choice_rejects_non_json_arguments():
    serving = make_serving(tool_parser="qwen25")
    request = make_request(
        tools=[_tool()],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )

    message, finish_reason = serving._build_non_streaming_tool_message(
        request=request,
        role="assistant",
        reasoning_content=None,
        content="not json",
        finish_reason="stop",
        uses_model_structural_tag=False,
        effective_tools=request.tools,
        tool_parser_name="qwen25",
        tokenizer=serving.tokenizer,
        history_tool_call_cnt=0,
    )

    assert finish_reason == "stop"
    assert not message.tool_calls
    assert message.content == "not json"
