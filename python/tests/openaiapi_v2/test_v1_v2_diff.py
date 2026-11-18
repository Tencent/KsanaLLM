# Copyright 2026 Tencent Inc.  All rights reserved.
"""v1 / v2 comparison: reduced v1 streaming output vs v2 on the same engine output.

Every difference must be one of the behavior changes listed in the v2 design (§2);
``CHANGES`` names the change for each scenario that differs.
"""

import asyncio
from types import SimpleNamespace

import pytest
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.serving_chat import KsanaOpenAIServingChat

from .utils import (WEATHER_TOOL, FakeModel, FakeTokenizer, cumulative_snapshots, fake_render, make_request,
                    make_serving, reduce_sse, without_ids)

TOKENIZER = FakeTokenizer()
DSV41 = dict(reasoning_parser="deepseek_v41", tool_call_parser="deepseek_v41")
QWEN3 = dict(reasoning_parser="qwen3", tool_call_parser="hermes")
PLAIN = dict(reasoning_parser=None, tool_call_parser=None)
CALL = ('\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true"> Paris </｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')
HERMES = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
NAMED = {"type": "function", "function": {"name": "get_weather"}}
THINK = {"chat_template_kwargs": {"thinking": True, "enable_thinking": True}}
NO_THINK = {"chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
TOOLS = {"tools": [WEATHER_TOOL]}

# name: (parsers, request kwargs, output text, engine finish reason)
SCENARIOS = {
    "dsv41_content": (DSV41, {}, "Hello there", "stop"),
    "dsv41_reasoning_content": (DSV41, THINK, "why\n</think>\n\nAnswer.", "stop"),
    "dsv41_reasoning_call": (DSV41, {**TOOLS, **THINK}, "why</think>Sure." + CALL, "stop"),
    "dsv41_call_no_thinking": (DSV41, TOOLS, CALL, "stop"),
    "dsv41_missing_think_end_call": (DSV41, {**TOOLS, **THINK}, "why" + CALL, "stop"),
    "dsv41_missing_think_end_no_call": (DSV41, {**TOOLS, **THINK}, "still thinking", "length"),
    "dsv41_truncated_call": (DSV41, TOOLS, CALL[:CALL.index("days")], "length"),
    "dsv41_tool_choice_none": (DSV41, {**TOOLS, "tool_choice": "none"}, "plain", "stop"),
    "dsv41_named": (DSV41, {**TOOLS, "tool_choice": NAMED}, '{"city": "Paris"}', "stop"),
    "dsv41_named_thinking": (DSV41, {**TOOLS, "tool_choice": NAMED, **THINK}, 'r</think>{"city": "Paris"}', "stop"),
    "dsv41_required": (DSV41, {**TOOLS, "tool_choice": "required"},
                       '[{"name": "get_weather", "parameters": {"city": "Paris"}}]', "stop"),
    "qwen3_reasoning_call": (QWEN3, TOOLS, "<think>why</think>\n\n" + HERMES, "stop"),
    "qwen3_content": (QWEN3, NO_THINK, "Hello", "stop"),
    "qwen3_content_and_two_calls": (QWEN3, {**TOOLS, **NO_THINK},
                                    "Sure.\n" + HERMES + "\n" + HERMES.replace("Paris", "Rome"), "stop"),
    "qwen3_truncated_call": (QWEN3, {**TOOLS, **NO_THINK}, HERMES[:HERMES.index("Paris")], "length"),
    "qwen3_reasoning_only": (QWEN3, {}, "<think>a</think>b", "stop"),
    "qwen3_named": (QWEN3, {**TOOLS, "tool_choice": NAMED, **NO_THINK}, '{"city": "Paris"}', "stop"),
    "plain_content": (PLAIN, {}, "Hello <think> world", "stop"),
    "plain_required": (PLAIN, {**TOOLS, "tool_choice": "required"},
                       '[{"name": "get_weather", "parameters": {"city": "Paris"}}]', "length"),
}

# Expected differences. Labels: §2 = design behavior change; "v1 stream bug" = v2 matches
# v1 non-streaming / SGLang and is listed for review in the MR.
SEPARATOR = "content"   # v1 stream: DSML "\n\n" separator and in-section newlines leak into content
STRING_WS = "calls"     # §2: DSML string="true" values keep their whitespace
CHANGES = {
    "dsv41_reasoning_call": {SEPARATOR, STRING_WS},
    "dsv41_call_no_thinking": {SEPARATOR, STRING_WS},
    # §2: a tool section without </think> ends reasoning and is parsed (fix).
    "dsv41_missing_think_end_call": {"reasoning", "calls", "finish_reason"},
    # §2: truncated call keeps its generated arguments (+ separator, + string whitespace).
    "dsv41_truncated_call": {SEPARATOR, "calls"},
    # v1 stream bug: required + reasoning parser re-emits the guided JSON as content at the end.
    "dsv41_required": {"content"},
    # Native Hermes (qwen3 + hermes): v1 streaming arguments depend on the chunking and can be
    # invalid JSON ('{"city": "Paris"\n'); whitespace-only content before a call is a separator.
    "qwen3_reasoning_call": {SEPARATOR, "calls"},
    "qwen3_content_and_two_calls": {SEPARATOR, "calls"},
    "qwen3_truncated_call": {"finish_reason"},   # §2 finish_reason
    # §2 finish_reason: only a normal stop with a complete call becomes tool_calls.
    "plain_required": {"finish_reason"},
}


def v1_stream(parsers, request, text, reason, step):
    config = OpenAIConfig(enable_auto_tool_choice=bool(parsers["tool_call_parser"]), **parsers)
    serving = KsanaOpenAIServingChat(
        SimpleNamespace(tokenizer=TOKENIZER, engine_args=SimpleNamespace(trust_remote_code=True)), config)
    if serving.tool_parser is not None and request.tool_choice != "none":
        request = serving.tool_parser().adjust_request(request)   # as _preprocess_chat does

    async def outputs():
        for snap in cumulative_snapshots([TOKENIZER.encode(text)], step, [reason]):
            yield 0, snap
        yield None

    async def run():
        return [chunk async for chunk in serving._chat_completion_stream_generator(  # pylint: disable=protected-access
            outputs(), "id", "m", TOKENIZER, False, request, request.messages, [3])]
    return reduce_sse(asyncio.run(run()))


def v2_stream(parsers, request, text, reason, step):
    serving = make_serving(TOKENIZER, FakeModel([TOKENIZER.encode(text)], [reason], step=step),
                           enable_auto_tool_choice=bool(parsers["tool_call_parser"]), **parsers)
    # Only output handling is compared here; rendering is covered by test_render.py.
    serving.render = fake_render

    async def run():
        return [chunk async for chunk in await serving.create_chat_completion(request)]
    return reduce_sse(asyncio.run(run()))


def differing_fields(v1, v2):
    v1, v2 = without_ids(v1)[0], without_ids(v2)[0]
    return {key for key in v1 if v1[key] != v2[key]}


@pytest.mark.parametrize("step", [1, 4])
@pytest.mark.parametrize("name", SCENARIOS)
def test_v1_v2_differences_are_design_changes(name, step):
    parsers, kwargs, text, reason = SCENARIOS[name]
    v1 = v1_stream(parsers, make_request(stream=True, **kwargs), text, reason, step)
    v2 = v2_stream(parsers, make_request(stream=True, **kwargs), text, reason, step)
    # v1 streaming results can depend on the chunking, so a registered change may not show at every step.
    assert differing_fields(v1, v2) <= CHANGES.get(name, set()), (v1, v2)
