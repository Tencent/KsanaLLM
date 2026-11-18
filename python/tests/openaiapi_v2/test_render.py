# Copyright 2026 Tencent Inc.  All rights reserved.
"""Rendering: v2's serving renders through v1 ``_preprocess_chat``; DeepSeek render -> parse round trip.

v2 no longer has its own rendering code, so these tests check the wiring instead: the encoding's
``v1_encoding_flag`` must select the same v1 branch and the tool parser the request would use.

Real tokenizers are opt-in: ``KSANA_V2_MODEL_DIRS='[["/path/to/model", "qwen3", "hermes"], ...]'``.
"""

import asyncio
import copy
import json
import os
from types import SimpleNamespace

import pytest
from openaiapi.encodings import (ChatEncodingManager, DeepSeekV4ChatEncoding, DeepSeekV32ChatEncoding,
                                 DeepSeekV41ChatEncoding)
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.serving_chat import KsanaOpenAIServingChat
from openaiapi.serving_chat_v2 import KsanaOpenAIServingChatV2
from tool_use.badcases.builders import build_request
from tool_use.badcases.cases import BAD_CASES

from .utils import WEATHER_TOOL, FakeModel, FakeTokenizer, feed_ids, fold_events

DSML = {"deepseek_v32": ("deepseek_v3", DeepSeekV32ChatEncoding),
        "deepseek_v4": ("deepseek_v4", DeepSeekV4ChatEncoding),
        "deepseek_v41": ("deepseek_v41", DeepSeekV41ChatEncoding)}
TIME_TOOL = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
EXTRA_REQUESTS = [
    {"messages": [{"role": "user", "content": "hi"}]},
    {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": [{"type": "text", "text": "a"}]}],
     "tools": [WEATHER_TOOL], "chat_template_kwargs": {"thinking": True}, "reasoning_effort": "high"},
    {"messages": [{"role": "user", "content": "x"},
                  {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {
                      "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                  {"role": "tool", "tool_call_id": "c", "content": "sunny"}],
     "tools": [WEATHER_TOOL], "tool_choice": "none", "response_format": {"type": "json_object"}},
]


def corpus():
    requests = [build_request(case, stream=False, drop_stream_options=True) for case in BAD_CASES]
    return [{**request, "model": "m"} for request in requests + EXTRA_REQUESTS]


async def v1_prompt_ids(tokenizer, model_config, reasoning_parser, tool_call_parser, data):
    config = OpenAIConfig(reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser,
                          enable_auto_tool_choice=True)
    serving = KsanaOpenAIServingChat(SimpleNamespace(tokenizer=tokenizer, engine_args=model_config), config)
    request = ChatCompletionRequest.model_validate(copy.deepcopy(data))
    _, _, prompts = await serving._preprocess_chat(  # pylint: disable=protected-access
        request, tokenizer, request.messages, chat_template=None, chat_template_content_format="auto",
        add_generation_prompt=request.add_generation_prompt, continue_final_message=request.continue_final_message,
        tool_dicts=None if request.tools is None else [tool.model_dump() for tool in request.tools],
        chat_template_kwargs=request.chat_template_kwargs, tool_parser=serving.tool_parser,
        truncate_prompt_tokens=request.truncate_prompt_tokens, add_special_tokens=request.add_special_tokens)
    return prompts[0]["prompt_token_ids"]


def v2_serving(tokenizer, model_config, reasoning_parser, tool_call_parser, *, encoding_name="auto"):
    """A v2 serving over a fake engine, for rendering only."""
    encoding = ChatEncodingManager.create(tokenizer, model_config, chat_encoding=encoding_name,
                                          reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser,
                                          enable_auto_tool_choice=True)
    config = OpenAIConfig(reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser,
                          enable_auto_tool_choice=True, openai_impl="v2", chat_encoding=encoding_name)
    server = SimpleNamespace(tokenizer=tokenizer, model=FakeModel([[]]), engine_args=model_config)
    return KsanaOpenAIServingChatV2(server, config, encoding)


def assert_same_prompts(tokenizer, model_config, reasoning_parser, tool_call_parser):
    serving = v2_serving(tokenizer, model_config, reasoning_parser, tool_call_parser)
    for data in corpus():
        request = ChatCompletionRequest.model_validate(copy.deepcopy(data))
        try:
            expected = asyncio.run(v1_prompt_ids(tokenizer, model_config, reasoning_parser, tool_call_parser, data))
        except (ValueError, TypeError, KeyError) as error:   # v1 rejects: v2 must reject too
            with pytest.raises(type(error)):
                asyncio.run(serving.render(request))
            continue
        actual = asyncio.run(serving.render(request))[1]["prompt_token_ids"]
        assert actual == expected, json.dumps(data)[:300]


@pytest.mark.parametrize("tool_call_parser", DSML)
def test_dsml_render_matches_v1(tool_call_parser):
    reasoning_parser, module = DSML[tool_call_parser]
    model_config = SimpleNamespace(trust_remote_code=True, model_type=None, max_token_len=1 << 20)
    assert type(ChatEncodingManager.create(FakeTokenizer(), model_config, reasoning_parser=reasoning_parser,
                                           tool_call_parser=tool_call_parser)) is module
    assert_same_prompts(FakeTokenizer(), model_config, reasoning_parser, tool_call_parser)


REAL_MODELS = json.loads(os.environ.get("KSANA_V2_MODEL_DIRS") or "[]")


@pytest.mark.skipif(not REAL_MODELS, reason="set KSANA_V2_MODEL_DIRS for real tokenizers")
@pytest.mark.parametrize("model", REAL_MODELS or [None], ids=[os.path.basename(m[0]) for m in REAL_MODELS] or None)
def test_real_tokenizer_render_matches_v1(model):
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
    path, reasoning_parser, tool_call_parser = model
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    assert_same_prompts(tokenizer, SimpleNamespace(trust_remote_code=True, model_type=None, max_token_len=1 << 20),
                        reasoning_parser, tool_call_parser)


# ---- round trip: an assistant turn rendered by the encoding parses back to the same message
ASSISTANT_TURNS = [
    {"content": "", "tool_calls": [("get_weather", {"city": "Paris", "days": 3})]},
    {"content": "Checking both.", "tool_calls": [
        ("get_weather", {"city": " New York\n", "days": 1}),
        ("get_time", {"zone": {"name": "UTC", "offset": 0}, "flags": [True, None, 1.5], "q": "a \"b\" <c>"})]},
    {"content": "Plain answer, no tools.", "tool_calls": []},
]


@pytest.mark.parametrize("module", [DeepSeekV32ChatEncoding, DeepSeekV4ChatEncoding, DeepSeekV41ChatEncoding],
                         ids=lambda m: m.name)
@pytest.mark.parametrize("turn", ASSISTANT_TURNS, ids=["one_call", "two_calls", "no_calls"])
@pytest.mark.parametrize("token_step", [1, 7])
def test_render_parse_round_trip(module, turn, token_step):
    tokenizer = FakeTokenizer()
    encoding = module(tokenizer, enable_tools=True)
    serving = KsanaOpenAIServingChatV2(
        SimpleNamespace(tokenizer=tokenizer, model=FakeModel([[]]),
                        engine_args=SimpleNamespace(trust_remote_code=True, model_type=None, max_token_len=1 << 20)),
        OpenAIConfig(reasoning_parser=encoding.reasoning_parser_name, tool_call_parser=encoding.tool_parser_name,
                     enable_auto_tool_choice=True, openai_impl="v2"), encoding)
    assistant = {"role": "assistant", "content": turn["content"], "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        for i, (name, args) in enumerate(turn["tool_calls"])]}
    user = {"role": "user", "content": "q"}
    request = ChatCompletionRequest.model_validate(
        {"messages": [user], "tools": [WEATHER_TOOL, {"type": "function", "function": {"name": "get_time"}}]})
    prompt = asyncio.run(serving.render(request))[1]["prompt_token_ids"]
    full = asyncio.run(serving.render(
        request.model_copy(update={"messages": [user, assistant]})))[1]["prompt_token_ids"]
    assert full[:len(prompt)] == prompt
    parser = encoding.create_output_parser(request, False, False)
    completion = full[len(prompt):]
    result = fold_events(feed_ids(parser, tokenizer, completion, [token_step] * len(completion)))
    assert result["content"] == turn["content"]
    assert [(name, json.loads(args), complete) for name, args, complete in result["calls"]] == [
        (name, args, True) for name, args in turn["tool_calls"]]
