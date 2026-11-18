# Copyright 2026 Tencent Inc.  All rights reserved.
"""v2 sends the engine the same request as v1: prompt, multimodal hand-off, grammar and sampling config.

Real tokenizers are opt-in, as in test_render.py: ``KSANA_V2_MODEL_DIRS='[["/path/to/model", "deepseek_v41",
"deepseek_v41"], ...]'`` (only DeepSeek DSML entries are used here).
"""

import asyncio
import copy
import json
import os
from types import SimpleNamespace

import pytest
from openaiapi.encodings import ChatEncodingManager
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.serving_chat import KsanaOpenAIServingChat
from openaiapi.serving_chat_v2 import KsanaOpenAIServingChatV2

from .utils import WEATHER_TOOL, FakeTokenizer

DSML = {"deepseek_v32": "deepseek_v3", "deepseek_v4": "deepseek_v4", "deepseek_v41": "deepseek_v41"}
NAMED = {"type": "function", "function": {"name": "get_weather"}}
THINK = {"chat_template_kwargs": {"thinking": True}}
HISTORY = [{"role": "user", "content": "weather?"},
           {"role": "assistant", "content": None, "tool_calls": [{"id": "functions.get_weather:0", "type": "function",
                                                                  "function": {"name": "get_weather",
                                                                               "arguments": '{ "city" : "北京" }'}}]},
           {"role": "tool", "tool_call_id": "functions.get_weather:0",
            "content": [{"type": "text", "text": "sunny"}, {"type": "text", "text": "warm"}]}]
IMAGE = {"role": "user", "content": [{"type": "text", "text": "describe"},
                                     {"type": "image_url", "image_url": {"url": "file:///image.png"}}]}
USER = [{"role": "user", "content": "Weather in Paris?"}]
TOOLS = {"tools": [WEATHER_TOOL]}
DSML_REQUESTS = {
    "plain": {"messages": USER},
    "thinking": {"messages": USER, **THINK, "reasoning_effort": "high"},
    "auto": {"messages": USER, **TOOLS},
    "auto_thinking": {"messages": USER, **TOOLS, **THINK},
    "none": {"messages": USER, **TOOLS, "tool_choice": "none"},
    "required": {"messages": USER, **TOOLS, "tool_choice": "required"},
    "named_thinking": {"messages": USER, **TOOLS, "tool_choice": NAMED, **THINK},
    "not_parallel": {"messages": USER, **TOOLS, "parallel_tool_calls": False},
    "json_object": {"messages": USER, "response_format": {"type": "json_object"}},
    "auto_json_object": {"messages": USER, **TOOLS, "response_format": {"type": "json_object"}},
    "history": {"messages": HISTORY, **TOOLS, **THINK},
    "sampling": {"messages": USER, "max_tokens": 7, "n": 2, "logprobs": True, "top_logprobs": 2, "stop": ["x"],
                 "temperature": 0.3, "top_p": 0.9, "seed": 1, "stream": True},
}
REAL_MODELS = [entry for entry in json.loads(os.environ.get("KSANA_V2_MODEL_DIRS") or "[]") if entry[2] in DSML]
DSML_ENGINE_ARGS = SimpleNamespace(trust_remote_code=True, model_type=None, max_token_len=1 << 20)


async def accept_model(request):
    del request


def capture(received):
    async def generate(request_dict, **_):
        received.append(request_dict)
        raise ValueError("captured")   # both implementations turn it into an error response
    return generate


def engine_requests(tokenizer, engine_args, data, *, reasoning_parser=None, tool_call_parser=None,
                    chat_encoding="auto", plugin=False, **serving_kwargs):
    """The request dict v1 and v2 each pass to ``model.generate`` for the same API request."""
    config = OpenAIConfig(reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser,
                          enable_auto_tool_choice=bool(tool_call_parser))
    results = []
    for impl in ("v1", "v2"):
        received = []
        model = SimpleNamespace(generate=capture(received),
                                _ksana_plugin=SimpleNamespace(_ksana_plugin=[object()] if plugin else None))
        server = SimpleNamespace(tokenizer=tokenizer, engine_args=engine_args, model=model)
        if impl == "v1":
            serving = KsanaOpenAIServingChat(server, config, **serving_kwargs)
        else:
            encoding = ChatEncodingManager.create(tokenizer, engine_args, chat_encoding=chat_encoding,
                                                  reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser,
                                                  enable_auto_tool_choice=config.enable_auto_tool_choice)
            serving = KsanaOpenAIServingChatV2(server, config, encoding, **serving_kwargs)
        serving._check_model = accept_model   # pylint: disable=protected-access
        asyncio.run(serving.create_chat_completion(
            ChatCompletionRequest.model_validate({"model": "m", **copy.deepcopy(data)})))
        assert len(received) == 1, f"{impl} did not reach the engine"
        results.append(received[0])
    return results


def assert_same(v1, v2):
    assert set(v1) == set(v2)
    for key in v1:
        assert v1[key] == v2[key], key


@pytest.mark.parametrize("name", DSML_REQUESTS)
@pytest.mark.parametrize("tool_call_parser", DSML)
def test_dsml_engine_request_matches_v1(tool_call_parser, name):
    assert_same(*engine_requests(FakeTokenizer(), DSML_ENGINE_ARGS, DSML_REQUESTS[name],
                                 reasoning_parser=DSML[tool_call_parser], tool_call_parser=tool_call_parser))


@pytest.mark.skipif(not REAL_MODELS, reason="set KSANA_V2_MODEL_DIRS for real tokenizers")
@pytest.mark.parametrize("model", REAL_MODELS or [None], ids=[os.path.basename(m[0]) for m in REAL_MODELS] or None)
def test_real_tokenizer_dsml_engine_request_matches_v1(model):
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
    path, reasoning_parser, tool_call_parser = model
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    for data in DSML_REQUESTS.values():
        assert_same(*engine_requests(tokenizer, DSML_ENGINE_ARGS, data, reasoning_parser=reasoning_parser,
                                     tool_call_parser=tool_call_parser))


@pytest.mark.parametrize("model_type", ["kimi_k25", "qwen2_vl"])
def test_multimodal_plugin_receives_v1_conversation(model_type):
    """Kimi K2.5 normalizes text and tool history before its plugin renders; v2 must hand over the same messages."""
    engine_args = SimpleNamespace(trust_remote_code=True, model_type=model_type, max_token_len=128)
    # Other plugins get the request messages as they are; pydantic keeps their tool_calls as one-shot iterators,
    # which never compare equal across two requests, so that case uses a history without tool calls.
    history = HISTORY if model_type == "kimi_k25" else [USER[0], {"role": "assistant", "content": "Sunny."}]
    data = {"messages": history + [IMAGE], **TOOLS, "tool_choice": "none"}
    v1, v2 = engine_requests(FakeTokenizer(), engine_args, data,
                             chat_encoding="plain", plugin=True, chat_template="t",
                             chat_template_content_format="string")
    assert_same(v1, v2)
    if model_type == "kimi_k25":
        assert v2["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"city": "北京"}
        assert v2["messages"][2]["content"] == "sunny\nwarm"
    else:
        assert v2["messages"] == data["messages"]
