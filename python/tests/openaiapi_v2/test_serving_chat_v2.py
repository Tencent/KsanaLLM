# Copyright 2026 Tencent Inc.  All rights reserved.
"""Service-level tests of KsanaOpenAIServingChatV2 with a fake engine."""

import asyncio
import json

import pytest
from openaiapi.openai_protocol import ChatCompletionResponse

from .utils import (WEATHER_TOOL, FakeModel, FakeTokenizer, Status, fake_render, make_request, make_serving,
                    reduce_response, reduce_sse, without_ids)

TOKENIZER = FakeTokenizer()
DSV41 = dict(reasoning_parser="deepseek_v41", tool_call_parser="deepseek_v41")
CALL = ('\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')
NAMED = {"type": "function", "function": {"name": "get_weather"}}
QWEN3 = dict(reasoning_parser="qwen3", tool_call_parser="hermes")
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def ids(text):
    return TOKENIZER.encode(text)


async def stream_chunks(serving, request):
    result = await serving.create_chat_completion(request)
    assert not isinstance(result, ChatCompletionResponse), result
    return [chunk async for chunk in result]


def run(texts, request_kwargs, *, reasons=("stop",), step=1, parsers=None, logprobs=None):
    """Return (stream chunks, stream result, full result) for the same engine output (DeepSeek V4.1 by default)."""
    parsers = parsers or DSV41
    model = FakeModel([ids(text) for text in texts], reasons, step=step, logprobs=logprobs)
    serving = make_serving(TOKENIZER, model, **parsers)
    if parsers["tool_call_parser"] != "deepseek_v41":   # HF templates need a real tokenizer; see test_render.py
        serving.render = fake_render
    chunks = asyncio.run(stream_chunks(serving, make_request(stream=True, **request_kwargs)))
    full_kwargs = {key: value for key, value in request_kwargs.items() if key != "stream_options"}
    full = asyncio.run(serving.create_chat_completion(make_request(stream=False, **full_kwargs)))
    assert isinstance(full, ChatCompletionResponse), full
    return chunks, reduce_sse(chunks), reduce_response(full)


SCENARIOS = {
    "content": (["Hello there"], {}, ("stop",)),
    "reasoning_and_call": (["why</think>Sure." + CALL], {"tools": [WEATHER_TOOL],
                                                         "chat_template_kwargs": {"thinking": True}}, ("stop",)),
    "missing_think_end": (["why" + CALL], {"tools": [WEATHER_TOOL], "chat_template_kwargs": {"thinking": True}},
                          ("stop",)),
    "truncated_call": ([CALL[:CALL.index("Paris") + 2]], {"tools": [WEATHER_TOOL]}, ("length",)),
    "tool_choice_none": (["x" + CALL], {"tools": [WEATHER_TOOL], "tool_choice": "none"}, ("stop",)),
    # Guided JSON needs a model without a native tool grammar (DeepSeek has one when XGrammar is available).
    "named": (['{"city": "Paris"}'], {"tools": [WEATHER_TOOL], "tool_choice": NAMED, **NO_THINK}, ("stop",), QWEN3),
    "named_thinking": (['<think>r</think>{"city": "Paris"}'], {"tools": [WEATHER_TOOL], "tool_choice": NAMED},
                       ("stop",), QWEN3),
    "required": (['[{"name": "get_weather", "parameters": {"city": "Paris"}}]'],
                 {"tools": [WEATHER_TOOL], "tool_choice": "required", **NO_THINK}, ("stop",), QWEN3),
    "required_truncated": (['[{"name": "get_weather", "parameters": {"ci'],
                           {"tools": [WEATHER_TOOL], "tool_choice": "required", **NO_THINK}, ("length",), QWEN3),
    "empty": ([""], {}, ("stop",)),
    "two_choices": (["a</think>b", "c" + CALL], {"tools": [WEATHER_TOOL], "n": 2, "num_beams": 2,
                                                 "chat_template_kwargs": {"thinking": True}}, ("stop", "length")),
}


@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("name", SCENARIOS)
def test_stream_and_full_agree(name, step):
    texts, kwargs, reasons, *parsers = SCENARIOS[name]
    chunks, stream, full = run(texts, kwargs, reasons=reasons, step=step, parsers=(parsers or [DSV41])[0])
    assert without_ids(stream) == without_ids(full)
    assert chunks[0].startswith('data: {"id"') and '"role": "assistant"' in chunks[0]
    assert chunks[-1] == "data: [DONE]\n\n"
    assert len(stream) == len(texts)


EXPECTED = {
    "content": ("", "Hello there", [], "stop"),
    "reasoning_and_call": ("why", "Sure.", [("get_weather", '{"city": "Paris"}')], "tool_calls"),
    "missing_think_end": ("why", "", [("get_weather", '{"city": "Paris"}')], "tool_calls"),
    "truncated_call": ("", "", [("get_weather", '{"city": "Pa')], "length"),
    "tool_choice_none": ("", "x" + CALL, [], "stop"),
    "named": ("", "", [("get_weather", '{"city": "Paris"}')], "tool_calls"),
    "named_thinking": ("r", "", [("get_weather", '{"city": "Paris"}')], "tool_calls"),
    "required": ("", "", [("get_weather", '{"city": "Paris"}')], "tool_calls"),
    "required_truncated": ("", "", [("get_weather", '{"ci')], "length"),
    "empty": ("", "", [], "stop"),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_choice_semantics(name):
    texts, kwargs, reasons, *parsers = SCENARIOS[name]
    _, stream, _ = run(texts, kwargs, reasons=reasons, parsers=(parsers or [DSV41])[0])
    choice = stream[0]
    calls = [(call["name"], call["arguments"]) for call in choice["calls"].values()]
    assert (choice["reasoning"], choice["content"], calls, choice["finish_reason"]) == EXPECTED[name]
    assert all(call["id"] for call in choice["calls"].values())


def test_multiple_choices_keep_their_own_state():
    texts, kwargs, reasons = SCENARIOS["two_choices"][:3]
    _, stream, _ = run(texts, kwargs, reasons=reasons)
    assert (stream[0]["reasoning"], stream[0]["content"], stream[0]["finish_reason"]) == ("a", "b", "stop")
    assert stream[1]["finish_reason"] == "length"          # engine reason kept even with a complete call
    assert [c["name"] for c in stream[1]["calls"].values()] == ["get_weather"]


def test_parallel_tool_calls_false_keeps_first_call():
    two = CALL.replace("</｜DSML｜ calls>", '<｜DSML｜ invoke name="get_time">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    _, stream, full = run([two], {"tools": [WEATHER_TOOL], "parallel_tool_calls": False})
    assert [c["name"] for c in stream[0]["calls"].values()] == ["get_weather"]
    assert without_ids(stream) == without_ids(full)


def test_usage_counts_the_engine_input_tokens():
    """A multimodal plugin expands images inside the engine; usage counts the prompt the engine ran, as v1."""
    model = FakeModel([ids("Hi")])
    serving = make_serving(TOKENIZER, model, **DSV41)
    generate = model.generate

    async def expanded(request_dict, **kwargs):
        status, output, timing = await generate(request_dict, **kwargs)
        output.input_tokens = list(range(202))
        return status, output, timing
    model.generate = expanded
    full = asyncio.run(serving.create_chat_completion(make_request(stream=False)))
    assert (full.usage.prompt_tokens, full.usage.total_tokens) == (202, 202 + len(ids("Hi")))


def test_usage_and_sse_order():
    chunks, _, _ = run(["Hi" + CALL], {"tools": [WEATHER_TOOL], "stream_options": {"include_usage": True}})
    payloads = [json.loads(chunk[6:]) for chunk in chunks[:-1]]
    assert payloads[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert all(p["choices"][0]["finish_reason"] is None for p in payloads[:-1])
    assert payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"
    usage = payloads[-1]["usage"]
    assert usage["completion_tokens"] == len(ids("Hi" + CALL)) and usage["prompt_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert "usage" not in payloads[-2]


def test_logprobs_follow_tokens_held_by_the_parser():
    text = "Hi" + CALL
    logprobs = [[[(token, -float(i))] for i, token in enumerate(ids(text))]]
    _, stream, full = run([text], {"tools": [WEATHER_TOOL], "logprobs": True, "top_logprobs": 1},
                          logprobs=logprobs)
    expected = [-float(i) for i in range(len(ids(text)))]
    assert stream[0]["logprobs"] == expected      # none lost while markers were held
    assert full[0]["logprobs"] == expected


def test_client_disconnect_aborts_engine_without_finish():
    model = FakeModel([ids("a long answer")], ("stop",))
    serving = make_serving(TOKENIZER, model, **DSV41)

    async def scenario():
        generator = await serving.create_chat_completion(make_request(stream=True))
        first = [await generator.__anext__(), await generator.__anext__()]
        await generator.aclose()
        return first
    first = asyncio.run(scenario())
    assert model.iterators[0].aborted
    assert all('"finish_reason": null' in chunk for chunk in first)


def test_engine_error_mid_stream():
    model = FakeModel([ids("abc")], ("stop",), error_at=2)
    serving = make_serving(TOKENIZER, model, **DSV41)
    chunks = asyncio.run(stream_chunks(serving, make_request(stream=True)))
    assert "engine boom" in chunks[-1] and "[DONE]" not in "".join(chunks)
    assert model.iterators[0].aborted


def test_generate_failure_is_500():
    model = FakeModel([ids("abc")], status=Status(False, "no capacity"))
    response = asyncio.run(make_serving(TOKENIZER, model, **DSV41).create_chat_completion(make_request()))
    assert response.status_code == 500


def test_auto_tool_choice_requires_a_tool_parser():
    serving = make_serving(TOKENIZER, FakeModel([[]]), enable_auto_tool_choice=False, **DSV41)
    response = asyncio.run(serving.create_chat_completion(make_request(tools=[WEATHER_TOOL])))
    assert response.status_code == 400


def test_engine_request_carries_thinking_and_prompt():
    model = FakeModel([ids("x")])
    serving = make_serving(TOKENIZER, model, **DSV41)
    asyncio.run(serving.create_chat_completion(make_request(chat_template_kwargs={"thinking": True},
                                                            max_tokens=5)))
    request = model.requests[0]
    assert request["sampling_config"]["enable_thinking"] is True
    assert request["sampling_config"]["max_new_tokens"] == 5
    assert TOKENIZER.decode(request["input_tokens"]).endswith("<think>")
    assert "messages" not in request


@pytest.mark.parametrize("impl", ["v1", "v2"])
def test_adapter_selects_implementation(impl):
    from types import SimpleNamespace
    from openaiapi.openai_adapter import OpenAIAdapter, OpenAIConfig
    from openaiapi.serving_chat import KsanaOpenAIServingChat
    from openaiapi.serving_chat_v2 import KsanaOpenAIServingChatV2
    server = SimpleNamespace(tokenizer=TOKENIZER, model=FakeModel([[]]),
                             engine_args=SimpleNamespace(trust_remote_code=True, model_type=None, max_token_len=64))
    adapter = OpenAIAdapter(server, OpenAIConfig(openai_impl=impl, **DSV41))
    expected = KsanaOpenAIServingChatV2 if impl == "v2" else KsanaOpenAIServingChat
    assert type(adapter.chat_serving) is expected
    if impl == "v2":
        assert adapter.chat_serving.encoding.name == "deepseek_v41"
        assert adapter.chat_serving.encoding.get_engine_think_end_token_ids() == [TOKENIZER.get_vocab()["</think>"]]


HERMES_CALL = '\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'


def test_qwen3_hermes_uses_the_native_parser():
    from openaiapi.output_parsers import HermesOutputParser, OutputParser
    serving = make_serving(TOKENIZER, FakeModel([[]]), **QWEN3)
    request = make_request(tools=[WEATHER_TOOL])
    assert type(serving.encoding.create_output_parser(request, True, False)) is HermesOutputParser
    named = make_request(tools=[WEATHER_TOOL], tool_choice=NAMED)
    parser = serving.encoding.create_output_parser(named, True, False)
    assert type(parser) is OutputParser and type(parser.reasoning) is HermesOutputParser


@pytest.mark.parametrize("step", [1, 3])
def test_qwen3_hermes_parallel_calls(step):
    text = "<think>why</think>\n\nSure." + HERMES_CALL + HERMES_CALL.replace("Paris", "Rome")
    _, stream, full = run([text], {"tools": [WEATHER_TOOL]}, step=step, parsers=QWEN3)
    assert without_ids(stream) == without_ids(full)
    choice = stream[0]
    assert (choice["reasoning"], choice["content"], choice["finish_reason"]) == ("why", "\n\nSure.", "tool_calls")
    assert [json.loads(c["arguments"]) for c in choice["calls"].values()] == [{"city": "Paris"}, {"city": "Rome"}]


def test_qwen3_hermes_named_with_thinking():
    _, stream, _ = run(['<think>r</think>\n\n{"city": "Paris"}'], {"tools": [WEATHER_TOOL], "tool_choice": NAMED},
                       parsers=QWEN3)
    calls = [(c["name"], json.loads(c["arguments"])) for c in stream[0]["calls"].values()]
    assert (stream[0]["reasoning"], calls) == ("r", [("get_weather", {"city": "Paris"})])


def test_empty_messages_is_400():
    serving = make_serving(TOKENIZER, FakeModel([[]]), **DSV41)
    response = asyncio.run(serving.create_chat_completion(make_request(messages=[])))
    assert response.status_code == 400 and b"Messages cannot be empty" in response.body


def test_debug_mode_logs_the_prompt(caplog):
    serving = make_serving(TOKENIZER, FakeModel([ids("x")]), **DSV41)
    with caplog.at_level("INFO", logger="openaiapi.serving_chat_v2"):
        asyncio.run(serving.create_chat_completion(make_request(debug_mode=True)))
    assert "rendered prompt" in caplog.text and "Weather in Paris?" in caplog.text


@pytest.mark.parametrize("tool_choice", ["auto", "required", NAMED])
@pytest.mark.parametrize("step", [1, 7])
def test_dsml_text_parsing_follows_native_tool_grammar(tool_choice, step):
    """经服务正常入口验证原生文法策略同时应用于流式与完整响应。"""
    token_ids = [ord(char) for char in CALL]
    model = FakeModel([token_ids], ("stop",), step=step)
    serving = make_serving(TOKENIZER, model, **DSV41)
    chunks = asyncio.run(stream_chunks(serving, make_request(
        stream=True, tools=[WEATHER_TOOL], tool_choice=tool_choice)))
    full = asyncio.run(serving.create_chat_completion(make_request(
        stream=False, tools=[WEATHER_TOOL], tool_choice=tool_choice)))
    streamed = without_ids(reduce_sse(chunks))
    assert streamed == without_ids(reduce_response(full))
    choice = streamed[0]
    if tool_choice == "auto":
        assert choice["content"] == CALL
        assert choice["calls"] == {}
        assert choice["finish_reason"] == "stop"
    else:
        assert choice["content"] == ""
        assert [json.loads(call["arguments"]) for call in choice["calls"].values()] == [{"city": "Paris"}]
        assert choice["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("value,impl", [(None, "v1"), ("0", "v1"), ("", "v1"), ("v2", "v1"),
                                       ("true", "v1"), ("1", "v2")])
def test_openai_v2_environment_switch(monkeypatch, value, impl):
    """环境变量在创建配置时读取，仅值 1 启用 V2，并经过正常 adapter 入口验证。"""
    from types import SimpleNamespace
    from openaiapi.openai_adapter import OpenAIAdapter, OpenAIConfig
    from openaiapi.serving_chat import KsanaOpenAIServingChat
    from openaiapi.serving_chat_v2 import KsanaOpenAIServingChatV2

    monkeypatch.delenv("KSANA_ENABLE_OPENAI_V2", raising=False)
    assert OpenAIConfig().openai_impl == "v1"
    if value is not None:
        monkeypatch.setenv("KSANA_ENABLE_OPENAI_V2", value)
    config = OpenAIConfig(**DSV41)
    assert config.openai_impl == impl
    server = SimpleNamespace(tokenizer=TOKENIZER, model=FakeModel([[]]),
                             engine_args=SimpleNamespace(trust_remote_code=True, model_type=None, max_token_len=64))
    adapter = OpenAIAdapter(server, config)
    expected = KsanaOpenAIServingChatV2 if impl == "v2" else KsanaOpenAIServingChat
    assert type(adapter.chat_serving) is expected


def test_stream_splits_content_and_tool_calls_into_separate_chunks():
    """Single-step output containing both content and tool_calls emits content first, then tool_calls."""
    text = "why</think>Sure." + CALL
    token_ids = ids(text)
    logprobs = [[[(token, -float(i))] for i, token in enumerate(token_ids)]]
    chunks, stream, full = run(
        [text],
        {
            "tools": [WEATHER_TOOL],
            "chat_template_kwargs": {"thinking": True},
            "logprobs": True,
            "top_logprobs": 1,
        },
        step=1000,
        logprobs=logprobs,
    )
    payloads = [json.loads(chunk[6:]) for chunk in chunks[:-1]]
    deltas = [p["choices"][0]["delta"] for p in payloads]
    for delta in deltas:
        assert not (delta.get("content") and delta.get("tool_calls")), delta

    content_idx = next(i for i, d in enumerate(deltas) if d.get("content") == "Sure.")
    tool_idx = next(i for i, d in enumerate(deltas) if d.get("tool_calls"))
    assert content_idx < tool_idx
    assert payloads[content_idx]["choices"][0]["logprobs"] is not None
    assert payloads[tool_idx]["choices"][0]["logprobs"] is None
    assert without_ids(stream) == without_ids(full)
    assert stream[0]["logprobs"] == [-float(i) for i in range(len(token_ids))]
