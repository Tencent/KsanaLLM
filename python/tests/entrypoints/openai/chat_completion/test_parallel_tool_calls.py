# Copyright 2026 Tencent Inc.  All rights reserved.

"""通过真实 Serving 出口验证每个 choice 独立限制工具调用。"""

import copy
import json
import pytest

from openaiapi.function_call.base_format_detector import BaseFormatDetector
from openaiapi.function_call.core_types import StreamingParseResult, ToolCallItem
from openaiapi.openai_protocol import DeltaMessage, DeltaToolCall, DeltaFunctionCall
from openaiapi.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    StreamingParseResult as ReasoningParseResult,
)
from . import kimi_k3_utils as kimi
from .utils import cleanup_test_parser_registries  # noqa: F401  # pylint: disable=unused-import
from .utils import (
    full_response,
    make_request,
    make_serving,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("step", [1, 17, 10000])
@pytest.mark.parametrize("parallel", [False, True, None])
@pytest.mark.parametrize("different", [False, True])
async def test_full_stream_limit_and_choice_isolation(thinking, step, parallel, different):
    serving = kimi._make_serving()
    serving._uses_model_structural_tag = lambda _req: False
    tools = copy.deepcopy(kimi.TOOLS)
    tools[0]["function"]["strict"] = False
    tools.append(copy.deepcopy(tools[0]))
    tools[1]["function"]["name"] = "other"
    request = kimi.request(
        tools=tools,
        tool_choice="auto",
        parallel_tool_calls=parallel,
        n=2,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        chat_template_kwargs={"thinking": thinking},
    )
    t = serving.tokenizer

    def make_output(base):
        ids = kimi._ordinary("reason") + kimi._tag("close", "think", t) if thinking else []
        ids += kimi._tag("open", "response", t) + kimi._ordinary("answer") + kimi._tag("close", "response", t)
        ids += kimi._tag("open", "tools", t)
        for index, (name, val) in enumerate((("calc", base), ("other" if different else "calc", base + 1)), 1):
            ids += kimi._tag("open", f'call tool="{name}" index="{index}"', t)
            ids += kimi._tag("open", 'argument key="x" type="number"', t)
            ids += kimi._ordinary(str(val)) + kimi._tag("close", "argument", t) + kimi._tag("close", "call", t)
        return ids + kimi._tag("close", "tools", t) + kimi._tag("close", "message", t) + t.encode(kimi.END_OF_MSG_TOKEN)

    choices = [make_output(1), make_output(3)]
    expected_count = 1 if parallel is False else 2
    response = await kimi.full(serving, request, choices)
    assert len(response.choices) == 2
    for i, choice in enumerate(response.choices):
        semantics = kimi._message_semantics(choice.message, choice.finish_reason)
        assert semantics["reasoning"] == ("reason" if thinking else "")
        assert semantics["content"] == "answer"
        assert len(semantics["tools"]) == expected_count
        assert semantics["tools"][0] == {"id": "calc:0", "name": "calc", "arguments": {"x": 1 + i * 2}}
        assert semantics["finish_reason"] == "tool_calls"

    request.stream = True
    maxlen = max(len(choices[0]), len(choices[1]))
    actual = await kimi.stream(
        serving,
        request,
        [[choices[0][:e], choices[1][:e]] for e in range(step, maxlen + step, step)],
    )
    for i, semantics in actual.items():
        assert len(semantics["tools"]) == expected_count
        assert semantics["reasoning"] == ("reason" if thinking else "")
        assert semantics["content"] == "answer"
        assert semantics["tools"][0] == {"id": "calc:0", "name": "calc", "arguments": {"x": 1 + i * 2}}
        assert semantics["finish_reason"] == "tool_calls"


class EndStageToolParser(BaseFormatDetector):
    def __init__(self):
        super().__init__()
        self._emitted = False

    def has_tool_call(self, text: str) -> bool:
        del text
        return True

    def detect_and_parse(self, text: str, tools) -> StreamingParseResult:
        del text
        return self.finish(tools)

    def structure_info(self):
        return lambda _name: None

    def parse_streaming_increment(self, new_text, tools):
        del new_text, tools
        if self._emitted:
            return StreamingParseResult()
        self._emitted = True
        return StreamingParseResult(
            normal_text="body",
            calls=[
                ToolCallItem(tool_index=i, name=name, parameters="{")
                for i, name in enumerate(("calc", "other"))
            ],
        )

    def finish(self, tools):
        del tools
        calls = (
            []
            if self._emitted
            else [
                ToolCallItem(tool_index=i, name=name, parameters="{")
                for i, name in enumerate(("calc", "other"))
            ]
        )
        calls.extend(
            ToolCallItem(tool_index=i, parameters='"x":1}') for i in (0, 1)
        )
        normal = "" if self._emitted else "body"
        self._emitted = True
        return StreamingParseResult(normal_text=normal, calls=calls)


class PendingReasoningParser(BaseReasoningFormatDetector):
    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False, **_kwargs):
        super().__init__(
            think_start_token="<reason>",
            think_end_token="</reason>",
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
        )
        self._emitted = False

    def detect_and_parse(self, text):
        del text
        return ReasoningParseResult(reasoning_text="reason", normal_text="pending")

    def parse_streaming_increment(self, new_text):
        del new_text
        if self._emitted:
            return ReasoningParseResult()
        self._emitted = True
        return ReasoningParseResult(reasoning_text="reason", normal_text="pending")


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning", [None, PendingReasoningParser])
@pytest.mark.parametrize("parallel", [False, True])
async def test_pending_and_flush_keep_first_call_and_usage(reasoning, parallel):
    serving = make_serving(tool_parser=EndStageToolParser, reasoning_parser=reasoning)
    request = make_request(tools=kimi.TOOLS, tool_choice="auto", parallel_tool_calls=parallel,
                           n=2, stream=True, stream_options={"include_usage": True})
    chunks = await kimi.stream_chunks(serving, request, [[[ord("a")], [ord("b")]]])
    assert chunks[-1].strip() == "data: [DONE]"
    actual = kimi._stream_semantics(chunks, 2)
    for semantics in actual.values():
        assert len(semantics["tools"]) == (1 if parallel is False else 2)
        assert semantics["content"] == "body"
        assert semantics["tools"][0]["name"] == "calc"
        assert semantics["tools"][0]["arguments"] == {"x": 1}
        assert semantics["tools"][0]["id"]
        assert semantics["reasoning"] == ("reason" if reasoning else "")
    payloads = [json.loads(c[6:]) for c in chunks if c.startswith("data: {")]
    assert payloads[-1]["usage"]["completion_tokens"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_legacy_required_and_named_multiple_choices(parallel):
    serving = make_serving()
    tools = kimi.TOOLS
    request = make_request(tools=tools, tool_choice="required", parallel_tool_calls=parallel, n=2)
    text = '[{"name":"calc","parameters":{"x":1}},{"name":"calc","parameters":{"x":2}}]'
    response = await full_response(serving, text, request)
    assert len(response.choices[0].message.tool_calls) == (1 if parallel is False else 2)
    request.tool_choice = make_request(
        tools=tools, tool_choice={"type": "function", "function": {"name": "calc"}}).tool_choice
    request.stream = True
    actual = await kimi.stream(serving, request, [[[ord(c) for c in '{"x":1}'], [ord(c) for c in '{"x":2}']]])
    for i, semantics in actual.items():
        assert len(semantics["tools"]) == 1
        assert semantics["tools"][0]["arguments"] == {"x": i + 1}


class FlushReasoningParser(BaseReasoningFormatDetector):
    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False, **_kwargs):
        super().__init__(
            think_start_token="<reason>",
            think_end_token="</reason>",
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
        )
        self._emitted = False

    def detect_and_parse(self, text):
        del text
        return ReasoningParseResult(reasoning_text="reason", normal_text="flushed")

    def parse_streaming_increment(self, new_text):
        del new_text
        if self._emitted:
            return ReasoningParseResult()
        self._emitted = True
        return ReasoningParseResult(reasoning_text="reason")

    def finish(self):
        return ReasoningParseResult(normal_text="flushed")


@pytest.mark.asyncio
async def test_reasoning_flush_uses_same_output_limit():
    serving = make_serving(tool_parser=EndStageToolParser, reasoning_parser=FlushReasoningParser)
    request = make_request(tools=kimi.TOOLS, tool_choice="auto", parallel_tool_calls=False, n=2)
    for semantics in (await kimi.stream(serving, request, [[[ord("a")], [ord("b")]]])).values():
        assert len(semantics["tools"]) == 1
        assert semantics["tools"][0]["name"] == "calc"
        assert semantics["tools"][0]["arguments"] == {"x": 1}
        assert semantics["tools"][0]["id"]
        assert semantics["reasoning"] == "reason"
        assert semantics["content"] == "body"


@pytest.mark.asyncio
@pytest.mark.parametrize("parser", ["deepseekv4", "deepseekv41"])
@pytest.mark.parametrize("parallel", [False, True, None])
@pytest.mark.parametrize("step", [1, 10000])
async def test_dsml_full_stream_preserves_ids_and_arguments(parser, parallel, step):
    serving = make_serving(tool_parser=parser)
    request = make_request(tools=kimi.TOOLS, tool_choice="auto", parallel_tool_calls=parallel, n=2)
    outer, invoke, parameter = ((" calls", " invoke", " parameter") if parser == "deepseekv41"
                                else ("tool_calls", "invoke", "parameter"))
    tokenizer = serving.tokenizer
    text = "answer" + f'<｜DSML｜{outer}>\n'
    for value in (1, 2):
        text += (f'<｜DSML｜{invoke} name="calc">\n'
                 f'<｜DSML｜{parameter} name="x" string="false">{value}</｜DSML｜{parameter}>\n'
                 f'</｜DSML｜{invoke}>\n')
    text += f'</｜DSML｜{outer}>'
    ids = tokenizer.encode(text)
    response = await kimi.full(serving, request, [ids, ids])
    expected = [kimi._message_semantics(c.message, c.finish_reason) for c in response.choices]
    request.stream = True
    actual = await kimi.stream(serving, request, [[ids[:end], ids[:end]]
                                                  for end in range(step, len(ids) + step, step)])
    for i, semantics in actual.items():
        assert expected[i]["content"] == "answer"
        assert semantics["content"].rstrip("\n") == expected[i]["content"]
        assert len(semantics["tools"]) == (1 if parallel is False else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_named_tool_keeps_non_first_in_dict_limit_and_stream(parallel):
    serving = make_serving()
    tools = copy.deepcopy(kimi.TOOLS)
    tools.append({"type": "function", "function": {
        "name": "other", "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}}})
    request = make_request(tools=tools, tool_choice={"type": "function", "function": {"name": "other"}},
                           parallel_tool_calls=parallel, n=2)
    response = await full_response(serving, '{"x":1}', request)
    assert len(response.choices[0].message.tool_calls) == 1
    assert response.choices[0].message.tool_calls[0].function.name == "other"


def test_generate_stream_chunk_applies_limit_to_direct_delta_message():
    """Verify DeltaMessage limits work inside _generate_stream_chunk."""
    serving = make_serving()
    delta = DeltaMessage(reasoning_content="reason", content="answer", tool_calls=[
        DeltaToolCall(index=i, function=DeltaFunctionCall(name=name, arguments="{}"))
        for i, name in enumerate(("calc", "other"))])
    chunk = serving._generate_stream_chunk("test", "test", serving.tokenizer,
                                                 delta_message=delta, parallel_tool_calls=False, logprobs=[[]],
                                                 current_output_token=[], num_output_top_logprobs=0)
    payload = json.loads(chunk[6:])
    result = payload["choices"][0]["delta"]
    assert [call["index"] for call in result["tool_calls"]] == [0]
    assert result["reasoning_content"] == "reason"
    assert result["content"] == "answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("step", [1, 17, 10000])
async def test_k3_native_body_and_tools_match_grammar_and_serving(thinking, parallel, step):
    """同一份带通道标签的正文与工具输出应通过生成掩码并保持完整的响应内容。"""
    import xgrammar as xgr
    from openaiapi.request_converter import RequestConverter

    serving = kimi._make_serving()
    text = "reason<|close|>think<|sep|>" if thinking else ""
    text += '<|open|>response<|sep|>{"answer":1}<|close|>response<|sep|><|open|>tools<|sep|>'
    values = [1, 2] if parallel else [1]
    for index, value in enumerate(values, 1):
        text += serving.tokenizer.decode(kimi.call_tokens(serving.tokenizer, index=index, value=str(value)))
    text += "<|close|>tools<|sep|>"
    request = kimi.request(
        tools=kimi.TOOLS,
        parallel_tool_calls=parallel,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        chat_template_kwargs={"thinking": thinking},
    )
    config = RequestConverter(serving.config, serving.tokenizer).convert_chat_completion(request)["sampling_config"]
    token_ids = serving.tokenizer.encode(text)
    assert "structural_tag" in config
    if hasattr(xgr, "StructuralTag"):
        matcher = xgr.GrammarMatcher(xgr.Grammar.from_structural_tag(json.loads(config["structural_tag"])))
        assert matcher.accept_string(text)

    response = await kimi.full(serving, request, [token_ids])
    full = kimi._message_semantics(response.choices[0].message, response.choices[0].finish_reason)
    request.stream = True
    snapshots = [[token_ids[:end]] for end in range(step, len(token_ids) + step, step)]
    streamed = await kimi.stream(serving, request, snapshots)
    for semantics in (full, streamed[0]):
        assert semantics["content"] == '{"answer":1}'
        assert semantics["reasoning"] == ("reason" if thinking else "")
        assert [call["arguments"] for call in semantics["tools"]] == [{"x": value} for value in values]
        assert [call["name"] for call in semantics["tools"]] == ["calc"] * len(values)
        assert semantics["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("strict,parallel", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("step", [1, 17, 10000])
async def test_k3_json_response_format_keeps_full_and_streaming_body(strict, parallel, step):
    """JSON 正文优先时，非流式及分段流式均保留正文，不产生工具调用。"""
    from openaiapi.request_converter import RequestConverter

    serving = kimi._make_serving()
    tools = copy.deepcopy(kimi.TOOLS)
    tools[0]["function"]["strict"] = strict
    request = kimi.request(
        tools=tools,
        parallel_tool_calls=parallel,
        response_format={"type": "json_object"},
        chat_template_kwargs={"thinking": False},
    )
    config = RequestConverter(serving.config, serving.tokenizer).convert_chat_completion(request)["sampling_config"]
    assert "json_schema" in config and "structural_tag" not in config
    assert not serving._uses_model_structural_tag(request)
    text = '{"answer":1}'
    token_ids = serving.tokenizer.encode(text)
    response = await kimi.full(serving, request, [token_ids])
    full = kimi._message_semantics(response.choices[0].message, response.choices[0].finish_reason)
    request.stream = True
    snapshots = [[token_ids[:end]] for end in range(step, len(token_ids) + step, step)]
    streamed = await kimi.stream(serving, request, snapshots)
    for semantics in (full, streamed[0]):
        assert semantics["content"] == text
        assert semantics["reasoning"] == ""
        assert semantics["tools"] == []
        assert semantics["finish_reason"] == "stop"



def test_deepseek_recipe_parse_stream_delta_drops_secondary_calls_when_parallel_disabled():
    """Route 1 parse_stream_delta 在 parallel_tool_calls=False 时截断 index > 0 工具块。"""
    from types import SimpleNamespace
    from openaiapi.chat_encoding.serving_deepseek_recipe import DeepSeekRecipeChatEncodingAdapter

    adapter = DeepSeekRecipeChatEncodingAdapter.__new__(DeepSeekRecipeChatEncodingAdapter)
    pieces = [
        SimpleNamespace(index=0, name="calc", arguments='{"x":1}'),
        SimpleNamespace(index=1, name="other", arguments='{"x":2}'),
    ]

    class FakeParser:
        num_consumed_tokens = 0

        def feed(self, _ids):
            return SimpleNamespace(reasoning="", content="", tool_calls=list(pieces))

    adapter_req = make_request(tools=kimi.TOOLS, tool_choice="auto", parallel_tool_calls=False)
    delta_msg, has_tools = adapter.parse_stream_delta(
        FakeParser(), [1], request=adapter_req, finish_reason=None
    )
    assert has_tools is True
    assert delta_msg is not None
    assert len(delta_msg.tool_calls) == 1
    assert delta_msg.tool_calls[0].index == 0
    assert delta_msg.tool_calls[0].function.name == "calc"

    class OnlySecondParser:
        num_consumed_tokens = 0

        def feed(self, _ids):
            return SimpleNamespace(reasoning="", content="", tool_calls=[pieces[1]])

    dropped_msg, has_tools2 = adapter.parse_stream_delta(
        OnlySecondParser(), [2], request=adapter_req, finish_reason=None
    )
    assert dropped_msg is None
    assert has_tools2 is False
