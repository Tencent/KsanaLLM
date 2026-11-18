# Copyright 2026 Tencent Inc. All rights reserved.

"""通过真实 Serving 出口验证每个 choice 独立限制工具调用。"""

import copy
import json
import pytest

from openaiapi.openai_protocol import DeltaMessage, DeltaToolCall, DeltaFunctionCall
from openaiapi.tool_parsers import ToolParserManager
from . import kimi_k3_utils as kimi
from .utils import IMPLS, make_serving, make_request, full_response


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("step", [1, 17, 10000])
@pytest.mark.parametrize("parallel", [False, True, None])
@pytest.mark.parametrize("different", [False, True])
@pytest.mark.parametrize("impl", IMPLS)
async def test_full_stream_limit_and_choice_isolation(thinking, step, parallel, different, impl):
    serving = kimi._make_serving(impl)
    tools = copy.deepcopy(kimi.TOOLS)
    tools[0]["function"]["strict"] = False
    tools.append(copy.deepcopy(tools[0]))
    tools[1]["function"]["name"] = "other"
    request = kimi.request(tools=tools, tool_choice="auto", parallel_tool_calls=parallel,
                           n=2, skip_special_tokens=False, spaces_between_special_tokens=False,
                           chat_template_kwargs={"thinking": thinking})
    # 测试返回过滤兜底时，喂入模型违反次数约束的实际双调用协议。
    # parser 不感知生成文法，以保留它解析出多个调用的既有行为。
    if impl == "v1":
        serving.tool_parser = type("UnconstrainedK3Parser", (serving.tool_parser,), {"structural_tag_model": None})
    else:
        serving.encoding.tool_parser_cls = type("UnconstrainedK3Parser", (serving.encoding.tool_parser_cls,),
                                                {"structural_tag_model": None})
    choices = []
    for value in (1, 3):
        tokenizer = serving.tokenizer
        ids = (tokenizer.encode("reason" + '<|close|>think<|sep|>') if thinking else [])
        ids += tokenizer.encode('<|open|>response<|sep|>answer<|close|>response<|sep|><|open|>tools<|sep|>')
        ids += kimi.call_tokens(tokenizer, index=1, value=str(value))
        second = kimi.call_tokens(tokenizer, index=2, value=str(value + 1))
        if different:
            second = tokenizer.encode(tokenizer.decode(second).replace('tool="calc"', 'tool="other"'))
        ids += second + tokenizer.encode('<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>')
        choices.append(ids)
    expected_count = 1 if parallel is False else 2
    response = await kimi.full(serving, request, choices)
    assert len(response.choices) == 2
    for i, choice in enumerate(response.choices):
        semantics = kimi._message_semantics(choice.message, choice.finish_reason)
        assert semantics["reasoning"] == ("reason" if thinking else "")
        assert semantics["content"] == "answer"
        assert len(semantics["tools"]) == expected_count
        assert semantics["tools"][0]["arguments"] == {"x": 1 + i * 2}
        assert semantics["tools"][0]["id"] == "calc:0"
    snapshots = [[ids[:end] for ids in choices] for end in range(step, max(map(len, choices)) + step, step)]
    request.stream = True
    actual = await kimi.stream(serving, request, snapshots)
    for i, semantics in actual.items():
        assert semantics["reasoning"] == ("reason" if thinking else "")
        assert semantics["content"] == "answer"
        assert len(semantics["tools"]) == expected_count
        assert semantics["tools"][0] == {"id": "calc:0", "name": "calc", "arguments": {"x": 1 + i * 2}}
        assert semantics["finish_reason"] == "tool_calls"


class EndStageToolParser:
    structural_tag_model = None

    def __init__(self):
        self.prev_tool_call_arr = [1, 2]

    def extract_tool_calls_streaming(self, *args, **kwargs):
        return DeltaMessage(content="body", tool_calls=[
            DeltaToolCall(index=i, id=f"call-{i}", type="function",
                          function=DeltaFunctionCall(name=name, arguments="{"))
            for i, name in enumerate(("calc", "other"))])

    def flush_streaming(self, _text):
        return DeltaMessage(tool_calls=[DeltaToolCall(index=i,
                                                      function=DeltaFunctionCall(arguments='"x":1}')) for i in (0, 1)])


class PendingReasoningParser:
    def __init__(self):
        self._in_reasoning = True
        self._buffer = ""

    def extract_reasoning_content_streaming(self, *args):
        self._in_reasoning = False
        return DeltaMessage(reasoning_content="reason", content="pending")

    def is_reasoning_end(self, _ids):
        return True

    def extract_content_ids(self, _ids):
        return []

    def flush_streaming(self):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning", [None, PendingReasoningParser])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("impl", IMPLS)
async def test_pending_and_flush_keep_first_call_and_usage(reasoning, parallel, impl):
    serving = make_serving(tool_parser=EndStageToolParser, reasoning_parser=reasoning, impl=impl)
    request = make_request(tools=kimi.TOOLS, tool_choice="auto", parallel_tool_calls=parallel,
                           n=2, stream=True, stream_options={"include_usage": True})
    chunks = await kimi.stream_chunks(serving, request, [[[ord("a")], [ord("b")]]])
    assert chunks[-1].strip() == "data: [DONE]"
    actual = kimi._stream_semantics(chunks, 2)
    for semantics in actual.values():
        assert len(semantics["tools"]) == (1 if parallel is False else 2)
        assert semantics["content"] == "body"
        assert semantics["tools"][0] == {"id": "call-0", "name": "calc", "arguments": {"x": 1}}
        assert semantics["reasoning"] == ("reason" if reasoning else "")
    payloads = [json.loads(c[6:]) for c in chunks if c.startswith("data: {")]
    assert payloads[-1]["usage"]["completion_tokens"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("impl", IMPLS)
async def test_legacy_required_and_named_multiple_choices(parallel, impl):
    serving = make_serving(impl=impl)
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


class FlushReasoningParser(PendingReasoningParser):
    def extract_reasoning_content_streaming(self, *args):
        return DeltaMessage(reasoning_content="reason")

    def is_reasoning_end(self, _ids):
        return False

    def flush_streaming(self):
        return DeltaMessage(content="flushed")


@pytest.mark.asyncio
@pytest.mark.parametrize("impl", IMPLS)
async def test_reasoning_flush_uses_same_output_limit(impl):
    serving = make_serving(tool_parser=EndStageToolParser, reasoning_parser=FlushReasoningParser, impl=impl)
    request = make_request(tools=kimi.TOOLS, tool_choice="auto", parallel_tool_calls=False, n=2)
    for semantics in (await kimi.stream(serving, request, [[[ord("a")], [ord("b")]]])).values():
        assert semantics["tools"] == [{"id": "call-0", "name": "calc", "arguments": {"x": 1}}]
        assert semantics["reasoning"] == "reason"
        assert semantics["content"] == "body"


@pytest.mark.asyncio
@pytest.mark.parametrize("parser", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("parallel", [False, True, None])
@pytest.mark.parametrize("step", [1, 10000])
@pytest.mark.parametrize("impl", IMPLS)
async def test_dsml_full_stream_preserves_ids_and_arguments(parser, parallel, step, impl):
    serving = make_serving(tool_parser=ToolParserManager.get_tool_parser(parser), impl=impl)
    serving.config.tool_call_parser = parser
    request = make_request(tools=kimi.TOOLS, tool_choice="auto", parallel_tool_calls=parallel, n=2)
    outer, invoke, parameter = ((" calls", " invoke", " parameter") if parser == "deepseek_v41"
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
        # DSML 分段解析可能附加尾部换行，次数限制测试只核对正文内容。
        assert expected[i]["content"] == "answer"
        assert semantics["content"].rstrip("\n") == expected[i]["content"]
        assert len(semantics["tools"]) == (1 if parallel is False else 2)
        assert [call["arguments"] for call in semantics["tools"]] == [
            call["arguments"] for call in expected[i]["tools"]]
        assert [call["name"] for call in semantics["tools"]] == ["calc"] * len(semantics["tools"])
        assert all(call["id"] for call in semantics["tools"])


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True, None])
@pytest.mark.parametrize("impl", IMPLS)
async def test_legacy_required_stream_limits_first_call(parallel, impl):
    serving = make_serving(impl=impl)
    request = make_request(tools=kimi.TOOLS, tool_choice="required", parallel_tool_calls=parallel, n=2)
    text = '[{"name":"calc","parameters":{"x":1}},{"name":"calc","parameters":{"x":2}}]'
    ids = serving.tokenizer.encode(text)
    actual = await kimi.stream(serving, request, [[ids[:end], ids[:end]] for end in range(1, len(ids)+1)])
    for semantics in actual.values():
        assert len(semantics["tools"]) == (1 if parallel is False else 2)
        assert semantics["tools"][0]["name"] == "calc"
        assert semantics["tools"][0]["arguments"] == {"x": 1}
        assert semantics["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
async def test_logprobs_exit_keeps_first_call_and_reasoning():
    """v1 only: exercises KsanaOpenAIServingChat._generate_stream_chunk (v2: ChatStreamProcessor)."""
    serving = make_serving()
    delta = DeltaMessage(reasoning_content="reason", content="answer", tool_calls=[
        DeltaToolCall(index=i, function=DeltaFunctionCall(name=name, arguments="{}"))
        for i, name in enumerate(("calc", "other"))])
    chunk = await serving._generate_stream_chunk("test", "test", serving.tokenizer,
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
@pytest.mark.parametrize("impl", IMPLS)
async def test_k3_native_body_and_tools_match_grammar_and_serving(thinking, parallel, step, impl):
    """同一份带通道标签的正文与工具输出应通过生成掩码并保持完整的响应内容。"""
    import xgrammar as xgr
    from openaiapi.request_converter import RequestConverter

    serving = kimi._make_serving(impl)
    text = "reason<|close|>think<|sep|>" if thinking else ""
    text += '<|open|>response<|sep|>{"answer":1}<|close|>response<|sep|><|open|>tools<|sep|>'
    values = [1, 2] if parallel else [1]
    for index, value in enumerate(values, 1):
        text += serving.tokenizer.decode(kimi.call_tokens(serving.tokenizer, index=index, value=str(value)))
    text += "<|close|>tools<|sep|>"
    # 未指定正文格式时，原生文法允许正文通道后接工具调用。
    request = kimi.request(tools=kimi.TOOLS, parallel_tool_calls=parallel,
                           skip_special_tokens=False, spaces_between_special_tokens=False,
                           chat_template_kwargs={"thinking": thinking})
    config = RequestConverter(serving.config).convert_chat_completion(request)["sampling_config"]
    token_ids = serving.tokenizer.encode(text)
    vocab = [bytes([i]) for i in range(256)] + [b"<eos>"]
    vocab += [token.encode() for token in serving.tokenizer.controls]
    remap = {token_id: 257 + i for i, token_id in enumerate(serving.tokenizer.controls.values())}
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, stop_token_ids=[256]), max_threads=1)
    matcher = xgr.GrammarMatcher(compiler.compile_structural_tag(config["structural_tag"]))
    bitmask = xgr.allocate_token_bitmask(1, len(vocab))
    for token_id in token_ids:
        grammar_id = remap.get(token_id, token_id)
        matcher.fill_next_token_bitmask(bitmask)
        assert (int(bitmask[0, grammar_id // 32]) >> (grammar_id % 32)) & 1
        assert matcher.accept_token(grammar_id)
    assert matcher.accept_token(256)

    response = await kimi.full(serving, request, [token_ids])
    if impl == "v2":   # the engine receives the same native grammar
        assert serving.llm_server.model.requests[-1]["sampling_config"]["structural_tag"] == config["structural_tag"]
        assert serving.encoding.use_structural_tag(request) is (not parallel)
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
@pytest.mark.parametrize("impl", IMPLS)
async def test_k3_json_response_format_keeps_full_and_streaming_body(strict, parallel, step, impl):
    """JSON 正文优先时，非流式及分段流式均保留正文，不产生工具调用。"""
    from openaiapi.request_converter import RequestConverter

    serving = kimi._make_serving(impl)
    tools = copy.deepcopy(kimi.TOOLS)
    tools[0]["function"]["strict"] = strict
    request = kimi.request(tools=tools, parallel_tool_calls=parallel,
                           response_format={"type": "json_object"},
                           chat_template_kwargs={"thinking": False})
    config = RequestConverter(serving.config).convert_chat_completion(request)["sampling_config"]
    assert "json_schema" in config and "structural_tag" not in config
    assert not (serving.encoding.use_structural_tag(request) if impl == "v2"
                else serving._uses_model_structural_tag(request))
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
