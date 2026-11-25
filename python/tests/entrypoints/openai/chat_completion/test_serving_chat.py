# Copyright 2026 Tencent Inc.  All rights reserved.

from __future__ import annotations

import copy
import json

import pytest

from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
)
from . import kimi_k3_utils as kimi
from .utils import (
    Output,
    RecordingToolParser,
    SplitReasoningParser,
    Status,
    Timing,
    WEATHER_TOOL,
    full_response as _full_response,
    make_request as _request,
    make_serving as _make_serving,
)


def test_deepseek_v41_conversion_reuses_validated_tool_history(monkeypatch):
    serving = _make_serving()
    serving.use_deepseek_v41_encoding = True
    request = _request(
        stream=True,
        max_tokens=128,
        seed=42,
        messages=[
            {"role": "user", "content": "Look up the weather."},
            {"role": "tool", "content": "Clear."},
        ],
    )

    def forbid_dump(*args, **kwargs):
        pytest.fail("DeepSeek V4.1 must reuse the validated request")

    monkeypatch.setattr(type(request), "model_dump", forbid_dump)
    converted = serving._convert_to_ksana_request(request)
    assert converted["stream"] is True
    assert converted["sampling_config"]["max_new_tokens"] == 128
    assert converted["sampling_config"]["seed"] == 42


@pytest.mark.asyncio
async def test_create_rejects_auto_tool_choice_without_configured_parser():
    """【测试场景】：未配置工具解析器时，携带 tools 的请求被防御性拦截并返回 400。

    【背景与目的】：
    客户端在请求中传入了 `tools`，但服务端启动配置中未指定 `--tool-call-parser`。
    验证服务层能精准拦截该请求，返回 HTTP 400 状态码，并在错误提示中指引开启 `--enable-auto-tool-choice` 和 `--tool-call-parser`。
    """
    serving = _make_serving()

    async def accept_model(_request):
        return None

    serving._check_model = accept_model
    serving._get_model_name = lambda model: model
    request = _request(tools=[WEATHER_TOOL])

    response = await serving.create_chat_completion(request)
    payload = json.loads(response.body)

    assert request.tool_choice == "auto"
    assert response.status_code == 400
    assert "--enable-auto-tool-choice" in payload["error"]["message"]
    assert "--tool-call-parser" in payload["error"]["message"]


@pytest.mark.asyncio
async def test_full_response_projects_plain_text_usage_cache_and_timing():
    """【测试场景】：非流式普通文本响应中字段完整性校验（正文、Token 用量、缓存统计及耗时）。

    【背景与目的】：
    验证模型返回普通文本生成结果后，服务层拼装的 OpenAI ChatCompletionResponse 结构中：
    1. content 与 role 准确填充；
    2. prompt_tokens、completion_tokens、cached_tokens 正确统计；
    3. 各阶段插件耗时（如预处理、排队耗时等）保留两位小数正确记录。
    """
    serving = _make_serving()
    request = _request()

    response = await _full_response(
        serving,
        "answer",
        request,
        timing=Timing(preprocess_time_ms=1.234, waiting_time_ms=2.346),
        prompt_tokens=4,
        cached_tokens=2,
    )

    choice = response.choices[0]
    assert choice.message.model_dump(exclude_none=True) == {
        "role": "assistant",
        "content": "answer",
        "tool_calls": [],
    }
    assert choice.finish_reason == "stop"
    assert response.usage.prompt_tokens == 4
    assert response.usage.completion_tokens == len("answer")
    assert response.usage.total_tokens == 4 + len("answer")
    assert response.usage.prompt_tokens_details.cached_tokens == 2
    assert response.usage.prompt_tokens_details.embedding_cache_hit_count is None
    assert response.times.preprocess_time_ms == 1.23
    assert response.times.waiting_time_ms == 2.35


@pytest.mark.asyncio
async def test_embedding_cache_hit_count_in_full_and_stream_usage():
    """验证非流式与流式响应在命中多模态 EmbeddingStore 缓存时均通过 prompt_tokens_details 返回命中数。"""
    serving = _make_serving()
    request = _request()

    response = await _full_response(
        serving,
        "ok",
        request,
        prompt_tokens=6,
        cached_tokens=0,
        embedding_cache_hit_count=3,
    )
    assert response.usage.prompt_tokens_details is not None
    assert response.usage.prompt_tokens_details.cached_tokens is None
    assert response.usage.prompt_tokens_details.embedding_cache_hit_count == 3

    n2_req = _request(n=2)
    n2_output = Output("ok", embedding_cache_hit_count=3)
    n2_output.output_tokens = [[ord("o"), ord("k")], [ord("n"), ord("o")]]
    n2_response = await serving._chat_completion_full_generator(
        [(Status(), n2_output, Timing())],
        request_id="chatcmpl-mm-n2",
        model_name="test-model",
        request=n2_req,
        conversation=n2_req.messages,
        tokenizer=serving.tokenizer,
        prompt_tokens_per_request=[6],
    )
    assert len(n2_response.choices) == 2
    assert n2_response.usage.prompt_tokens_details.embedding_cache_hit_count == 3

    stream_req = _request(stream=True, stream_options={"include_usage": True})

    async def outputs():
        yield Output("ok", cached_tokens=4, embedding_cache_hit_count=2)

    chunks = [
        chunk
        async for chunk in serving._chat_completion_stream_generator(
            outputs(),
            request_id="chatcmpl-mm",
            model_name="test-model",
            tokenizer=serving.tokenizer,
            request=stream_req,
            conversation=stream_req.messages,
            prompt_tokens_count=[6],
            plugin_timing_metrics=Timing(),
        )
    ]
    payloads = [
        json.loads(chunk.removeprefix("data: "))
        for chunk in chunks
        if chunk.startswith("data: {")
    ]
    usage_chunks = [p["usage"] for p in payloads if p.get("usage")]
    assert len(usage_chunks) == 1
    assert usage_chunks[0]["prompt_tokens_details"] == {
        "cached_tokens": 4,
        "embedding_cache_hit_count": 2,
    }


@pytest.mark.asyncio
async def test_full_response_preserves_each_output_status():
    """【测试场景】：多路完整输出响应的状态隔离与错误处理（部分成功、部分失败）。

    【背景与目的】：
    底层引擎在 batch 或并行生成时返回多个输出（其中一路成功，另一路引擎报错）。
    验证服务层能够：
    1. 为每路输出保留正确的 choice.index 与 finish_reason（成功为 stop，失败为 error）；
    2. 将失败输出的错误信息格式化为 "Error: ..."；
    3. 累计汇总所有输出分支的 prompt_tokens 与 completion_tokens。
    """
    serving = _make_serving()
    request = _request()
    outputs = [
        (Status(), Output("ok"), Timing()),
        (Status(False, "engine failed"), Output("ignored"), Timing()),
    ]

    response = await serving._chat_completion_full_generator(
        outputs,
        request_id="chatcmpl-test",
        model_name="test-model",
        request=request,
        conversation=request.messages,
        tokenizer=serving.tokenizer,
        prompt_tokens_per_request=[2, 3],
    )

    assert [choice.index for choice in response.choices] == [0, 1]
    assert response.choices[0].message.content == "ok"
    assert response.choices[0].finish_reason == "stop"
    assert response.choices[1].message.content == "Error: engine failed"
    assert response.choices[1].finish_reason == "error"
    assert response.usage.prompt_tokens == 5
    assert response.usage.completion_tokens == 2


@pytest.mark.asyncio
async def test_named_tool_choice_wraps_model_output_as_arguments():
    """【测试场景】：指定命名工具调用 (Named Tool Choice) 下模型输出直接作为参数组装。

    【背景与目的】：
    客户端显式要求调用特定函数（如 `get_weather`），此时模型直接生成该函数的 JSON 参数文本。
    验证服务层将模型生成的参数文本直接组装进 `message.tool_calls` 中指定的函数，
    finish_reason 标为 `tool_calls`，且 `message.content` 为 None。
    """
    serving = _make_serving()
    request = _request(
        tools=[WEATHER_TOOL],
        tool_choice={
            "type": "function",
            "function": {"name": "get_weather"},
        },
    )

    response = await _full_response(serving, '{"city":"Tokyo"}', request)

    choice = response.choices[0]
    assert choice.message.content is None
    assert len(choice.message.tool_calls) == 1
    assert choice.message.tool_calls[0].function.name == "get_weather"
    assert choice.message.tool_calls[0].function.arguments == '{"city":"Tokyo"}'
    assert choice.finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_required_tool_choice_projects_parallel_function_definitions():
    """【测试场景】：强制工具调用 (`tool_choice="required"`) 下并行函数调用的多 ID 拆分。

    【背景与目的】：
    模型返回包含多个函数调用的 JSON 数组。
    验证服务层能够将其拆解为多个独立的工具调用，每个工具调用具备独立的 call ID，
    函数名称与参数严格匹配，且 finish_reason 设置为 `tool_calls`。
    """
    serving = _make_serving()
    request = _request(tools=[WEATHER_TOOL], tool_choice="required")
    model_output = json.dumps(
        [
            {"name": "get_weather", "parameters": {"city": "Tokyo"}},
            {"name": "get_weather", "parameters": {"city": "Paris"}},
        ]
    )

    response = await _full_response(serving, model_output, request)

    choice = response.choices[0]
    assert choice.message.content == ""
    assert [call.function.name for call in choice.message.tool_calls] == [
        "get_weather",
        "get_weather",
    ]
    assert [json.loads(call.function.arguments) for call in choice.message.tool_calls] == [
        {"city": "Tokyo"},
        {"city": "Paris"},
    ]
    assert len({call.id for call in choice.message.tool_calls}) == 2
    assert choice.finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_auto_tool_choice_extracts_reasoning_before_tool_calls():
    """【测试场景】：auto 模式下思考内容剥离优先于工具调用提取的流水线顺序。

    【背景与目的】：
    模型输出格式同时包含思考标签与工具调用文本（如 `<reason>private</reason>visible|call`）。
    验证服务层先执行 `reasoning_parser` 提取思考过程放入 `reasoning_content`，
    再将剥离思考后的可见正文交给 `tool_parser` 解析提取工具调用，避免思考内容误入工具解析器。
    """
    RecordingToolParser.received.clear()
    serving = _make_serving(
        reasoning_parser=SplitReasoningParser,
        tool_parser=RecordingToolParser,
    )
    request = _request(tools=[WEATHER_TOOL])

    response = await _full_response(
        serving,
        "<reason>private</reason>visible|call",
        request,
    )

    choice = response.choices[0]
    assert RecordingToolParser.received == [("visible|call", request)]
    assert choice.message.reasoning_content == "private"
    assert choice.message.content == "visible"
    assert choice.message.tool_calls[0].id == "parser-call-id"
    assert choice.message.tool_calls[0].function.name == "get_weather"
    assert json.loads(choice.message.tool_calls[0].function.arguments) == {
        "city": "Tokyo"
    }
    assert choice.finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_auto_tool_choice_preserves_plain_model_content():
    """【测试场景】：auto 模式下模型未触发工具调用时的纯文本兜底与正常结束。

    【背景与目的】：
    客户端传入了 tools，但模型决定直接用自然语言回答。
    验证工具解析器返回空调用后，服务层完整保留模型原生输出文本作为 content，
    tool_calls 为空列表，且 finish_reason 正常标记为 stop。
    """
    RecordingToolParser.received.clear()
    serving = _make_serving(tool_parser=RecordingToolParser)
    request = _request(tools=[WEATHER_TOOL])

    response = await _full_response(serving, "plain answer", request)

    choice = response.choices[0]
    assert RecordingToolParser.received == [("plain answer", request)]
    assert choice.message.content == "plain answer"
    assert choice.message.tool_calls == []
    assert choice.finish_reason == "stop"


@pytest.mark.asyncio
async def test_plain_stream_emits_role_content_finish_and_done():
    """【测试场景】：标准 SSE 流式传输全周期生命周期事件校验。

    【背景与目的】：
    验证流式请求（`stream=True`）下服务层吐出分块的严格时序：
    1. 首包吐出 `role: "assistant"` 初始化角色；
    2. 后续增量包逐步吐出 delta.content；
    3. 结束包吐出 `finish_reason: "stop"`；
    4. 终结符为 `data: [DONE]\n\n`。
    """
    serving = _make_serving()
    request = _request(stream=True)

    async def outputs():
        for _ in range(3):
            yield Output("answer")

    chunks = [
        chunk
        async for chunk in serving._chat_completion_stream_generator(
            outputs(),
            request_id="chatcmpl-test",
            model_name="test-model",
            tokenizer=serving.tokenizer,
            request=request,
            conversation=request.messages,
            prompt_tokens_count=[3],
            plugin_timing_metrics=Timing(),
        )
    ]
    payloads = [
        json.loads(chunk.removeprefix("data: "))
        for chunk in chunks
        if chunk.startswith("data: {")
    ]

    assert payloads[0]["choices"][0]["delta"] == {
        "role": "assistant",
        "content": "",
    }
    assert "".join(
        payload["choices"][0]["delta"].get("content", "")
        for payload in payloads
    ) == "answer"
    assert [
        payload["choices"][0]["finish_reason"]
        for payload in payloads
        if payload["choices"][0]["finish_reason"] is not None
    ] == ["stop"]
    assert chunks[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_stream_chunk_serializes_reasoning_and_tool_delta():
    """【测试场景】：流式增量分块中同时包含思考、正文、工具调用增量及 Token 用量的序列化。

    【背景与目的】：
    底层产生包含 `reasoning_content`、`content` 与 `tool_calls` 增量的 `DeltaMessage`。
    验证 `_generate_stream_chunk` 能生成符合 OpenAI SSE 规范的 `data: {...}` JSON 数据行。
    """
    serving = _make_serving()
    delta = DeltaMessage(
        reasoning_content="private",
        content="visible",
        tool_calls=[
            DeltaToolCall(
                index=0,
                id="call-0",
                type="function",
                function=DeltaFunctionCall(
                    name="get_weather",
                    arguments='{"city":"Tokyo"}',
                ),
            )
        ],
    )

    chunk = await serving._generate_stream_chunk(
        "chatcmpl-test",
        "test-model",
        serving.tokenizer,
        finish_reason="tool_calls",
        usage={"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        choice_index=2,
        delta_message=delta,
    )
    payload = json.loads(chunk.removeprefix("data: "))

    assert payload["choices"] == [
        {
            "index": 2,
            "delta": delta.model_dump(exclude_none=True),
            "finish_reason": "tool_calls",
            "logprobs": None,
        }
    ]
    assert payload["usage"]["total_tokens"] == 5


@pytest.mark.asyncio
@pytest.mark.parametrize('parser_name', ['kimi_k3', 'deepseek_v32', 'deepseek_v4'])
async def test_custom_encode_paths_materialize_message_iterables(parser_name, monkeypatch):
    """【测试场景】：DSV/Kimi 自定义编码路径消费 assistant.tool_calls 迭代器。

    【背景与目的】：
    与 vLLM 相同，Pydantic 可能把 tool_calls 留成一次性 ValidatorIterator。
    这两条路径绕开 parse_chat_messages_futures，在本分支调用 maybe_serialize_tool_calls。
    """
    import openaiapi.openai_adapter as adapter
    req = kimi.request(messages=[
        {'role': 'assistant', 'content': [{'type': 'text', 'text': 'calculate'}], 'tool_calls': [
            {'id': 'call-0', 'type': 'function', 'function': {'name': 'calc', 'arguments': '{"x":1}'}}]},
        {'role': 'tool', 'tool_call_id': 'call-0', 'content': '1'},
    ])
    serving = kimi._make_serving()
    serving.config = OpenAIConfig(tool_call_parser=parser_name)
    serving.use_kimi_k3_encoding = parser_name == 'kimi_k3'
    serving.use_deepseek_v32_encoding = parser_name == 'deepseek_v32'
    serving.use_deepseek_v4_encoding = parser_name == 'deepseek_v4'
    serving.use_dsv4_0731_reasoning_effort = True
    captured = []

    def template(conversation, **_kwargs):
        captured.append(copy.deepcopy(conversation))
        return [7, 8, 9]

    monkeypatch.setattr(serving.tokenizer, 'apply_chat_template', template)
    monkeypatch.setattr(adapter, 'encode_messages', template)
    monkeypatch.setattr(adapter.encoding_dsv4, 'encode_messages', template)
    await kimi.preprocess(serving, req)
    for conversation in captured:
        assistant = next(msg for msg in conversation if msg['role'] == 'assistant')
        assert assistant['content'] == 'calculate'
        assert len(assistant['tool_calls']) == 1
        arguments = assistant['tool_calls'][0]['function']['arguments']
        assert (json.loads(arguments) if isinstance(arguments, str) else arguments) == {'x': 1}


def test_request_parsing_materializes_message_iterators():
    """【测试场景】：请求解析后 assistant 的 content/tool_calls 已物化为普通 list。

    【背景与目的】：
    openai TypedDict 把 content/tool_calls 声明成 Iterable[...]，pydantic v2
    会留下一次性 ValidatorIterator；DeepSeek/Kimi 编码器会 deepcopy 或 JSON
    序列化消息，直接抛 TypeError。本用例验证 ChatCompletionRequest 的
    after-validator 在解析完成时就把它们物化。
    """
    req = kimi.request(messages=[
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': [], 'tool_calls': [
            {'id': 'call-0', 'type': 'function',
             'function': {'name': 'calc', 'arguments': '{"x":1}'}}]},
        {'role': 'tool', 'tool_call_id': 'call-0', 'content': '1'},
    ])
    assert isinstance(req.messages[1]['content'], list)
    assert req.messages[1]['content'] == []
    assert isinstance(req.messages[1]['tool_calls'], list)
    # 下游编码器实际会做的两个操作，物化后都不能再抛 TypeError。
    copy.deepcopy(req.messages)
    json.dumps(req.messages)


@pytest.mark.asyncio
async def test_final_reasoning_chunk_is_processed_for_existing_deepseek_parser():
    """【测试场景】：DeepSeek 流式模式下思考结束标签、正文与工具调用的连贯状态转移。

    【背景与目的】：
    端到端模拟 DeepSeek-V3 流式 Token 序列：先包含思考内容 `reason</think>`，接着输出回答 `answer`，
    最后进入工具调用通道 `<｜tool▁calls▁begin｜>...`。
    验证流式 generator 能够平滑完成从思考、正文回答到工具参数提取的全部状态转移。
    """
    s = kimi._make_serving()
    s.tokenizer.controls = {**s.tokenizer.controls, **{text: 100_100 + i for i, text in enumerate([
        '<think>', '</think>', '<｜tool▁calls▁begin｜>', '<｜tool▁calls▁end｜>',
        '<｜tool▁call▁begin｜>', '<｜tool▁call▁end｜>', '<｜tool▁sep｜>'])}}
    s.config = OpenAIConfig(tool_call_parser='deepseek_v3', reasoning_parser='deepseek_v3',
                           enable_auto_tool_choice=True)
    s.tool_call_id_type = 'random'
    s._init_parsers()
    req = kimi.request(tools=kimi.TOOLS, stream=True, chat_template_kwargs={'thinking': True})
    req.skip_special_tokens = False
    think = s.tokenizer.encode('reason</think>')
    answer = s.tokenizer.encode('reason</think>answer')
    tools = s.tokenizer.encode(
        'reason</think>answer<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>'
        'function<｜tool▁sep｜>calc\n```json\n{"x":1}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>')
    result = (await kimi.stream(s, req, [[think], [answer], [tools]]))[0]
    assert result['reasoning'] == 'reason'
    assert result['content'] == 'answer'
    assert len(result['tools']) == 1
    assert result['tools'][0]['arguments'] == {'x': 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logprobs", [False, True])
async def test_stream_splits_chunk_with_both_content_and_tool_calls(with_logprobs):
    """【测试场景】：流式输出中同一 step 同时出现 content 和 tool_calls 时拆分为两次发送。"""
    class CombinedToolParser:
        def __init__(self, _tokenizer=None):
            self.prev_tool_call_arr = []

        def adjust_request(self, request):
            return request

        def extract_tool_calls_streaming(self, *_args, **_kwargs):
            self.prev_tool_call_arr.append({"name": "get_weather", "arguments": '{"city":"Paris"}'})
            return DeltaMessage(
                content="Before tool",
                tool_calls=[
                    DeltaToolCall(
                        index=0,
                        id="call-0",
                        type="function",
                        function=DeltaFunctionCall(
                            name="get_weather",
                            arguments='{"city":"Paris"}',
                        ),
                    )
                ],
            )

        def flush_streaming(self, _current_text):
            return None

    serving = _make_serving(tool_parser=CombinedToolParser)
    request = _request(
        tools=[WEATHER_TOOL],
        stream=True,
        logprobs=with_logprobs,
        top_logprobs=1 if with_logprobs else None,
    )
    ksana_logprobs = [[[(ord("x"), -0.1)]]] if with_logprobs else None

    async def outputs():
        yield Output("x", logprobs=ksana_logprobs)

    chunks = [
        chunk
        async for chunk in serving._chat_completion_stream_generator(
            outputs(),
            request_id="chatcmpl-split",
            model_name="test-model",
            tokenizer=serving.tokenizer,
            request=request,
            conversation=request.messages,
            prompt_tokens_count=[3],
            plugin_timing_metrics=Timing(),
            request_logprobs=with_logprobs,
        )
    ]
    payloads = [
        json.loads(chunk.removeprefix("data: "))
        for chunk in chunks
        if chunk.startswith("data: {")
    ]
    deltas = [payload["choices"][0]["delta"] for payload in payloads]
    for delta in deltas:
        assert not (delta.get("content") and delta.get("tool_calls"))

    content_idx = next(i for i, d in enumerate(deltas) if d.get("content") == "Before tool")
    tool_idx = next(i for i, d in enumerate(deltas) if d.get("tool_calls"))
    assert content_idx < tool_idx
    assert deltas[content_idx] == {"content": "Before tool"}
    assert list(deltas[tool_idx].keys()) == ["tool_calls"]
    assert deltas[tool_idx]["tool_calls"][0]["function"]["name"] == "get_weather"
    if with_logprobs:
        assert payloads[content_idx]["choices"][0]["logprobs"] is not None
        assert payloads[tool_idx]["choices"][0]["logprobs"] is None
    assert payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("indices,expect_tool_chunk", [((0, 1), True), ((1,), False)])
async def test_stream_splits_chunk_respects_parallel_tool_calls_false(indices, expect_tool_chunk):
    """【测试场景】：拆分 content 与 tool_calls 时遵守 parallel_tool_calls=False 过滤语义。"""
    class MultiCallToolParser:
        def __init__(self, _tokenizer=None):
            self.prev_tool_call_arr = []

        def adjust_request(self, request):
            return request

        def extract_tool_calls_streaming(self, *_args, **_kwargs):
            self.prev_tool_call_arr.append({"name": "get_weather", "arguments": "{}"})
            return DeltaMessage(
                content="body",
                tool_calls=[
                    DeltaToolCall(
                        index=idx,
                        id=f"call-{idx}",
                        type="function",
                        function=DeltaFunctionCall(name="get_weather", arguments="{}"),
                    )
                    for idx in indices
                ],
            )

        def flush_streaming(self, _current_text):
            return None

    serving = _make_serving(tool_parser=MultiCallToolParser)
    request = _request(tools=[WEATHER_TOOL], stream=True, parallel_tool_calls=False)

    async def outputs():
        yield Output("x")

    chunks = [
        chunk
        async for chunk in serving._chat_completion_stream_generator(
            outputs(),
            request_id="chatcmpl-parallel-split",
            model_name="test-model",
            tokenizer=serving.tokenizer,
            request=request,
            conversation=request.messages,
            prompt_tokens_count=[3],
            plugin_timing_metrics=Timing(),
        )
    ]
    deltas = [
        json.loads(chunk.removeprefix("data: "))["choices"][0]["delta"]
        for chunk in chunks
        if chunk.startswith("data: {")
    ]
    assert any(d == {"content": "body"} for d in deltas)
    tool_deltas = [d for d in deltas if "tool_calls" in d]
    if expect_tool_chunk:
        assert len(tool_deltas) == 1
        assert [c["index"] for c in tool_deltas[0]["tool_calls"]] == [0]
    else:
        assert tool_deltas == []


@pytest.mark.asyncio
async def test_stream_splits_final_reasoning_with_content_and_tool_calls():
    """【测试场景】：流结束 flush_streaming 阶段同时产生 reasoning_content、content 与 tool_calls 时拆分发送。"""
    class FlushCombinedReasoningParser:
        def __init__(self, _tokenizer=None):
            self._in_reasoning = True

        def extract_reasoning_content_streaming(self, *_args):
            return DeltaMessage(reasoning_content="r")

        def is_reasoning_end(self, _ids):
            return False

        def extract_content_ids(self, _ids):
            return []

        def flush_streaming(self):
            return DeltaMessage(reasoning_content="tail_r", content="tail_c")

    class FlushToolParser:
        def __init__(self, _tokenizer=None):
            self.prev_tool_call_arr = []

        def adjust_request(self, request):
            return request

        def extract_tool_calls_streaming(self, *_args, **_kwargs):
            self.prev_tool_call_arr.append({"name": "get_weather", "arguments": "{}"})
            return DeltaMessage(
                content="tail_c",
                tool_calls=[
                    DeltaToolCall(
                        index=0,
                        id="call-0",
                        type="function",
                        function=DeltaFunctionCall(name="get_weather", arguments="{}"),
                    )
                ],
            )

        def flush_streaming(self, _current_text):
            return None

    serving = _make_serving(reasoning_parser=FlushCombinedReasoningParser, tool_parser=FlushToolParser)
    request = _request(tools=[WEATHER_TOOL], stream=True)

    async def outputs():
        yield Output("x")

    chunks = [
        chunk
        async for chunk in serving._chat_completion_stream_generator(
            outputs(),
            request_id="chatcmpl-flush-split",
            model_name="test-model",
            tokenizer=serving.tokenizer,
            request=request,
            conversation=request.messages,
            prompt_tokens_count=[3],
            plugin_timing_metrics=Timing(),
        )
    ]
    deltas = [
        json.loads(chunk.removeprefix("data: "))["choices"][0]["delta"]
        for chunk in chunks
        if chunk.startswith("data: {")
    ]
    for delta in deltas:
        assert not (delta.get("content") and delta.get("tool_calls"))
    assert {"reasoning_content": "tail_r", "content": "tail_c"} in deltas
    tool_deltas = [d for d in deltas if d.get("tool_calls")]
    assert len(tool_deltas) == 1
    assert "content" not in tool_deltas[0]
    assert "reasoning_content" not in tool_deltas[0]


@pytest.mark.asyncio
async def test_final_reasoning_flush_without_tool_calls_omits_empty_tool_calls():
    """【测试场景】：flush_streaming 仅产生正文而无工具调用时，不附带空 tool_calls 键。"""
    class FlushReasoningOnlyParser:
        def __init__(self, _tokenizer=None):
            self._in_reasoning = True

        def extract_reasoning_content_streaming(self, *_args):
            return DeltaMessage(reasoning_content="r")

        def is_reasoning_end(self, _ids):
            return False

        def extract_content_ids(self, _ids):
            return []

        def flush_streaming(self):
            return DeltaMessage(reasoning_content="tail_r", content="tail_c")

    class PlainFlushToolParser:
        def __init__(self, _tokenizer=None):
            self.prev_tool_call_arr = []

        def adjust_request(self, request):
            return request

        def extract_tool_calls_streaming(self, *_args, **_kwargs):
            return DeltaMessage(content="tail_c")

        def flush_streaming(self, _current_text):
            return None

    serving = _make_serving(reasoning_parser=FlushReasoningOnlyParser, tool_parser=PlainFlushToolParser)
    request = _request(tools=[WEATHER_TOOL], stream=True)

    async def outputs():
        yield Output("x")

    chunks = [
        chunk
        async for chunk in serving._chat_completion_stream_generator(
            outputs(),
            request_id="chatcmpl-flush-no-tools",
            model_name="test-model",
            tokenizer=serving.tokenizer,
            request=request,
            conversation=request.messages,
            prompt_tokens_count=[3],
            plugin_timing_metrics=Timing(),
        )
    ]
    deltas = [
        json.loads(chunk.removeprefix("data: "))["choices"][0]["delta"]
        for chunk in chunks
        if chunk.startswith("data: {")
    ]
    assert {"reasoning_content": "tail_r", "content": "tail_c"} in deltas
    assert all("tool_calls" not in delta for delta in deltas)
