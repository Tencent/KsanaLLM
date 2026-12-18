# Copyright 2026 Tencent Inc. All rights reserved.
"""流式和非流式回复保留 C++ 给出的每个 choice 终止原因。"""
from types import SimpleNamespace

import pytest
from openaiapi.request_converter import RequestConverter


@pytest.mark.parametrize("tokens,reason", [([4, 5], "length"), ([4, 1], "stop"), ([], "stop")])
def test_backend_reason_survives_token_decoding_and_truncation(tokens, reason):
    output = SimpleNamespace(output_tokens=[tokens], finish_reasons=[reason])
    assert RequestConverter()._determine_finish_reason(output) == reason


@pytest.mark.asyncio
async def test_each_chat_choice_uses_its_own_tokens():
    from .utils import Status, Timing, make_request, make_serving

    serving = make_serving()
    request = make_request(n=2, tool_choice="none")
    output = SimpleNamespace(
        input_tokens=[10, 11],
        output_tokens=[[65, 66], [67, 68]],
        finish_reasons=["stop", "length"],
        finish_status=Status(),
        prefix_cache_hit_tokens=0,
        logprobs=None,
    )
    response = await serving._build_chat_response(
        [(Status(), output, Timing())],
        "test-request",
        "test-model",
        request,
        request.messages,
        serving.tokenizer,
        [2],
    )
    assert [choice.finish_reason for choice in response.choices] == ["stop", "length"]
    assert [choice.message.content for choice in response.choices] == ["AB", "CD"]


def test_old_output_defaults_to_stop():
    assert RequestConverter()._determine_finish_reason(SimpleNamespace()) == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize('missing_second', [False, True])
async def test_stream_multichoice_logprobs_follow_each_candidate(missing_second):
    """各候选使用自己的累计概率；最终重复快照不重复发送内容或概率。"""
    import json

    from .utils import Status, make_request, make_serving
    serving = make_serving()
    request = make_request(n=2, stream=True, tool_choice='none', logprobs=True, top_logprobs=1)
    logprobs = [[[(65, -0.1)], [(67, -0.2)]], [[(66, -2.0)], [(68, -3.0)]]]
    if missing_second:
        logprobs = logprobs[:1]

    async def outputs():
        for length, reasons in [(1, ['', '']), (2, ['', '']), (2, ['stop', 'length'])]:
            yield SimpleNamespace(input_tokens=[10, 11],
                                  output_tokens=[[65, 67][:length], [66, 68][:length]],
                                  finish_reasons=reasons, finish_status=Status(),
                                  logprobs=[candidate[:length] for candidate in logprobs])

    text = ['', '']
    probabilities = [[], []]
    async for chunk in serving._generate_chat_stream(
            outputs(), 'test', 'model', serving.tokenizer, request_logprobs=True,
            request=request, conversation=request.messages):
        if '[DONE]' in chunk:
            continue
        payload = json.loads(chunk[6:])
        assert 'error' not in payload, payload
        for choice in payload['choices']:
            index = choice['index']
            text[index] += choice.get('delta', {}).get('content') or ''
            if choice.get('logprobs'):
                probabilities[index].extend(item['logprob'] for item in choice['logprobs']['content'])
    assert text == ['AC', 'BD']
    assert probabilities == [[-0.1, -0.2], [] if missing_second else [-2.0, -3.0]]


@pytest.mark.asyncio
@pytest.mark.parametrize('repeated', [False, True])
async def test_serving_full_stream_choices_have_identical_termination(repeated):
    import json

    from .utils import Status, Timing, make_request, make_serving
    serving = make_serving()
    request = make_request(n=2, tool_choice='none', stream=True)
    output = SimpleNamespace(input_tokens=[10, 11], output_tokens=[[65, 1], [66, 67]],
                             finish_reasons=["stop", "length"], finish_status=Status(),
                             prefix_cache_hit_tokens=0, logprobs=None)
    full = await serving._build_chat_response(
        [(Status(), output, Timing())], 'test', 'model', request, request.messages,
        serving.tokenizer, [2])
    assert [(choice.index, choice.finish_reason) for choice in full.choices] == [(0, 'stop'), (1, 'length')]
    assert [choice.message.content for choice in full.choices] == ['A\x01', 'BC']
    assert full.usage.completion_tokens == 4

    async def outputs():
        for _ in range(3 if repeated else 1):
            yield output
    chunks = [chunk async for chunk in serving._generate_chat_stream(
        outputs(), 'test', 'model', serving.tokenizer, request=request, conversation=request.messages)]
    assert chunks[-1] == 'data: [DONE]\n\n'
    reasons = {}
    for chunk in chunks[:-1]:
        payload = json.loads(chunk[6:])
        assert 'error' not in payload, payload
        for choice in payload['choices']:
            if choice.get('finish_reason'):
                reasons[choice['index']] = choice['finish_reason']
    assert reasons == {0: 'stop', 1: 'length'}


@pytest.mark.asyncio
async def test_stream_choice_unchanged_does_not_finish_another_growing_choice():
    import json

    from .utils import Status, make_request, make_serving
    serving = make_serving()
    request = make_request(n=2, stream=True, tool_choice='none')

    async def outputs():
        for groups, reasons in [([[65, 1], [66]], ["stop", ""]),
                                ([[65, 1], [66, 67]], ["stop", ""]),
                                ([[65, 1], [66, 67, 68]], ["stop", "length"])]:
            yield SimpleNamespace(input_tokens=[10, 11], output_tokens=groups,
                                  finish_reasons=reasons, finish_status=Status(), logprobs=None)
    reasons = []
    async for chunk in serving._generate_chat_stream(
            outputs(), 'test', 'model', serving.tokenizer, request=request, conversation=request.messages):
        if '[DONE]' in chunk:
            continue
        payload = json.loads(chunk[6:])
        assert 'error' not in payload
        reasons.extend((choice['index'], choice['finish_reason']) for choice in payload['choices']
                       if choice.get('finish_reason'))
    assert reasons == [(0, 'stop'), (1, 'length')]


@pytest.mark.asyncio
@pytest.mark.parametrize('missing_second', [False, True])
async def test_full_multichoice_logprobs_follow_each_candidate(missing_second):
    from .utils import Status, Timing, make_request, make_serving
    serving = make_serving()
    request = make_request(n=2, tool_choice='none', logprobs=True, top_logprobs=1)
    logprobs = [[[(65, -0.1)]], [[(66, -2.0)]]]
    if missing_second:
        logprobs = logprobs[:1]
    output = SimpleNamespace(input_tokens=[10, 11], output_tokens=[[65], [66]],
                             finish_reasons=["length", "length"], finish_status=Status(),
                             prefix_cache_hit_tokens=0, logprobs=logprobs)
    response = await serving._build_chat_response(
        [(Status(), output, Timing())], 'test', 'model', request, request.messages,
        serving.tokenizer, [2])
    assert [choice.message.content for choice in response.choices] == ['A', 'B']
    assert response.choices[0].logprobs.content[0].logprob == -0.1
    if missing_second:
        assert response.choices[1].logprobs is None
    else:
        assert response.choices[1].logprobs.content[0].logprob == -2.0
        assert response.choices[1].logprobs.content[0].top_logprobs[0].token == 'B'


@pytest.mark.asyncio
async def test_unchanged_pending_choice_keeps_later_content():
    import json

    from .utils import Status, make_request, make_serving
    serving = make_serving()
    request = make_request(n=2, stream=True, tool_choice='none')

    async def outputs():
        for _ in range(3):
            yield SimpleNamespace(output_tokens=[[65], [66]], finish_reasons=["", ""],
                                  finish_status=Status(), logprobs=None)
        yield SimpleNamespace(output_tokens=[[65, 67], [66, 68]], finish_reasons=["length", "stop"],
                              finish_status=Status(), logprobs=None)
    text = ["", ""]
    reasons = []
    async for chunk in serving._generate_chat_stream(
            outputs(), 'test', 'model', serving.tokenizer, request=request, conversation=request.messages):
        if '[DONE]' in chunk:
            continue
        payload = json.loads(chunk[6:])
        assert 'error' not in payload
        for choice in payload['choices']:
            text[choice['index']] += choice.get('delta', {}).get('content') or ''
            if choice.get('finish_reason'):
                reasons.append((choice['index'], choice['finish_reason']))
    assert text == ['AC', 'BD']
    assert reasons == [(0, 'length'), (1, 'stop')]


@pytest.mark.asyncio
async def test_stream_uses_only_the_final_reasons_after_iterator_ends():
    import json

    from .utils import Status, make_request, make_serving
    serving = make_serving()
    request = make_request(n=2, stream=True, tool_choice='none')
    ended = False

    async def outputs():
        nonlocal ended
        # 即使中间快照携带原因，也要继续处理后续内容，最终使用最后的原因。
        for groups, reasons in [([[65], [66]], ["stop", "length"]),
                                ([[65, 67], [66, 68]], ["length", "stop"])]:
            yield SimpleNamespace(output_tokens=groups, finish_reasons=reasons,
                                  finish_status=Status(), logprobs=None)
        ended = True
    text = ["", ""]
    reasons = []
    async for chunk in serving._generate_chat_stream(
            outputs(), 'test', 'model', serving.tokenizer, request=request, conversation=request.messages):
        if '[DONE]' in chunk:
            assert ended
            continue
        payload = json.loads(chunk[6:])
        assert 'error' not in payload
        for choice in payload['choices']:
            text[choice['index']] += choice.get('delta', {}).get('content') or ''
            if choice.get('finish_reason'):
                assert ended
                reasons.append((choice['index'], choice['finish_reason']))
    assert text == ['AC', 'BD']
    assert reasons == [(0, 'length'), (1, 'stop')]


@pytest.mark.asyncio
async def test_reason_only_final_snapshot_does_not_repeat_content():
    import json

    from .utils import Status, make_request, make_serving
    serving = make_serving()
    request = make_request(stream=True, tool_choice='none')

    async def outputs():
        for reason in ['', 'length']:
            yield SimpleNamespace(output_tokens=[[65]], finish_reasons=[reason],
                                  finish_status=Status(), logprobs=None)
    text, reasons = '', []
    async for chunk in serving._generate_chat_stream(
            outputs(), 'test', 'model', serving.tokenizer, request=request, conversation=request.messages):
        if '[DONE]' in chunk:
            continue
        payload = json.loads(chunk[6:])
        assert 'error' not in payload
        for choice in payload['choices']:
            text += choice.get('delta', {}).get('content') or ''
            if choice.get('finish_reason'):
                reasons.append(choice['finish_reason'])
    assert text == 'A'
    assert reasons == ['length']


@pytest.mark.asyncio
async def test_final_usage_counts_all_choices_once():
    import json

    from .utils import Status, make_request, make_serving
    serving = make_serving()
    request = make_request(n=2, stream=True, tool_choice='none', stream_options={'include_usage': True})

    async def outputs():
        yield SimpleNamespace(output_tokens=[[65], [66, 67]], finish_reasons=['stop', 'length'],
                              finish_status=Status(), logprobs=None)
    usages = []
    async for chunk in serving._generate_chat_stream(
            outputs(), 'test', 'model', serving.tokenizer, request=request, conversation=request.messages,
            prompt_tokens_count=[2]):
        if '[DONE]' in chunk:
            continue
        payload = json.loads(chunk[6:])
        assert 'error' not in payload
        if payload.get('usage'):
            usages.append(payload['usage'])
    assert len(usages) == 1
    assert usages[0]['prompt_tokens'] == 2
    assert usages[0]['completion_tokens'] == 3
    assert usages[0]['total_tokens'] == 5


@pytest.mark.asyncio
async def test_tool_prefix_flushes_once_after_the_iterator_ends(monkeypatch):
    import json

    from openaiapi.function_call.base_format_detector import BaseFormatDetector
    from openaiapi.function_call.core_types import StreamingParseResult
    from openaiapi.function_call.function_call_parser import FunctionCallParser

    from .utils import WEATHER_TOOL, Status, make_request, make_serving
    ended = False

    class Parser(BaseFormatDetector):
        flushes = 0

        def has_tool_call(self, text):
            del text
            return False

        def detect_and_parse(self, text, tools):
            del tools
            return StreamingParseResult(normal_text=text)

        def structure_info(self):
            return lambda _name: None

        def parse_streaming_increment(self, new_text, tools):
            del tools
            return StreamingParseResult(normal_text=new_text)

        def finish(self, tools):
            del tools
            assert ended
            type(self).flushes += 1
            return StreamingParseResult(normal_text='tail')

    monkeypatch.setitem(FunctionCallParser.ToolCallParserEnum, "test_flush_parser", Parser)
    serving = make_serving(tool_parser="test_flush_parser")
    request = make_request(stream=True, tool_choice='auto', tools=[WEATHER_TOOL])

    async def outputs():
        nonlocal ended
        for reason in ['', 'stop']:
            yield SimpleNamespace(output_tokens=[[65]], finish_reasons=[reason],
                                  finish_status=Status(), logprobs=None)
        ended = True
    text, events = '', []
    async for chunk in serving._generate_chat_stream(
            outputs(), 'test', 'model', serving.tokenizer, request=request, conversation=request.messages):
        if '[DONE]' in chunk:
            continue
        payload = json.loads(chunk[6:])
        assert 'error' not in payload
        for choice in payload['choices']:
            content = choice.get('delta', {}).get('content') or ''
            text += content
            if content:
                events.append('content')
            if choice.get('finish_reason'):
                events.append(choice['finish_reason'])
    assert Parser.flushes == 1
    assert text == 'Atail'
    assert events[-2:] == ['content', 'stop']


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["stop", "length"])
@pytest.mark.parametrize("complete", [False, True])
async def test_qwen35_tool_finish_uses_backend_reason(reason, complete):
    """只在自然停止时映射 tool_calls；完整与截断输出都应保留 length。"""
    import json
    from openaiapi.function_call.qwen3_coder_detector import Qwen3CoderDetector
    from .utils import WEATHER_TOOL, Status, Timing, make_request, make_serving

    text = "<tool_call><function=get_weather><parameter=city>Tokyo</parameter>"
    if complete:
        text += "</function></tool_call>"
    serving = make_serving(tool_parser=Qwen3CoderDetector)
    request = make_request(tools=[WEATHER_TOOL], tool_choice=None)
    tokens = list(map(ord, text))
    output = SimpleNamespace(input_tokens=[1, 2], output_tokens=[tokens],
                             finish_reasons=[reason], finish_status=Status(),
                             prefix_cache_hit_tokens=0, logprobs=None)
    response = await serving._build_chat_response(
        [(Status(), output, Timing())], "test", "model", request,
        conversation=request.messages, tokenizer=serving.tokenizer, prompt_tokens_per_request=[2])
    expected = "tool_calls" if reason == "stop" else reason
    assert response.choices[0].finish_reason == expected
    assert len(response.choices[0].message.tool_calls) == 1

    async def outputs():
        yield output
    chunks = [chunk async for chunk in serving._generate_chat_stream(
        outputs(), "test", "model", serving.tokenizer, request=request,
        conversation=[SimpleNamespace(role="user")])]
    events = [json.loads(chunk[6:]) for chunk in chunks if "[DONE]" not in chunk]
    assert all("error" not in event for event in events), events
    reasons = [choice["finish_reason"] for event in events for choice in event.get("choices", [])
               if choice.get("finish_reason")]
    assert reasons == [expected]
