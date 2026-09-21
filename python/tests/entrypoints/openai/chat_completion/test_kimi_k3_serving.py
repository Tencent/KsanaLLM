# Copyright 2026 Tencent Inc.  All rights reserved.

"""用预先构造的模型输出测试真实 Serving 与解析器的衔接，不加载模型。

kimi.full 一次性交入完整输出；kimi.stream 按顺序交入累计 token 快照，再拼接 SSE 响应。
文中的 reason/answer 分别代表思考正文和正式回答；tool=True 额外生成 calc(x=1)。
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.tool_parsers.structural_tag import build_model_tool_structural_tag
from openaiapi.utils import get_enable_thinking_from_request

from . import kimi_k3_utils as kimi


@pytest.mark.asyncio
async def test_preprocess_uses_direct_token_ids_with_explicit_parsers():
    """【测试场景】：Kimi-K3 预处理选中专用编码链路，直传 Token IDs 并透传参数。

    【背景与目的】：
    显式配置 Kimi 思考和工具解析器，请求 high 思考强度且 tool_choice="none"。
    验证预处理正确路由至 Kimi-K3 编码路径，直接向引擎传递 token IDs，
    正确映射 `thinking_effort="high"`，并保留后续解析所需的控制 token。
    """
    serving = kimi._make_serving()
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort="high",
        tool_choice="none",
    )

    conversation, prompts, engine_prompts = await serving._preprocess_chat(
        request,
        serving.tokenizer,
        request.messages,
        chat_template=None,
        chat_template_content_format="auto",
        tool_dicts=None,
        chat_template_kwargs=None,
        tool_parser=serving.tool_parser,
    )

    assert serving.use_kimi_k3_encoding is True
    assert serving.config.tool_call_parser == "kimi_k3"
    assert serving.config.reasoning_parser == "kimi_k3"
    assert conversation == [{"role": "user", "content": "hello"}]
    assert prompts == [[7, 8, 9]]
    assert engine_prompts == [
        {"prompt_token_ids": [7, 8, 9], "multi_modal_data": []}
    ]
    assert serving.tokenizer.template_kwargs["tokenize"] is True
    assert serving.tokenizer.template_kwargs["thinking_effort"] == "high"
    assert request.skip_special_tokens is False
    assert request.spaces_between_special_tokens is False


@pytest.mark.asyncio
async def test_non_streaming_combines_reasoning_content_and_tool_calls():
    """【测试场景】：Kimi-K3 非流式输出同时包含思考、正文回答与工具调用的复合提取。

    【背景与目的】：
    模型输出中依次包含思考 reason、回答 answer 以及 calc(x=1) 工具调用。
    验证 Serving 层将三部分准确归入各自响应字段，工具调用分配 `calc:0` 标识，
    且 finish_reason 正确设置为 `tool_calls`。
    """
    serving = kimi._make_serving()
    request = kimi._request()
    token_ids = kimi._message_tokens(
        serving.tokenizer, "reason", "answer", tool=True
    )

    response = await serving._chat_completion_full_generator(
        [(kimi.OkStatus(), kimi.Output([token_ids]), kimi.Timing())],
        "chatcmpl-test",
        "test",
        request,
        request.messages,
        serving.tokenizer,
        [3],
    )

    semantics = kimi._message_semantics(
        response.choices[0].message, response.choices[0].finish_reason
    )
    assert semantics == {
        "reasoning": "reason",
        "content": "answer",
        "tools": [
            {
                "id": "calc:0",
                "name": "calc",
                "arguments": {"x": 1},
            }
        ],
        "finish_reason": "tool_calls",
    }
    assert serving.tokenizer.decode_kwargs == {
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
    }


@pytest.mark.asyncio
async def test_streaming_matches_full_semantics_and_isolates_choice_state():
    """【测试场景】：多 Candidate (n=2) 流式与非流式语义等价性及分支状态隔离。

    【背景与目的】：
    同一请求返回两个输出分支：分支 A 仅含思考与回答，分支 B 还包含工具调用。
    验证流式与非流式结果逐字段完全一致，且不同 choice 分支间状态互不串扰。
    """
    serving = kimi._make_serving()
    first = kimi._message_tokens(serving.tokenizer, "reason-a", "answer-a")
    second = kimi._message_tokens(
        serving.tokenizer, "reason-b", "answer-b", tool=True
    )

    expected = {}
    for index, token_ids in enumerate((first, second)):
        response = await serving._chat_completion_full_generator(
            [(kimi.OkStatus(), kimi.Output([token_ids]), kimi.Timing())],
            f"chatcmpl-full-{index}",
            "test",
            kimi._request(),
            [{"role": "user", "content": "calculate"}],
            serving.tokenizer,
            [3],
        )
        expected[index] = kimi._message_semantics(
            response.choices[0].message, response.choices[0].finish_reason
        )

    async def outputs():
        yield kimi.Output([first, second])

    stream_request = kimi._request(stream=True, n=2)
    chunks = [
        chunk
        async for chunk in serving._chat_completion_stream_generator(
            outputs(),
            "chatcmpl-stream",
            "test",
            serving.tokenizer,
            False,
            stream_request,
            stream_request.messages,
            [3],
            kimi.Timing(),
        )
    ]

    actual = kimi._stream_semantics(chunks, num_choices=2)
    assert actual == expected
    assert serving.tokenizer.decode_kwargs == {
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
    }
    assert all(
        "<|" not in value["reasoning"] + value["content"]
        for value in actual.values()
    )


@pytest.mark.asyncio
async def test_tool_choice_none_bypasses_automatic_tool_parser(monkeypatch):
    """【测试场景】：tool_choice="none" 禁用工具调用时完全绕过工具解析器。

    【背景与目的】：
    即使模型输出中包含工具调用文本，当请求显式指定 `tool_choice="none"` 时，
    验证预处理与响应生成阶段均完全绕过 ToolParser，保留思考和正文，丢弃工具调用并以 stop 结束。
    """
    serving = kimi._make_serving()

    def fail_if_called(*args, **kwargs):
        del args, kwargs
        raise AssertionError("automatic tool parser must be bypassed")

    monkeypatch.setattr(serving.tool_parser, "adjust_request", fail_if_called)
    monkeypatch.setattr(serving.tool_parser, "extract_tool_calls", fail_if_called)
    request = kimi._request(tool_choice="none")
    token_ids = kimi._message_tokens(
        serving.tokenizer, "reason", "answer", tool=True
    )

    await serving._preprocess_chat(
        request,
        serving.tokenizer,
        request.messages,
        chat_template=None,
        chat_template_content_format="auto",
        tool_dicts=kimi.TOOLS,
        chat_template_kwargs=None,
        tool_parser=serving.tool_parser,
    )
    response = await serving._chat_completion_full_generator(
        [(kimi.OkStatus(), kimi.Output([token_ids]), kimi.Timing())],
        "chatcmpl-none",
        "test",
        request,
        request.messages,
        serving.tokenizer,
        [3],
    )

    choice = response.choices[0]
    assert choice.message.reasoning_content == "reason"
    assert choice.message.content == "answer"
    assert choice.message.tool_calls == []
    assert choice.finish_reason == "stop"


@pytest.mark.asyncio
async def test_protocol_tool_history_is_reusable_and_template_copy_is_independent():
    """【测试场景】：Kimi-K3 工具历史消息可重入预处理且深拷贝相互独立。

    【背景与目的】：
    对话历史中包含 `content=None` 的工具调用与对应的工具返回消息（calc:0）。
    验证：
    1. 同一请求连续执行多次预处理生成一致的模板结构；
    2. 模板副本中补全工具名称和序号；
    3. 清空副本不污染原请求中的消息列表，避免重试污染历史。
    """
    s = kimi._make_serving()
    req = kimi.request(messages=[{'role': 'user', 'content': 'calculate'},
        {'role': 'assistant', 'content': None, 'tool_calls': [
            {'type': 'function', 'id': 'calc:0', 'function': {'name': 'calc', 'arguments': '{"x":1}'}}]},
        {'role': 'tool', 'tool_call_id': 'calc:0', 'content': '1'}])
    await kimi.preprocess(s, req)
    first = copy.deepcopy(s.tokenizer.template_conversation)
    await kimi.preprocess(s, req)
    assert s.tokenizer.template_conversation == first
    assert first[2]['index'] == 1 and first[2]['tool'] == 'calc'
    assert req.messages[1]['content'] is None
    assert len(req.messages[1]['tool_calls']) == 1
    s.tokenizer.template_conversation[1]['tool_calls'].clear()
    assert len(req.messages[1]['tool_calls']) == 1


@pytest.mark.asyncio
async def test_direct_ids_obey_truncation_and_input_limit():
    """【测试场景】：Kimi-K3 直传 Token IDs 遵守截断配置与最大上下文限制。

    【背景与目的】：
    模板固定返回 [7, 8, 9] 三个 token，引擎上下文上限设为 2。
    验证指定截断长度 2 时正确保留末尾 [8, 9]；取消截断时正确抛出超长错误。
    """
    s = kimi._make_serving()
    s.llm_server.engine_args.max_token_len = 2
    req = kimi.request(truncate_prompt_tokens=2)
    _, _, prompts = await kimi.preprocess(s, req)
    assert prompts[0]['prompt_token_ids'] == [8, 9]
    req.truncate_prompt_tokens = None
    with pytest.raises(ValueError, match='maximum context length'):
        await kimi.preprocess(s, req)


@pytest.mark.asyncio
@pytest.mark.parametrize('kwargs,expected', [
    ({'reasoning_effort': 'none'}, False),
    ({'reasoning_effort': 'none', 'thinking': True}, True),
    ({'reasoning_effort': 'none', 'enable_thinking': True}, True),
    ({'thinking': False}, False), ({}, True),
])
async def test_thinking_normalization_matches_template_parser_and_grammar(kwargs, expected):
    """【测试场景】：思考开关归一化在模板编码、推理解析器与引导文法间的一致性。

    【背景与目的】：
    测试默认值、reasoning_effort='none' 与显式 thinking 开关冲突矩阵。
    验证各模块统一采用同一判定标准，显式开关优先级最高。
    """
    s = kimi._make_serving()
    req = kimi.request(tools=kimi.TOOLS, chat_template_kwargs=kwargs)
    await kimi.preprocess(s, req)
    assert s.tokenizer.template_kwargs.get('thinking', True) is expected
    assert get_enable_thinking_from_request(req, 'kimi_k3') is expected
    tag = build_model_tool_structural_tag(req, tool_parser_name='kimi_k3',
        reasoning_parser_name='kimi_k3', enable_auto_tool_choice=True)
    assert ('"end":"<|close|>think<|sep|>"' in tag) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize('choice,strict,tool', [
    ('none', False, False), ('auto', False, False), ('auto', True, False),
    ('auto', True, True), ('required', True, True),
    ({'type': 'function', 'function': {'name': 'calc'}}, True, True),
])
@pytest.mark.parametrize('thinking', [False, True])
@pytest.mark.parametrize('chunk_size', [1, 7, 10000])
async def test_full_and_streaming_match_without_duplicate_final_snapshot(choice, strict, tool, thinking, chunk_size):
    """【测试场景】：全组合策略矩阵下非流式与流式切片解析的一致性与无多余快照触发。

    【背景与目的】：
    遍历工具选择策略（none/auto/required/named）、strict 标志、thinking 开关以及不同流式 chunk 大小（1/7/10000）。
    验证：流式输入的最后一个完整快照只送一次，不依赖额外的空包触发，所有字段（reasoning/content/tools）与完整响应严格一致。
    """
    s = kimi._make_serving()
    req = kimi.request(tools=copy.deepcopy(kimi.TOOLS), tool_choice=choice,
                  chat_template_kwargs={'thinking': thinking})
    req.tools[0].function.strict = strict
    req.skip_special_tokens = False
    ids = kimi._message_tokens(s.tokenizer, 'reason', 'answer', tool=tool)
    if not thinking:
        ids = ids[len(kimi._ordinary('reason') + kimi._tag('close', 'think', s.tokenizer)):]
    response = await kimi.full(s, req, [ids])
    expected = kimi._message_semantics(response.choices[0].message, response.choices[0].finish_reason)
    assert expected['content'] == 'answer'
    assert expected['reasoning'] == ('reason' if thinking else '')
    snapshots = [[ids[:end]] for end in range(chunk_size, len(ids), chunk_size)] + [[ids]]
    req.stream = True
    assert (await kimi.stream(s, req, snapshots))[0] == expected


@pytest.mark.asyncio
async def test_truncated_implicit_reasoning_agrees_in_full_and_streaming():
    """【测试场景】：Prompt 预填思考头且模型输出截断（未闭合思考标签）时的思考内容保留。

    【背景与目的】：
    模型仅生成了未闭合的思考内容即提前结束（没有闭合标签与正式回答）。
    验证非流式与流式均能完整保留该段思考内容放入 reasoning_content，正文为空，不丢失任何思考文本。
    """
    s = kimi._make_serving()
    req = kimi.request(max_completion_tokens=20)
    ids = kimi._ordinary('unfinished reasoning')
    response = await kimi.full(s, req, [ids])
    msg = response.choices[0].message
    assert msg.reasoning_content == 'unfinished reasoning'
    assert not msg.content
    req.stream = True
    result = (await kimi.stream(s, req, [[ids[:end]] for end in range(1, len(ids) + 1)]))[0]
    assert result['reasoning'] == msg.reasoning_content
    assert result['content'] == ''


@pytest.mark.asyncio
async def test_chat_entrypoint_keeps_history_and_applies_thinking_and_truncation():
    """【测试场景】：ChatCompletion 端到端入口参数协同（保留工具历史、截断 Prompt 与关闭思考）。

    【背景与目的】：
    从服务入口发起包含历史工具调用结果的复杂请求，同时关闭思考并限制上下文长度。
    验证底层引擎实际接收到的 token 序列被正确截断，采样配置关闭思考，且会话历史完好保留。
    """
    tokenizer = kimi.FakeTokenizer()
    received = []

    async def generate(request_dict, **_kwargs):
        received.append(request_dict)
        return kimi.OkStatus(), kimi.Output([kimi._ordinary('ok')]), kimi.Timing()

    from openaiapi.serving_chat import KsanaOpenAIServingChat
    s = KsanaOpenAIServingChat(SimpleNamespace(tokenizer=tokenizer,
        engine_args=SimpleNamespace(trust_remote_code=True, served_model_name='test', max_token_len=4096),
        model=SimpleNamespace(generate=generate)),
        OpenAIConfig(tool_call_parser='kimi_k3', reasoning_parser='kimi_k3', enable_auto_tool_choice=True),
        chat_template_content_format='auto')
    req = kimi.request(tools=kimi.TOOLS, truncate_prompt_tokens=2, chat_template_kwargs={'reasoning_effort': 'none'},
        messages=[{'role': 'user', 'content': 'calculate'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'calc:0', 'type': 'function', 'function': {'name': 'calc', 'arguments': '{"x":1}'}}]},
            {'role': 'tool', 'tool_call_id': 'calc:0', 'content': '1'}])
    response = await s.create_chat_completion(req)
    assert response.choices[0].message.content == 'ok'
    assert received[0]['input_tokens'] == [8, 9]
    assert received[0]['sampling_config']['enable_thinking'] is False
    assert tokenizer.template_conversation[2]['tool'] == 'calc'
    assert len(req.messages[1]['tool_calls']) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('choice', ['none', 'auto'])
async def test_whitespace_marker_headers_are_buffered(choice):
    """【测试场景】：协议通道标签内含空格（如 ' think '、' response '）时的流式缓冲与清洗。

    【背景与目的】：
    模型输出了带空格的协议控制标签，分多次 token 逐步送入流式解析器。
    验证流式缓冲机制能正确容忍标签头中的空格，正确切分通道，向客户端只吐出纯净文本。
    """
    s = kimi._make_serving()
    req = kimi.request(tools=kimi.TOOLS, tool_choice=choice, stream=True)
    req.skip_special_tokens = False
    ids = (kimi._ordinary('reason') + kimi._tag('close', ' think ', s.tokenizer)
        + kimi._tag('open', ' response ', s.tokenizer) + kimi._ordinary('answer')
        + kimi._tag('close', ' response ', s.tokenizer) + kimi._tag('close', 'message', s.tokenizer))
    result = (await kimi.stream(s, req, [[ids[:end]] for end in range(1, len(ids) + 1)]))[0]
    assert result['reasoning'] == 'reason'
    assert result['content'] == 'answer'


@pytest.mark.asyncio
async def test_partial_think_control_at_eos_does_not_leak():
    """【测试场景】：模型在思考结束标签尚未输出完整时提前结束生成 (EOS) 的防泄漏校验。

    【背景与目的】：
    生成文本在 `<|close|>thi` 处截断（思考闭合标签未写完）。
    验证服务端在结束时不把残缺的控制标签当作思考正文吐出，防范内部标签碎片泄漏。
    """
    s = kimi._make_serving()
    req = kimi.request()
    req.skip_special_tokens = False
    ids = kimi._ordinary('reason') + [s.tokenizer.controls[kimi.CLOSE_TOKEN]] + kimi._ordinary('thi')
    response = await kimi.full(s, req, [ids])
    assert response.choices[0].message.reasoning_content == 'reason'
    req.stream = True
    result = (await kimi.stream(s, req, [[ids]]))[0]
    assert result['reasoning'] == 'reason'


@pytest.mark.asyncio
@pytest.mark.parametrize('chunk_size', [1, 7, 10000])
@pytest.mark.parametrize('choice', ['none', 'auto'])
@pytest.mark.parametrize('separator', ['<|close|>think', ''])
async def test_sglang_response_channel_recovers_missing_think_close(chunk_size, choice, separator):
    """【测试场景】：思考结束标签缺失或损坏时，借助回答起始标签 `<|open|>response<|sep|>` 自动恢复边界。

    【背景与目的】：
    模型输出了思考内容，但思考结束标签缺失或不完整，紧接着输出了回答起始标签。
    验证解析器能够依据后置回答标签准确划定思考与回答的边界，确保回答文本不被错归入思考通道。
    """
    s = kimi._make_serving()
    req = kimi.request(tools=kimi.TOOLS, tool_choice=choice)
    req.skip_special_tokens = False
    text = ('reason' + separator + '<|open|>response<|sep|>answer'
            '<|close|>response<|sep|><|close|>message<|sep|>')
    ids = s.tokenizer.encode(text)
    response = await kimi.full(s, req, [ids])
    assert response.choices[0].message.reasoning_content == 'reason'
    assert response.choices[0].message.content == 'answer'
    req.stream = True
    snapshots = [[ids[:end]] for end in range(chunk_size, len(ids), chunk_size)] + [[ids]]
    result = (await kimi.stream(s, req, snapshots))[0]
    assert result['reasoning'] == 'reason'
    assert result['content'] == 'answer'


@pytest.mark.asyncio
@pytest.mark.parametrize('chunk_size', [1, 7, 10000])
async def test_sglang_skipped_think_recovers_answer(chunk_size):
    """【测试场景】：模型跳过思考通道直接输出正式回答时的通道自愈。

    【背景与目的】：
    Prompt 虽预填了思考引导，但模型直接开始输出正式回答文本，仅在结尾闭合 response 标签。
    验证非流式与流式均能正确恢复完整回答，避免因通道缺失导致整段回答丢失。
    """
    s = kimi._make_serving()
    req = kimi.request(tools=kimi.TOOLS)
    req.skip_special_tokens = False
    ids = s.tokenizer.encode('answer<|close|>response<|sep|><|close|>message<|sep|>')
    response = await kimi.full(s, req, [ids])
    assert response.choices[0].message.reasoning_content is None
    assert response.choices[0].message.content == 'answer'
    req.stream = True
    snapshots = [[ids[:end]] for end in range(chunk_size, len(ids), chunk_size)] + [[ids]]
    result = (await kimi.stream(s, req, snapshots))[0]
    assert result['content'] == 'answer'
    # 回答结束标签出现前，answer 的部分文字可能已作为思考发出，无法撤回；只能检查它仍是 answer 的前缀。
    assert 'answer'.startswith(result['reasoning'])


@pytest.mark.asyncio
@pytest.mark.parametrize('choice', ['none', 'auto'])
@pytest.mark.parametrize('suffix,expected', [('<', '<'), ('<3', '<3'), ('<|open|>', '')])
async def test_stream_end_flushes_text_but_drops_unfinished_control(choice, suffix, expected):
    """【测试场景】：流式生成终止时，常规标点/文本安全释放，残缺控制标签安全丢弃。

    【背景与目的】：
    回答末尾分别遗留 `<`、`<3`（属于正常文本）或 `<|open|>`（属于残缺协议前缀）。
    验证结束时正常文本被完整 flush，而残缺控制标签被安全丢弃。
    """
    s = kimi._make_serving()
    req = kimi.request(tools=kimi.TOOLS, tool_choice=choice)
    req.skip_special_tokens = False
    ids = s.tokenizer.encode('<|close|>think<|sep|><|open|>response<|sep|>answer ' + suffix)
    response = await kimi.full(s, req, [ids])
    assert response.choices[0].message.content == 'answer ' + expected
    req.stream = True
    result = (await kimi.stream(s, req, [[ids[:end]] for end in range(1, len(ids) + 1)]))[0]
    assert result['content'] == 'answer ' + expected


@pytest.mark.asyncio
@pytest.mark.parametrize('declare_tools', [False, True])
@pytest.mark.parametrize('thinking', [False, True])
@pytest.mark.parametrize('chunk_size', [1, 7, 10000])
@pytest.mark.parametrize('ending', ['complete', 'truncated'])
async def test_unparsed_tools_channel_never_reaches_content(
    declare_tools, thinking, chunk_size, ending, monkeypatch,
):
    """【测试场景】：tool_choice="none" 禁用工具时，模型私自生成的工具通道绝不泄漏到正文中。

    【背景与目的】：
    在各种思考开关、参数截断和分片大小组合下，当客户端禁用工具时，模型意外输出的工具通道
    会被服务层静默剥离，既不向客户端泄漏任何工具调用，也不将工具原始文本混入 content。
    """
    s = kimi._make_serving()
    req = kimi.request(tools=kimi.TOOLS if declare_tools else None, tool_choice='none',
                  chat_template_kwargs={'thinking': thinking})
    await kimi.preprocess(s, req)

    def unexpected_tool_parser(*_args, **_kwargs):
        raise AssertionError('tool_choice=none must not invoke the tool parser')

    monkeypatch.setattr(s.tool_parser, 'extract_tool_calls', unexpected_tool_parser)
    monkeypatch.setattr(s.tool_parser, 'extract_tool_calls_streaming', unexpected_tool_parser)
    ids = kimi._message_tokens(s.tokenizer, 'reason', 'answer', tool=True)
    if not thinking:
        ids = ids[len(kimi._ordinary('reason') + kimi._tag('close', 'think', s.tokenizer)):]
    if ending == 'truncated':
        # 停在参数值之后，只留下关闭 token，参数、工具通道和消息的结束标签都没有写完整。
        argument_close = kimi._tag('close', 'argument', s.tokenizer)
        stop = next(i for i in range(len(ids)) if ids[i:i + len(argument_close)] == argument_close)
        ids = ids[:stop] + [s.tokenizer.controls[kimi.CLOSE_TOKEN]]
    response = await kimi.full(s, req, [ids])
    expected = kimi._message_semantics(response.choices[0].message, response.choices[0].finish_reason)
    assert expected == {'reasoning': 'reason' if thinking else '', 'content': 'answer',
                        'tools': [], 'finish_reason': 'stop'}
    req.stream = True
    snapshots = [[ids[:end]] for end in range(chunk_size, len(ids), chunk_size)] + [[ids]]
    assert (await kimi.stream(s, req, snapshots))[0] == expected


@pytest.mark.asyncio
async def test_skipped_think_unrequested_tool_suffix_is_not_flushed():
    """【测试场景】：无思考且禁用工具模式下，截断的工具通道碎片在流式结束时不被误 flush。

    【背景与目的】：
    模型在 answer 后进入未请求的 tools 通道并截断于 `secret<`。
    验证流式结束时不会把属于未请求工具通道的文本碎片释放给客户端。
    """
    s = kimi._make_serving()
    req = kimi.request(tool_choice='none', stream=True)
    req.skip_special_tokens = False
    ids = s.tokenizer.encode(
        'answer<|close|>response<|sep|><|open|>tools<|sep|>secret<')
    result = (await kimi.stream(s, req, [[ids[:end]] for end in range(1, len(ids) + 1)]))[0]
    assert result['content'] == 'answer'
    assert result['tools'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('enable_auto_tool_choice', [False, True])
async def test_chat_entrypoint_suppresses_unrequested_tools(enable_auto_tool_choice):
    """【测试场景】：端到端入口在 tool_choice="none" 时严格压制模型意外生成的工具调用。

    【背景与目的】：
    验证从 HTTP 服务入口进入时，无论全局 auto 开关是否打开，本次请求的 none 策略始终起效，
    底层的协议特殊 token 保证不向客户端暴露。
    """
    from openaiapi.serving_chat import KsanaOpenAIServingChat

    tokenizer = kimi.FakeTokenizer()
    ids = kimi._message_tokens(tokenizer, 'reason', 'answer', tool=True)

    async def generate(request_dict, **_kwargs):
        assert request_dict['sampling_config']['skip_special_tokens'] is False

        async def output():
            for end in range(1, len(ids) + 1):
                yield kimi.Output([ids[:end]])

        return kimi.OkStatus(), output(), kimi.Timing()

    serving = KsanaOpenAIServingChat(SimpleNamespace(tokenizer=tokenizer,
        engine_args=SimpleNamespace(trust_remote_code=True, served_model_name='test', max_token_len=4096),
        model=SimpleNamespace(generate=generate)),
        OpenAIConfig(tool_call_parser='kimi_k3', reasoning_parser='kimi_k3',
                     enable_auto_tool_choice=enable_auto_tool_choice),
        chat_template_content_format='auto')
    try:
        result = await serving.create_chat_completion(kimi.request(tools=kimi.TOOLS, tool_choice='none', stream=True))
        chunks = [chunk async for chunk in result]
        assert kimi._stream_semantics(chunks, 1)[0] == {
            'reasoning': 'reason', 'content': 'answer', 'tools': [], 'finish_reason': 'stop'}
    finally:
        serving._tokenizer_executor.shutdown()
