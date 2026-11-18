# Copyright 2026 Tencent Inc.  All rights reserved.

from __future__ import annotations

import json
from types import SimpleNamespace

from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.serving_chat import KsanaOpenAIServingChat

from .utils import Status as OkStatus
from .utils import Timing, make_serving_v2


OPEN_TOKEN = "<|open|>"
CLOSE_TOKEN = "<|close|>"
SEP_TOKEN = "<|sep|>"
END_OF_MSG_TOKEN = "<|end_of_msg|>"


class FakeTokenizer:
    """用固定 ID 表示控制 token，用字符编码表示普通文字，便于精确构造截断位置。

    例如 '<|close|>think<|sep|>' 的首尾各占一个 token，think 则占五个；不模拟真实词表。
    模板调用仅记录输入并返回 [7, 8, 9]，供检查参数传递、截断和长度限制。
    """
    controls = {
        OPEN_TOKEN: 100_001,
        CLOSE_TOKEN: 100_002,
        SEP_TOKEN: 100_003,
        END_OF_MSG_TOKEN: 100_004,
    }

    def __init__(self):
        self.template_conversation = None
        self.template_kwargs = None

    def get_vocab(self):
        return dict(self.controls)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        result = []
        cursor = 0
        while cursor < len(text):
            for surface, token_id in self.controls.items():
                if text.startswith(surface, cursor):
                    result.append(token_id)
                    cursor += len(surface)
                    break
            else:
                result.append(ord(text[cursor]))
                cursor += 1
        return result

    def decode(
        self,
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
        spaces_between_special_tokens=True,
    ):
        del clean_up_tokenization_spaces
        self.decode_kwargs = {
            "skip_special_tokens": skip_special_tokens,
            "spaces_between_special_tokens": spaces_between_special_tokens,
        }
        surfaces = {token_id: text for text, token_id in self.controls.items()}
        return "".join(
            ""
            if skip_special_tokens and token_id in surfaces
            else surfaces.get(token_id, chr(token_id))
            for token_id in token_ids
        )

    def apply_chat_template(self, conversation, **kwargs):
        self.template_conversation = conversation
        self.template_kwargs = kwargs
        return [7, 8, 9]


def _ordinary(text):
    return [ord(char) for char in text]


def _tag(kind, header, tokenizer):
    control = OPEN_TOKEN if kind == "open" else CLOSE_TOKEN
    return tokenizer.encode(control) + _ordinary(header) + tokenizer.encode(SEP_TOKEN)


def _message_tokens(tokenizer, reasoning, content, *, tool=False):
    """构造模型输出：思考正文 -> 思考结束 -> 回答通道 -> 可选工具调用 -> 消息结束。

    思考起始标签视为已放入提示词，不包含在生成结果中；tool=True 时追加 calc(x=1)。
    """
    token_ids = _ordinary(reasoning)
    token_ids += _tag("close", "think", tokenizer)
    token_ids += _tag("open", "response", tokenizer)
    token_ids += _ordinary(content)
    token_ids += _tag("close", "response", tokenizer)
    if tool:
        token_ids += _tag("open", "tools", tokenizer)
        token_ids += _tag("open", 'call tool="calc" index="1"', tokenizer)
        token_ids += _tag(
            "open", 'argument key="x" type="number"', tokenizer
        )
        token_ids += _ordinary("1")
        token_ids += _tag("close", "argument", tokenizer)
        token_ids += _tag("close", "call", tokenizer)
        token_ids += _tag("close", "tools", tokenizer)
    token_ids += _tag("close", "message", tokenizer)
    token_ids += tokenizer.encode(END_OF_MSG_TOKEN)
    return token_ids


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calc",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "number"}},
                "required": ["x"],
                "additionalProperties": False,
            },
        },
    }
]


class Output:
    """代替一次引擎输出；choices 的每一项是一条候选回答截至当前的完整 token 序列，不是增量。"""
    def __init__(self, choices):
        self.output_tokens = choices
        self.logprobs = None
        self.prefix_cache_hit_tokens = 0
        self.input_tokens = [1, 2]
        self.finish_status = OkStatus()


def _make_serving(impl="v1", *, enable_auto_tool_choice=True):
    """装配真实 Serving 逻辑及 Kimi 解析器，使用假分词器和引擎配置，不加载模型或启动服务。"""
    tokenizer = FakeTokenizer()
    if impl == "v2":
        return make_serving_v2(tokenizer, tool_call_parser="kimi_k3", reasoning_parser_name="kimi_k3",
                               enable_auto_tool_choice=enable_auto_tool_choice, model_name="test")
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.tokenizer = tokenizer
    serving.config = OpenAIConfig(
        tool_call_parser="kimi_k3",
        reasoning_parser="kimi_k3",
        enable_auto_tool_choice=True,
    )
    serving.llm_server = SimpleNamespace(
        engine_args=SimpleNamespace(trust_remote_code=True, max_token_len=4096)
    )
    serving.response_role = "assistant"
    serving.tool_call_id_type = "random"
    serving.use_deepseek_v32_encoding = False
    serving.use_deepseek_v4_encoding = False
    serving.use_deepseek_v41_encoding = False
    serving.use_kimi_k3_encoding = False
    serving._init_parsers()
    return serving


def _request(*, stream=False, n=1, tool_choice="auto"):
    """构造可直接交给响应生成器的请求，预先保留解析控制标签所需的特殊 token。"""
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "calculate"}],
        tools=TOOLS,
        tool_choice=tool_choice,
        stream=stream,
        n=n,
    )
    request.skip_special_tokens = False
    request.spaces_between_special_tokens = False
    return request


def _message_semantics(message, finish_reason):
    """取出非流式结果的思考、回答、工具及结束原因，忽略响应 ID、时间等非对比字段。"""
    return {
        "reasoning": message.reasoning_content or "",
        "content": message.content or "",
        "tools": [
            {
                "id": call.id,
                "name": call.function.name,
                "arguments": json.loads(call.function.arguments),
            }
            for call in (message.tool_calls or [])
        ],
        "finish_reason": finish_reason,
    }


def _stream_semantics(chunks, num_choices):
    """把真实 Serving 发出的 SSE 增量按候选回答编号、工具编号分别拼回完整结果。

    文本原样累加，不替解析器清理标签或空白；工具参数先拼完所有片段，再作为 JSON 解析。
    返回字段与 _message_semantics 对齐，供流式与非流式结果直接比较。
    """
    values = {
        index: {
            "reasoning": "",
            "content": "",
            "tools": [],
            "finish_reason": None,
        }
        for index in range(num_choices)
    }
    for chunk in chunks:
        if not chunk.startswith("data: {"):
            continue
        payload = json.loads(chunk.removeprefix("data: ").strip())
        for choice in payload["choices"]:
            value = values[choice["index"]]
            delta = choice["delta"]
            value["reasoning"] += delta.get("reasoning_content") or ""
            value["content"] += delta.get("content") or ""
            for tool_call in delta.get("tool_calls") or []:
                while len(value["tools"]) <= tool_call["index"]:
                    value["tools"].append(
                        {"id": "", "name": "", "arguments_text": ""}
                    )
                accumulated = value["tools"][tool_call["index"]]
                accumulated["id"] = tool_call.get("id") or accumulated["id"]
                function = tool_call.get("function") or {}
                accumulated["name"] += function.get("name") or ""
                accumulated["arguments_text"] += function.get("arguments") or ""
            if choice.get("finish_reason") is not None:
                value["finish_reason"] = choice["finish_reason"]

    for value in values.values():
        value["tools"] = [
            {
                "id": tool["id"],
                "name": tool["name"],
                "arguments": json.loads(tool["arguments_text"]),
            }
            for tool in value["tools"]
        ]
    return values


def is_v2(serving):
    return not isinstance(serving, KsanaOpenAIServingChat)


def tool_parser_cls(serving):
    return serving.encoding.tool_parser_cls if is_v2(serving) else serving.tool_parser


def make_entry_serving(impl, tokenizer, generate, *, enable_auto_tool_choice):
    """Serving built through its public constructor; ``generate`` stands in for the engine."""
    if impl == "v2":
        serving = make_serving_v2(tokenizer, tool_call_parser="kimi_k3", reasoning_parser_name="kimi_k3",
                                  enable_auto_tool_choice=enable_auto_tool_choice, model_name="test")
        serving.llm_server.model.generate = generate
        return serving
    server = SimpleNamespace(
        tokenizer=tokenizer, model=SimpleNamespace(generate=generate),
        engine_args=SimpleNamespace(trust_remote_code=True, served_model_name='test', max_token_len=4096))
    config = OpenAIConfig(tool_call_parser='kimi_k3', reasoning_parser='kimi_k3',
                          enable_auto_tool_choice=enable_auto_tool_choice)
    return KsanaOpenAIServingChat(server, config, chat_template_content_format='auto')


async def full(serving, request, choices):
    """将预先构造的模型 token 交给真实非流式响应生成器，跳过模型推理本身。"""
    if is_v2(serving):
        serving.llm_server.model.snapshots = [Output(choices)]
        return await serving.create_chat_completion(request.model_copy(update={"stream": False}))
    return await serving._chat_completion_full_generator(
        [(OkStatus(), Output(choices), Timing())], 'review-full', 'test',
        request, request.messages, serving.tokenizer, [3])


async def stream_chunks(serving, request, snapshots):
    """依次送入引擎的累计快照，返回真实流式响应的 SSE 字符串。

    单候选分两步生成 [a, b] 时，应传 [[[a]], [[a, b]]]，不是 [[[a]], [[b]]]。
    """
    if is_v2(serving):
        serving.llm_server.model.snapshots = [Output(choices) for choices in snapshots]
        result = await serving.create_chat_completion(request.model_copy(update={"stream": True}))
        return [chunk async for chunk in result]

    async def outputs():
        for choices in snapshots:
            yield Output(choices)
    return [chunk async for chunk in serving._chat_completion_stream_generator(
        outputs(), 'review-stream', 'test', serving.tokenizer, False, request,
        request.messages, [3], Timing())]


async def stream(serving, request, snapshots):
    """依次送入引擎的累计快照，再收集并拼接真实流式响应。"""
    return _stream_semantics(await stream_chunks(serving, request, snapshots), request.n or 1)


def request(**kwargs):
    data = dict(model='test', messages=[{'role': 'user', 'content': 'calculate'}])
    data.update(kwargs)
    return ChatCompletionRequest.model_validate_json(json.dumps(data))


async def preprocess(serving, req):
    """走真实请求预处理，让模板参数、历史消息和提示词截断逻辑参与测试。"""
    return await serving._preprocess_chat(
        req, serving.tokenizer, req.messages, chat_template=None,
        chat_template_content_format='auto', tool_parser=tool_parser_cls(serving),
        chat_template_kwargs=req.chat_template_kwargs,
        truncate_prompt_tokens=req.truncate_prompt_tokens)


def call_tokens(tokenizer, index=1, value='1', kind='number'):
    """只构造 calc 的一次调用及参数 x，不包裹 tools 通道；默认内容为编号 1 的 calc(x=1)。"""
    return (_tag('open', f'call tool="calc" index="{index}"', tokenizer)
            + _tag('open', f'argument key="x" type="{kind}"', tokenizer)
            + _ordinary(value) + _tag('close', 'argument', tokenizer)
            + _tag('close', 'call', tokenizer))
