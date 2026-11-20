# Copyright 2026 Tencent Inc.  All rights reserved.

import json
from dataclasses import dataclass

from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from openaiapi.reasoning import ReasoningParser, ReasoningParserManager
from openaiapi.serving_chat import KsanaOpenAIServingChat
from openaiapi.tool_parsers import ToolParser, ToolParserManager


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
    },
}


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(char) for char in text]

    def decode(self, token_ids, skip_special_tokens=False, spaces_between_special_tokens=True):
        del skip_special_tokens, spaces_between_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)


class Status:
    def __init__(self, ok=True, message=""):
        self._ok = ok
        self._message = message

    def OK(self):  # pylint: disable=invalid-name
        return self._ok

    def GetMessage(self):  # pylint: disable=invalid-name
        return self._message


@dataclass
class Timing:
    preprocess_time_ms: float = 0
    waiting_time_ms: float = 0
    encoder_time_ms: float = 0
    encoder_send_time_ms: float = 0
    encoder_queue_time_ms: float = 0
    encoder_encode_time_ms: float = 0
    encoder_recv_time_ms: float = 0


class Output:
    def __init__(self, text, *, cached_tokens=0, embedding_cache_hit_count=0, logprobs=None):
        self.output_tokens = [[ord(char) for char in text]]
        self.logprobs = logprobs
        self.prefix_cache_hit_tokens = cached_tokens
        self.embedding_cache_hit_count = embedding_cache_hit_count
        self.input_tokens = [1, 2]
        self.finish_status = Status()


class SplitReasoningParser:
    def __init__(self):
        self._in_reasoning = False

    def extract_reasoning_content(self, text, request=None):
        del request
        reasoning, marker, content = text.partition("</reason>")
        if not marker:
            return None, text
        return reasoning.removeprefix("<reason>"), content


class RecordingToolParser:
    structural_tag_model = None
    received = []

    def __init__(self):
        self.model_structural_tag_enabled = False

    def extract_tool_calls(self, model_output, request):
        type(self).received.append((model_output, request))
        if not model_output.endswith("|call"):
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content="parser fallback",
            )
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=[
                ToolCall(
                    id="parser-call-id",
                    function=FunctionCall(
                        name="get_weather",
                        arguments=json.dumps({"city": "Tokyo"}),
                    ),
                )
            ],
            content=model_output.removesuffix("|call"),
        )


# Both Chat Completions implementations; serving tests take an ``impl`` parameter.
IMPLS = ("v1", "v2")


def registered_name(manager, base, parser_cls):
    """Registry name for a parser class; test doubles are registered under a test-only name."""
    registry = manager.tool_parsers if manager is ToolParserManager else manager.reasoning_parsers
    for name, registered in registry.items():
        if registered is parser_cls:
            return name
    module = parser_cls if issubclass(parser_cls, base) else type(parser_cls.__name__, (parser_cls, base), {})
    name = f"test_{parser_cls.__module__}.{parser_cls.__qualname__}"
    manager.register_module(name, module=module)
    return name


def make_serving_v2(tokenizer, *, reasoning_parser=None, tool_parser=None, enable_auto_tool_choice=None,
                    tool_call_parser=None, reasoning_parser_name=None, model_name="test-model", render=True):
    """KsanaOpenAIServingChatV2 over a fake engine; ``serving.llm_server.model.outputs`` feeds it."""
    from types import SimpleNamespace
    from openaiapi.encodings import ChatEncodingManager
    from openaiapi.serving_chat_v2 import KsanaOpenAIServingChatV2

    tool_call_parser = tool_call_parser or (
        registered_name(ToolParserManager, ToolParser, tool_parser) if tool_parser else None)
    reasoning_parser_name = reasoning_parser_name or (
        registered_name(ReasoningParserManager, ReasoningParser, reasoning_parser) if reasoning_parser else None)
    if enable_auto_tool_choice is None:
        enable_auto_tool_choice = tool_call_parser is not None
    config = OpenAIConfig(tool_call_parser=tool_call_parser, reasoning_parser=reasoning_parser_name,
                          enable_auto_tool_choice=enable_auto_tool_choice, openai_impl="v2",
                          chat_encoding="delegating")
    engine_args = SimpleNamespace(trust_remote_code=True, served_model_name=model_name, max_token_len=4096)
    model = FakeEngine()
    server = SimpleNamespace(tokenizer=tokenizer, engine_args=engine_args, model=model)
    encoding = ChatEncodingManager.create(
        tokenizer, engine_args, chat_encoding="delegating", reasoning_parser=reasoning_parser_name,
        tool_call_parser=tool_call_parser, enable_auto_tool_choice=enable_auto_tool_choice)
    serving = KsanaOpenAIServingChatV2(server, config, encoding)
    if not render:   # HF templates need a real tokenizer; rendering is covered by openaiapi_v2/test_render.py
        async def fake_render(request):
            return request.messages, {"prompt_token_ids": [1, 2, 3]}
        serving.render = fake_render

    async def accept_any_model(request):
        del request
    serving._check_model = accept_any_model   # the corpus uses several model names
    return serving


class FakeEngine:
    """``generate`` returns the queued engine snapshots (cumulative tokens per choice)."""

    def __init__(self):
        self.snapshots = []
        self.requests = []

    async def generate(self, request_dict, req_ctx=None, streamer=False):
        del req_ctx
        self.requests.append(request_dict)
        if not streamer:
            return Status(), self.snapshots[-1], Timing()

        async def outputs():
            for snapshot in self.snapshots:
                yield snapshot
        return Status(), outputs(), Timing()


def make_serving(*, reasoning_parser=None, tool_parser=None, impl="v1"):
    if impl == "v2":
        return make_serving_v2(FakeTokenizer(), reasoning_parser=reasoning_parser, tool_parser=tool_parser,
                               render=False)
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.tokenizer = FakeTokenizer()
    serving.config = OpenAIConfig(
        enable_auto_tool_choice=tool_parser is not None,
    )
    serving.reasoning_parser = reasoning_parser
    serving.tool_parser = tool_parser
    serving.response_role = "assistant"
    serving.tool_call_id_type = "random"
    return serving


def make_request(**overrides):
    data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    data.update(overrides)
    return ChatCompletionRequest.model_validate(data)


async def full_response(
    serving,
    text,
    request,
    *,
    status=None,
    timing=None,
    prompt_tokens=3,
    cached_tokens=0,
    embedding_cache_hit_count=0,
    logprobs=None,
):
    if not isinstance(serving, KsanaOpenAIServingChat):   # v2: through the public entry point
        serving.llm_server.model.snapshots = [Output(text, cached_tokens=cached_tokens, logprobs=logprobs)]
        return await serving.create_chat_completion(request.model_copy(update={"stream": False}))
    return await serving._chat_completion_full_generator(
        [
            (
                status or Status(),
                Output(
                    text,
                    cached_tokens=cached_tokens,
                    embedding_cache_hit_count=embedding_cache_hit_count,
                    logprobs=logprobs,
                ),
                timing or Timing(),
            )
        ],
        request_id="chatcmpl-test",
        model_name="test-model",
        request=request,
        conversation=request.messages,
        tokenizer=serving.tokenizer,
        prompt_tokens_per_request=[prompt_tokens],
    )
