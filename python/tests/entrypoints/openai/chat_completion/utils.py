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
from openaiapi.serving_chat import KsanaOpenAIServingChat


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
    def __init__(self, text, *, cached_tokens=0, logprobs=None):
        self.output_tokens = [[ord(char) for char in text]]
        self.logprobs = logprobs
        self.prefix_cache_hit_tokens = cached_tokens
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


def make_serving(*, reasoning_parser=None, tool_parser=None):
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
    logprobs=None,
):
    return await serving._chat_completion_full_generator(
        [
            (
                status or Status(),
                Output(
                    text,
                    cached_tokens=cached_tokens,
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
