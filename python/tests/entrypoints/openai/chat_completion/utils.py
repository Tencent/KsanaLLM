# Copyright 2026 Tencent Inc.  All rights reserved.

import json
from dataclasses import dataclass
from typing import Any, List, Optional

import pytest as _pytest

from openaiapi.function_call.base_format_detector import BaseFormatDetector
from openaiapi.function_call.core_types import StreamingParseResult, ToolCallItem
from openaiapi.function_call.function_call_parser import FunctionCallParser
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest, Tool
from openaiapi.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    ReasoningParser,
    StreamingParseResult as ReasoningParseResult,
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
    def __init__(self, text, *, cached_tokens=0, embedding_cache_hit_count=0, logprobs=None):
        self.output_tokens = [[ord(char) for char in text]]
        self.logprobs = logprobs
        self.prefix_cache_hit_tokens = cached_tokens
        self.embedding_cache_hit_count = embedding_cache_hit_count
        self.input_tokens = [1, 2]
        self.finish_status = Status()


class SplitReasoningParser(BaseReasoningFormatDetector):
    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False, **_kwargs):
        super().__init__(
            think_start_token="<reason>",
            think_end_token="</reason>",
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
        )

    def detect_and_parse(self, text: str) -> ReasoningParseResult:
        reasoning, marker, content = text.partition("</reason>")
        if not marker:
            return ReasoningParseResult(normal_text=text)
        return ReasoningParseResult(
            reasoning_text=reasoning.removeprefix("<reason>"),
            normal_text=content,
        )

    def parse_streaming_increment(self, new_text: str) -> ReasoningParseResult:
        return self.detect_and_parse(new_text)


class RecordingToolParser(BaseFormatDetector):
    received: List[str] = []

    def has_tool_call(self, text: str) -> bool:
        return text.endswith("|call")

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        del tools
        type(self).received.append(text)
        if not text.endswith("|call"):
            return StreamingParseResult(normal_text=text)
        return StreamingParseResult(
            normal_text=text.removesuffix("|call"),
            calls=[
                ToolCallItem(
                    tool_index=0,
                    name="get_weather",
                    parameters=json.dumps({"city": "Tokyo"}),
                )
            ],
        )

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        return self.detect_and_parse(new_text, tools)

    def structure_info(self):
        return lambda _name: None


_REGISTERED_TEST_TOOL_KEYS: set[str] = set()
_REGISTERED_TEST_REASONING_KEYS: set[str] = set()


def _register_test_detector(registry: dict, cls_or_name: Any) -> Optional[str]:
    if cls_or_name is None:
        return None
    if isinstance(cls_or_name, str):
        return cls_or_name
    for name, registered in registry.items():
        if registered is cls_or_name:
            return name
    name = f"test_{cls_or_name.__module__}.{cls_or_name.__qualname__}".lower()
    registry[name] = cls_or_name
    if registry is FunctionCallParser.ToolCallParserEnum:
        _REGISTERED_TEST_TOOL_KEYS.add(name)
    elif registry is ReasoningParser.DetectorMap:
        _REGISTERED_TEST_REASONING_KEYS.add(name)
    return name


def cleanup_test_detectors() -> None:
    for key in list(_REGISTERED_TEST_TOOL_KEYS):
        FunctionCallParser.ToolCallParserEnum.pop(key, None)
        _REGISTERED_TEST_TOOL_KEYS.discard(key)
    for key in list(_REGISTERED_TEST_REASONING_KEYS):
        ReasoningParser.DetectorMap.pop(key, None)
        _REGISTERED_TEST_REASONING_KEYS.discard(key)


@_pytest.fixture(autouse=True)
def cleanup_test_parser_registries():
    yield
    cleanup_test_detectors()


def make_serving(*, reasoning_parser=None, tool_parser=None):
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.tokenizer = FakeTokenizer()
    tool_name = _register_test_detector(FunctionCallParser.ToolCallParserEnum, tool_parser)
    reasoning_name = _register_test_detector(ReasoningParser.DetectorMap, reasoning_parser)
    serving.config = OpenAIConfig(
        tool_call_parser=tool_name,
        reasoning_parser=reasoning_name,
        enable_auto_tool_choice=tool_name is not None,
    )
    serving.reasoning_parser_name = reasoning_name
    serving.tool_call_parser_name = tool_name
    serving.response_role = "assistant"
    serving.tool_call_id_type = "random"
    serving.use_deepseek_v32_encoding = False
    serving.use_deepseek_v4_encoding = False
    serving.use_deepseek_v41_encoding = False
    serving.use_kimi_k3_encoding = False
    serving._init_chat_encoding()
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
    return await serving._build_chat_response(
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
