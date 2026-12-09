# Copyright 2026 Tencent Inc.  All rights reserved.
# Adapted from SGLang sglang/srt/entrypoints/openai/chat_encoding_adapters.py.
"""Unregistered chat encoding specs retain standard template handling; concrete
adapters load only when selected."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol

from openaiapi.function_call.parser_names import resolve_tool_call_parser_name
from openaiapi.parser.reasoning_parser_names import resolve_reasoning_parser_name

if TYPE_CHECKING:
    from openaiapi.openai_protocol import (
        ChatCompletionRequest,
        UsageInfo,
    )

EncodingBackend = Literal["builtin", "recipe"]
HistoryToolCallArguments = Literal["strict", "lenient", "as_sent"]


@dataclass(frozen=True)
class ChatOutputHooks:
    """Chat-handler policies an adapter needs, bound to one handler."""

    thinking_requested: Callable[[Any], bool]
    tool_call_parsing_active: Callable[[Any], bool]
    history_tool_calls_count: Callable[[Any], int]
    tool_call_id: Callable[[Any, int], str]
    effective_tools: Callable[[Any], list[Any]]
    split_assistant_prefix: Callable[
        [list[dict[str, Any]], Any],
        tuple[list[dict[str, Any]], Optional[str]],
    ]
    append_assistant_prefix: Callable[[list[int], str], list[int]]


class ChatWireResponse(Protocol):
    serialization_context: Optional[dict[str, Any]]
    omit_null_delta: bool
    continuous_usage: bool
    split_tool_call_opening: bool
    errors_end_choices: bool

    def response_id(self, engine_rid: str) -> str:
        ...

    def finish_reason(self, reason: Optional[str]) -> Optional[str]:
        ...

    def finalize_usage(self, usage: UsageInfo, *, cached_tokens: int) -> UsageInfo:
        ...


class ChatWire(Protocol):
    def new_response(
        self, request: ChatCompletionRequest, *, created: int
    ) -> ChatWireResponse:
        ...


class _OpenAIChatWire:
    """OpenAI's wire shape; stateless."""

    serialization_context = None
    omit_null_delta = False
    continuous_usage = True
    split_tool_call_opening = False
    errors_end_choices = False

    def new_response(self, request, *, created):
        return self

    def response_id(self, engine_rid):
        return engine_rid

    def finish_reason(self, reason):
        return reason

    def finalize_usage(self, usage, *, cached_tokens):
        return usage


OPENAI_CHAT_WIRE = _OpenAIChatWire()


class ChatEncodingAdapter(Protocol):
    collects_openai_media: bool
    history_tool_call_arguments: HistoryToolCallArguments
    renders_response_format: bool
    replaces_raw_multimodal_messages: bool
    uncounted_prompt_tokens: int
    wire: ChatWire

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        ...

    @property
    def output(self) -> Optional[Any]:
        ...

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> Any:
        ...


# The reasoning and tool-call parser names whose output the spec's adapter parses.
ADAPTER_OUTPUT_PARSERS: dict[str, tuple[str, str]] = {
    "dsv4": ("deepseek-v4", "deepseekv4"),
    "dsv41": ("deepseek-v41", "deepseekv41"),
}


@dataclass(frozen=True)
class ChatEncodingAdapterContext:
    chat_encoding_spec: str
    tokenizer: Any
    reasoning_parser: Optional[str]
    tool_call_parser: Optional[str]
    chat_hooks: ChatOutputHooks
    hf_config: Any
    model_path: str = ""
    revision: Optional[str] = None
    default_chat_template_kwargs: Optional[dict[str, Any]] = None
    backend: EncodingBackend = "builtin"

    def normalized_parsers(self) -> tuple[Optional[str], Optional[str]]:
        return (
            resolve_reasoning_parser_name(self.reasoning_parser),
            resolve_tool_call_parser_name(self.tool_call_parser),
        )


def _build_kimi_k3(ctx: ChatEncodingAdapterContext) -> ChatEncodingAdapter:
    from openaiapi.chat_encoding.serving_kimi_k3 import KimiK3ChatEncodingAdapter

    return KimiK3ChatEncodingAdapter(
        tokenizer=ctx.tokenizer, hf_config=ctx.hf_config, chat_hooks=ctx.chat_hooks
    )


def _build_deepseek_recipe(
    ctx: ChatEncodingAdapterContext,
) -> Optional[ChatEncodingAdapter]:
    if ctx.tokenizer is None:
        return None
    from openaiapi.chat_encoding.serving_deepseek_recipe import DeepSeekRecipeChatEncodingAdapter

    reasoning_parser, tool_call_parser = ctx.normalized_parsers()
    return DeepSeekRecipeChatEncodingAdapter(
        chat_encoding_spec=ctx.chat_encoding_spec,
        tokenizer=ctx.tokenizer,
        reasoning_parser=reasoning_parser,
        tool_call_parser=tool_call_parser,
        chat_hooks=ctx.chat_hooks,
        default_chat_template_kwargs=ctx.default_chat_template_kwargs,
    )




def flatten_message_text_content(
    messages: list[dict[str, Any]],
    *,
    separator: str = "\n\n",
    skip_empty: bool = False,
    error_on_non_text: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Flatten list-form message content into plain strings and fill None with empty string."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            text_parts: list[str] = []
            for chunk in content:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    text = chunk.get("text", "")
                    if not skip_empty or text:
                        text_parts.append(text)
                elif error_on_non_text is not None and isinstance(chunk, dict):
                    raise ValueError(error_on_non_text.format(part_type=chunk.get("type")))
            msg["content"] = separator.join(text_parts)
        elif content is None:
            msg["content"] = ""
    return messages


class DSV32ChatEncodingAdapter:
    """DeepSeek-V3.2 DSML encoding adapter."""

    collects_openai_media = False
    history_tool_call_arguments = "lenient"
    renders_response_format = False
    replaces_raw_multimodal_messages = False
    uncounted_prompt_tokens = 0
    wire = OPENAI_CHAT_WIRE
    output = None

    def __init__(self, *, chat_hooks: ChatOutputHooks):
        self._hooks = chat_hooks

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        del request
        return None

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> Any:
        del request, image_data
        from openaiapi.chat_encoding.encoding_dsv32 import encode_messages as encode_dsv32_messages

        conversation = flatten_message_text_content(list(messages), separator=" ")
        thinking_mode = "thinking" if thinking else "chat"
        if conversation and conversation[0].get("role") != "system":
            conversation.insert(0, {"role": "system", "content": "You are a helpful Assistant."})
        if tools and conversation:
            conversation[0]["tools"] = tools

        return encode_dsv32_messages(
            conversation, thinking_mode=thinking_mode, drop_thinking=False
        )


def _build_dsv32(ctx: ChatEncodingAdapterContext) -> ChatEncodingAdapter:
    return DSV32ChatEncodingAdapter(chat_hooks=ctx.chat_hooks)


_BUILDERS: dict[
    str,
    dict[
        EncodingBackend,
        Callable[[ChatEncodingAdapterContext], Optional[ChatEncodingAdapter]],
    ],
] = {
    "kimi_k3": {"builtin": _build_kimi_k3},
    "dsv32": {"builtin": _build_dsv32},
    "dsv4": {"builtin": _build_deepseek_recipe},
    "dsv41": {"builtin": _build_deepseek_recipe},
}


def adapter_matches_spec(adapter: Any, spec: Optional[str]) -> bool:
    """Return whether an existing adapter instance matches ``spec``."""
    if adapter is None or spec is None:
        return False
    cls_name = type(adapter).__name__
    if spec == "kimi_k3":
        return cls_name == "KimiK3ChatEncodingAdapter"
    if spec == "dsv32":
        return cls_name == "DSV32ChatEncodingAdapter"
    return (
        cls_name == "DeepSeekRecipeChatEncodingAdapter"
        and getattr(adapter, "_spec", None) == spec
    )


def has_chat_encoding_adapter(chat_encoding_spec: Optional[str]) -> bool:
    return chat_encoding_spec in _BUILDERS


def build_chat_encoding_adapter(
    ctx: ChatEncodingAdapterContext,
) -> Optional[ChatEncodingAdapter]:
    builders = _BUILDERS.get(ctx.chat_encoding_spec, {})
    builder = builders.get(ctx.backend)
    if builder is not None:
        return builder(ctx)
    if ctx.backend != "builtin":
        raise ValueError(
            f"chat encoding spec {ctx.chat_encoding_spec!r} has no {ctx.backend} backend; "
            f"available: {sorted(builders) or ['builtin']}"
        )
    return None


def select_new_output_ids(
    output_ids: list[int],
    *,
    consumed_tokens: int,
    incremental: bool,
) -> list[int]:
    """New token ids to feed a stateful token parser for this chunk."""
    if not incremental:
        return output_ids[consumed_tokens:]
    return output_ids
