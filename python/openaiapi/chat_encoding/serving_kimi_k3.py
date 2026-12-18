"""Kimi-K3 serving glue for the kimi_k3 chat encoding spec."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Optional

from openaiapi.chat_encoding.chat_encoding_adapters import flatten_message_text_content
from openaiapi.chat_encoding.encoding_kimi_k3 import normalize_kimi_k3_tool_messages
from openaiapi.chat_encoding.kimi_k3_wire import GENERATION_STUB_TOKENS, KimiK3ChatWire
from openaiapi.utils import is_multimodal_messages
from openaiapi.openai_protocol import ChatCompletionRequest

if TYPE_CHECKING:
    from openaiapi.chat_encoding.chat_encoding_adapters import ChatOutputHooks

KIMI_K3_IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"
KIMI_K3_IMAGE_PLACEHOLDER_ESCAPED = "<| kimi_image_placeholder |>"

KIMI_K3_IMAGE_SLOT = "<|media_pad|>"
KIMI_K3_VIDEO_SLOT = "<|media_content|>"

_KIMI_K3_LEVEL_BY_TIER = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "ultra": "max",
    "max": "max",
}
_KIMI_K31_LEVEL_BY_TIER = {**_KIMI_K3_LEVEL_BY_TIER, "medium": "medium"}

_KIMI_K3_THINKING_TYPES = (None, "enabled", "disabled", "adaptive")


def _kimi_k3_levels_text(level_by_tier: dict) -> str:
    return ", ".join(repr(level) for level in dict.fromkeys(level_by_tier.values()))


def _map_kimi_k3_effort(reasoning_effort: Any, level_by_tier: dict) -> Optional[str]:
    if reasoning_effort is None or reasoning_effort == "none":
        return None
    if isinstance(reasoning_effort, str) and reasoning_effort in level_by_tier:
        return level_by_tier[reasoning_effort]
    raise ValueError(
        f"Kimi K3 supports reasoning_effort {_kimi_k3_levels_text(level_by_tier)} "
        f"(the other OpenAI tiers map onto them); got {reasoning_effort!r}."
    )


def neutralize_kimi_k3_image_placeholder(text: str) -> str:
    return text.replace(KIMI_K3_IMAGE_PLACEHOLDER, KIMI_K3_IMAGE_PLACEHOLDER_ESCAPED)


def neutralize_kimi_k3_image_placeholder_value(value: Any) -> Any:
    if isinstance(value, str):
        return neutralize_kimi_k3_image_placeholder(value)
    if isinstance(value, list):
        return [neutralize_kimi_k3_image_placeholder_value(item) for item in value]
    if isinstance(value, dict):
        return {
            key: neutralize_kimi_k3_image_placeholder_value(item)
            for key, item in value.items()
        }
    return value


_KIMI_K3_TOOL_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,255}")


def _validate_kimi_k3_message_tools(request: ChatCompletionRequest) -> Optional[str]:
    """Message-level tool rules of the Kimi-K3 encoding."""
    for index in getattr(request, "_message_tools_indices", ()):
        message = request.messages[index]
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        msg_tools = getattr(message, "tools", None) or ()
        if role not in ("system", "developer"):
            return (
                f"messages[{index}]: only a system or developer message can "
                f"declare tools, got role {role!r}."
            )
        if content:
            return f"messages[{index}]: a message that declares tools must have no content."
        for tool in msg_tools:
            if tool.type != "function" or "type" not in tool.model_fields_set:
                return f"messages[{index}]: tool 'type' must be 'function'."
            name = tool.function.name
            if not name or not _KIMI_K3_TOOL_NAME_RE.fullmatch(name):
                return (
                    f"messages[{index}]: invalid tool name {name!r}: it must start "
                    "with a letter or '_', contain only letters, digits, '_' or "
                    "'-', and be at most 256 characters."
                )
    return None


class KimiK3ChatEncodingAdapter:
    collects_openai_media = True
    history_tool_call_arguments = "as_sent"
    renders_response_format = True
    replaces_raw_multimodal_messages = False
    uncounted_prompt_tokens = GENERATION_STUB_TOKENS
    output = None

    def __init__(self, *, tokenizer: Any, hf_config: Any, chat_hooks: ChatOutputHooks):
        self._tokenizer = tokenizer
        model_type = getattr(hf_config, "model_type", None)
        self._level_by_tier = (
            _KIMI_K31_LEVEL_BY_TIER
            if model_type == "kimi_k31"
            else _KIMI_K3_LEVEL_BY_TIER
        )
        self._hooks = chat_hooks
        self.wire = KimiK3ChatWire(tokenizer=tokenizer)

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        error = _validate_kimi_k3_message_tools(request)
        if error:
            return error
        thinking = getattr(request, "thinking", None)
        if thinking is not None and not (
            isinstance(thinking, dict)
            and thinking.get("type") in _KIMI_K3_THINKING_TYPES
        ):
            return (
                f"invalid thinking: {thinking!r}; expected an object whose type, if "
                "set, is \x27enabled\x27, \x27disabled\x27 or \x27adaptive\x27."
            )
        return self.wire.internal_content_error(request)

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> list[int]:
        del thinking
        request.skip_special_tokens = False
        request.spaces_between_special_tokens = False

        if not is_multimodal_messages(messages):
            messages = flatten_message_text_content(
                messages,
                separator="\n",
                skip_empty=True,
                error_on_non_text=(
                    "Kimi-K3 OpenAI chat currently supports text input only; "
                    "got {part_type!r}"
                ),
            )
        messages, image_prompts, assistant_prefix = self._prepare_messages(
            messages, request
        )
        template_kwargs = dict(request.chat_template_kwargs or {})
        template_kwargs.pop("tokenize", None)
        template_kwargs.pop("return_dict", None)
        template_kwargs.pop("image_prompts", None)
        add_gen = template_kwargs.pop("add_generation_prompt", None)
        if add_gen is None:
            add_gen = getattr(request, "add_generation_prompt", True)
        for key in ("conversation", "tools"):
            if key in template_kwargs:
                raise ValueError(
                    f"chat_template_kwargs cannot set {key!r}; "
                    "use the request fields instead."
                )
        if image_prompts:
            template_kwargs["image_prompts"] = image_prompts

        enable_thinking = template_kwargs.pop("enable_thinking", None)
        if enable_thinking is not None:
            template_kwargs.setdefault("thinking", enable_thinking)

        ctk_reasoning_effort = template_kwargs.pop("reasoning_effort", None)
        ctk_effort = template_kwargs.get("thinking_effort")
        if ctk_effort is not None and ctk_effort not in self._level_by_tier.values():
            raise ValueError(
                f"chat_template_kwargs.thinking_effort must be one of "
                f"{_kimi_k3_levels_text(self._level_by_tier)}; got {ctk_effort!r}."
            )
        effective_reasoning_effort = (
            request.reasoning_effort
            if request.reasoning_effort is not None
            else ctk_reasoning_effort
        )
        if effective_reasoning_effort == "none":
            template_kwargs.setdefault("thinking", False)
        elif (
            "thinking_effort" not in template_kwargs
            and template_kwargs.get("thinking") is not False
        ):
            effort = _map_kimi_k3_effort(effective_reasoning_effort, self._level_by_tier)
            if effort is not None:
                template_kwargs["thinking_effort"] = effort

        effective_tools = self._hooks.effective_tools(request)
        passes_tool_choice = (
            request.tool_choice == "required" and effective_tools
        ) or (
            request.tool_choice == "none"
            and (effective_tools or getattr(request, "_tool_choice_explicit", False))
        )
        if passes_tool_choice:
            template_kwargs.setdefault("tool_choice", request.tool_choice)
        if request.response_format is not None:
            template_kwargs.setdefault(
                "response_format",
                request.response_format.model_dump(exclude_unset=True, by_alias=True),
            )

        request_tools = (
            [
                tool.model_dump(exclude_unset=True, by_alias=True)
                if hasattr(tool, "model_dump")
                else dict(tool)
                for tool in request.tools
            ]
            if request.tools
            else None
        )
        prompt_ids = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=bool(add_gen),
            tools=request_tools,
            return_dict=False,
            **template_kwargs,
        )
        if assistant_prefix:
            prompt_ids = self._hooks.append_assistant_prefix(
                prompt_ids, assistant_prefix
            )
        return prompt_ids

    def _prepare_messages(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
    ) -> tuple[list[dict[str, Any]], list[str], Optional[str]]:
        image_prompts: list[str] = []
        raw_messages = getattr(request, "messages", ())
        for index, message in enumerate(messages):
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    part_type = part.get("type")
                    if part_type in ("text", "input_text"):
                        parts.append(
                            {
                                "type": "text",
                                "text": neutralize_kimi_k3_image_placeholder(
                                    part.get("text", "")
                                ),
                            }
                        )
                    elif part_type in ("image_url", "input_image"):
                        image = part.get("image_url") or {}
                        if isinstance(image, str):
                            image = {"url": image, "detail": part.get("detail")}
                        parts.append({"type": "image_url", "image_url": image})
                        image_prompts.append(KIMI_K3_IMAGE_SLOT)
                    elif part_type == "video_url":
                        parts.append({"type": "image_url", "image_url": {"url": ""}})
                        image_prompts.append(KIMI_K3_VIDEO_SLOT)
                message["content"] = parts
            elif isinstance(content, str):
                message["content"] = neutralize_kimi_k3_image_placeholder(content)
            elif content is None:
                message["content"] = ""

            if message.get("role") == "assistant":
                for key in ("reasoning_content", "reasoning"):
                    if key in message:
                        message[key] = neutralize_kimi_k3_image_placeholder_value(
                            message[key]
                        )
                for tool_call in message.get("tool_calls") or []:
                    function = (
                        tool_call.get("function")
                        if isinstance(tool_call, dict)
                        else None
                    )
                    if isinstance(function, dict) and "arguments" in function:
                        function["arguments"] = (
                            neutralize_kimi_k3_image_placeholder_value(
                                function["arguments"]
                            )
                        )

            if index < len(raw_messages):
                source = raw_messages[index]
                src_role = getattr(source, "role", None)
                src_tools = getattr(source, "tools", None)
                if src_role in ("system", "developer") and src_tools:
                    message["tools"] = [
                        tool.model_dump(exclude_unset=True, by_alias=True)
                        for tool in src_tools
                    ]
            if message.get("role") == "developer":
                message["role"] = "system"

        messages = normalize_kimi_k3_tool_messages(messages)

        assistant_prefix = None
        if getattr(request, "continue_final_message", False):
            messages, assistant_prefix = self._hooks.split_assistant_prefix(
                messages, request
            )
        return messages, image_prompts, assistant_prefix
