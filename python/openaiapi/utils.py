# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Shared helpers for OpenAI-compatible serving modules."""

import copy
from typing import Any, Iterable, Optional

import orjson

# OpenAI content-part types that indicate a multimodal request.
MULTIMODAL_CONTENT_TYPES = frozenset({"image_url", "video_url", "audio_url"})


def message_to_dict(message: Any) -> dict[str, Any]:
    """Convert a chat message (Pydantic BaseModel or dict) into a plain dict."""
    if isinstance(message, dict):
        return copy.deepcopy(message)
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return dict(message)


def messages_to_dicts(messages: Optional[Iterable[Any]]) -> list[dict[str, Any]]:
    """Convert request message objects into deep-copied plain dicts."""
    if not messages:
        return []
    return [message_to_dict(message) for message in messages]


def parse_tool_call_arguments(arguments: Any) -> Any:
    """Parse JSON-encoded tool call arguments into a Python object."""
    if not isinstance(arguments, str):
        return arguments
    try:
        return orjson.loads(arguments)
    except (orjson.JSONDecodeError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid JSON in tool call arguments: {exc}") from exc


def normalize_assistant_tool_call_arguments(
    message: dict[str, Any], *, strict: bool = True
) -> None:
    """Normalize assistant history tool call arguments in-place."""
    if message.get("role") != "assistant" or not isinstance(
        message.get("tool_calls"), list
    ):
        return
    for item in message["tool_calls"]:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            continue
        if "arguments" in function and isinstance(function["arguments"], str):
            try:
                function["arguments"] = parse_tool_call_arguments(function["arguments"])
            except ValueError:
                if strict:
                    raise


def normalize_kimi_k3_thinking_kwargs(kwargs: dict[str, Any], reasoning_effort=None) -> None:
    """Normalize the Kimi template options used by encoding and thinking checks."""
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    enable_thinking = kwargs.pop("enable_thinking", None)
    if enable_thinking is not None:
        kwargs.setdefault("thinking", enable_thinking)
    effort = kwargs.pop("reasoning_effort", None)
    if effort == "none":
        kwargs.setdefault("thinking", False)
    elif effort is not None:
        kwargs.setdefault("thinking_effort", effort)
    thinking_effort = kwargs.get("thinking_effort")
    if thinking_effort is not None and thinking_effort not in ("low", "high", "max"):
        raise ValueError("Kimi-K3 supports thinking_effort values: low, high, max")


def is_multimodal_messages(messages: Iterable[Any]) -> bool:
    """Return True if any message contains a multimodal content part."""
    if not messages:
        return False

    for message in messages:
        if isinstance(message, dict):
            content = message.get("content")
        else:
            content = getattr(message, "content", None)

        if content is None or isinstance(content, str):
            continue

        try:
            for part in content:
                if isinstance(part, dict):
                    part_type = part.get("type", "")
                else:
                    part_type = getattr(part, "type", "")
                if part_type in MULTIMODAL_CONTENT_TYPES:
                    return True
        except Exception:  # pylint: disable=broad-except
            continue

    return False


def get_enable_thinking_from_request(
    request: Any,
    reasoning_parser_name: Optional[str] = None,
) -> bool:
    """Extract the think flag from request chat_template_kwargs."""
    if not reasoning_parser_name:
        return False
    canonical = reasoning_parser_name.replace("-", "_")
    chat_template_kwargs = getattr(request, "chat_template_kwargs", None)
    if canonical in ("deepseek_v3", "deepseek_v4", "deepseek_v41"):
        return (
            chat_template_kwargs is not None
            and chat_template_kwargs.get("thinking") is True
        )
    if canonical == "kimi_k2":
        return (
            not chat_template_kwargs
            or chat_template_kwargs.get("thinking") is not False
        )
    if canonical == "kimi_k3":
        kwargs = dict(chat_template_kwargs or {})
        normalize_kimi_k3_thinking_kwargs(kwargs, getattr(request, "reasoning_effort", None))
        return kwargs.get("thinking") is not False
    if canonical in ("qwen3", "glm45"):
        return (
            not chat_template_kwargs
            or chat_template_kwargs.get("enable_thinking") is not False
        )
    return True


def get_effective_tools(request: Any) -> list[Any]:
    """Collect request-level and message-level (system/developer) tool definitions."""
    tools = list(getattr(request, "tools", None) or ())
    messages = getattr(request, "messages", None) or ()
    indices = getattr(request, "_message_tools_indices", None)
    iterable = (
        (messages[idx] for idx in indices if 0 <= idx < len(messages))
        if indices is not None
        else messages
    )
    for msg in iterable:
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        msg_tools = msg.get("tools") if isinstance(msg, dict) else getattr(msg, "tools", None)
        if isinstance(role, str) and role.lower() in ("system", "developer") and msg_tools:
            tools.extend(msg_tools)
    return tools


def split_content_and_tool_calls(delta_message: Any) -> tuple[Any, Any]:
    """Split a delta carrying both content and tool_calls into ``(head, tail)``.

    ``head`` preserves all explicitly set, non-None fields except ``tool_calls``
    (keeping ``role`` and ``reasoning_content`` on the first chunk without
    emitting ``"tool_calls": []`` or null fields under ``exclude_unset``).
    ``tail`` carries only ``tool_calls``.
    """
    delta_cls = type(delta_message)
    head = delta_cls(
        **delta_message.model_dump(
            exclude_unset=True,
            exclude_none=True,
            exclude={"tool_calls"},
        )
    )
    tail = delta_cls(tool_calls=delta_message.tool_calls)
    return head, tail
