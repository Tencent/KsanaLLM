# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Shared helpers for OpenAI-compatible serving modules."""

from collections.abc import Iterator
from typing import Any, Iterable, Optional, Tuple

# OpenAI content-part types that indicate a multimodal request.
MULTIMODAL_CONTENT_TYPES = frozenset({"image_url", "video_url", "audio_url"})


def materialize_message_iterables(messages: Iterable[Any]) -> None:
    """Replace pydantic's one-shot ValidatorIterators in message fields with lists.

    Chat request messages are openai TypedDicts whose Iterable fields (content,
    tool_calls) pydantic v2 validates lazily. Downstream encoders deepcopy or
    JSON-serialize messages, so normalize them in place once.
    """
    for message in messages:
        if not isinstance(message, dict):
            continue
        for key, value in list(message.items()):
            if isinstance(value, Iterator):
                message[key] = list(value)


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
    """Return True if any message contains a multimodal content part.

    A message is considered multimodal when its ``content`` is a list that
    contains at least one part whose ``type`` is in
    :data:`MULTIMODAL_CONTENT_TYPES`. Plain string content is never multimodal.

    Iteration is guarded because ``content`` may be a pydantic ValidatorIterator
    (one-shot) after v2 parsing.
    """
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
            # Iteration failed (e.g. already-consumed iterator); skip.
            continue

    return False


def get_enable_thinking_from_request(
    request: Any,
    reasoning_parser_name: Optional[str] = None,
) -> bool:
    """Extract the think flag from request chat_template_kwargs.

    This parameter is only useful for models that support enable_thinking
    (qwen3, glm45, kimi_k3) or thinking (deepseek_v3, kimi_k2, kimi_k3) flags.
    """
    if not reasoning_parser_name:
        return False
    chat_template_kwargs = getattr(request, "chat_template_kwargs", None)
    if reasoning_parser_name in ("deepseek_v3", "deepseek_v4", "deepseek_v41"):
        return (
            chat_template_kwargs is not None
            and chat_template_kwargs.get("thinking") is True
        )
    if reasoning_parser_name == "kimi_k2":
        return (
            not chat_template_kwargs
            or chat_template_kwargs.get("thinking") is not False
        )
    if reasoning_parser_name == "kimi_k3":
        kwargs = dict(chat_template_kwargs or {})
        normalize_kimi_k3_thinking_kwargs(kwargs, getattr(request, "reasoning_effort", None))
        return kwargs.get("thinking") is not False
    if reasoning_parser_name in ("qwen3", "glm45"):
        return (
            not chat_template_kwargs
            or chat_template_kwargs.get("enable_thinking") is not False
        )
    return True


def split_content_and_tool_calls(delta_message: Any) -> Tuple[Any, Any]:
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
