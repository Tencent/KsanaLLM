# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tencent Inc.  All rights reserved.
#
# Tool-result normalization is adapted from the vLLM Kimi-K3 renderer:
# https://github.com/vllm-project/vllm/blob/f1e8fd27aea5563172a9b2559c42188419a100b2/vllm/renderers/kimi_k3.py
"""Kimi-K3 chat encoding helpers.

Kimi-K3's tokenizer renders XTML control markers as special tokens while
encoding user- and tool-supplied text as ordinary tokens.  A rendered XTML
string therefore cannot be safely tokenized a second time.  This module keeps
that distinction intact by always returning token IDs directly from the model
tokenizer's ``apply_chat_template(..., tokenize=True)`` implementation.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from openaiapi.utils import normalize_kimi_k3_thinking_kwargs


def _dump_template_value(value: Any) -> Any:
    """Convert Pydantic/dataclass-like protocol values into plain objects."""
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json", exclude_none=True)

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()

    return value


def _as_message_dict(message: Any) -> dict[str, Any]:
    dumped = _dump_template_value(message)
    if not isinstance(dumped, Mapping):
        raise TypeError(
            "Kimi-K3 chat messages must be mappings or expose model_dump/to_dict"
        )
    return copy.deepcopy(dict(dumped))


def _function_name(tool_call: Any) -> Optional[str]:
    dumped = _dump_template_value(tool_call)
    if not isinstance(dumped, Mapping):
        return None

    function = _dump_template_value(dumped.get("function"))
    if isinstance(function, Mapping):
        name = function.get("name")
    else:
        name = dumped.get("name")
    return name if isinstance(name, str) and name else None


def normalize_kimi_k3_tool_messages(
    messages: Sequence[Any],
) -> list[dict[str, Any]]:
    """Return a side-effect-free, XTML-ready copy of ``messages``.

    Consecutive tool-result messages are matched to the preceding assistant
    tool calls by opaque ``tool_call_id`` and reordered into call order.  The
    matched call is authoritative for the XTML ``tool`` and 1-based ``index``
    attributes.  For compatibility with SGLang/vLLM responses, ``name:N`` is
    accepted as an alias for the Nth zero-based call.

    If any result in a consecutive tool block cannot be resolved, the complete
    block is preserved in its original order. Callers' objects are never mutated.
    """
    conversation = [_as_message_dict(message) for message in messages]
    normalized: list[dict[str, Any]] = []
    i = 0

    while i < len(conversation):
        message = conversation[i]
        normalized.append(message)
        i += 1

        if message.get("role") != "assistant":
            continue

        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, Sequence) or isinstance(
            tool_calls, (str, bytes)
        ):
            continue

        targets_by_id: dict[str, tuple[int, str]] = {}
        for position, tool_call in enumerate(tool_calls):
            dumped_call = _dump_template_value(tool_call)
            if not isinstance(dumped_call, Mapping):
                continue
            name = _function_name(dumped_call)
            if name is None:
                continue

            target = (position, name)
            aliases = [f"{name}:{position}"]
            call_id = dumped_call.get("id")
            if call_id is not None:
                aliases.insert(0, str(call_id))
            for alias in aliases:
                targets_by_id.setdefault(alias, target)

        block_start = i
        while i < len(conversation) and conversation[i].get("role") == "tool":
            i += 1
        if i == block_start:
            continue

        block = conversation[block_start:i]
        resolved: list[tuple[int, int, dict[str, Any]]] = []
        for original_order, tool_message in enumerate(block):
            tool_call_id = tool_message.get("tool_call_id")
            target = (
                targets_by_id.get(str(tool_call_id))
                if tool_call_id is not None
                else None
            )
            if target is None:
                normalized.extend(block)
                break

            position, name = target
            enriched = dict(tool_message)
            enriched["tool"] = name
            enriched["index"] = position + 1
            if "name" in enriched:
                enriched["name"] = name
            resolved.append((position, original_order, enriched))
        else:
            resolved.sort(key=lambda item: (item[0], item[1]))
            normalized.extend(item for _, _, item in resolved)

    return normalized


def apply_kimi_k3_chat_template(
    tokenizer: Any,
    messages: Sequence[Any],
    *,
    tools: Optional[Sequence[Any]] = None,
    tool_choice: Any = None,
    response_format: Any = None,
    reasoning_effort: Optional[str] = None,
    chat_template_kwargs: Optional[Mapping[str, Any]] = None,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
) -> list[int]:
    """Render a Kimi-K3 conversation directly into token IDs."""
    if tokenizer is None or not callable(
        getattr(tokenizer, "apply_chat_template", None)
    ):
        raise TypeError(
            "Kimi-K3 requires a tokenizer with a callable apply_chat_template"
        )

    kwargs = dict(chat_template_kwargs or {})
    kwargs.pop("tokenize", None)
    kwargs.pop("return_dict", None)
    normalize_kimi_k3_thinking_kwargs(kwargs, reasoning_effort)

    if tool_choice not in (None, "auto"):
        kwargs["tool_choice"] = _dump_template_value(tool_choice)
    if response_format is not None:
        kwargs["response_format"] = _dump_template_value(response_format)

    conversation = normalize_kimi_k3_tool_messages(messages)
    dumped_tools = (
        [_dump_template_value(tool) for tool in tools] if tools is not None else None
    )
    return tokenizer.apply_chat_template(
        conversation,
        tools=dumped_tools,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
        **kwargs,
    )
