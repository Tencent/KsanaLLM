# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Multimodal plugin checks and Kimi-K2.5 prompt-option helpers."""

from __future__ import annotations

import copy
from typing import Any, Optional

from openaiapi.transformers_utils.chat_utils import (
    parse_chat_messages_futures,
    resolve_chat_template_content_format,
)
from openaiapi.utils import is_multimodal_messages


def has_multimodal_plugin(llm_server: Any) -> bool:
    """Return whether the loaded model has an active Ksana multimodal plugin."""
    model = getattr(llm_server, "model", None)
    ksana_plugin = getattr(model, "_ksana_plugin", None)
    return getattr(ksana_plugin, "_ksana_plugin", None) is not None


def _resolve_request_max_tokens(request: Any) -> Optional[int]:
    if callable(getattr(request, "get_effective_max_tokens", None)):
        return request.get_effective_max_tokens()
    max_completion_tokens = getattr(request, "max_completion_tokens", None)
    if max_completion_tokens is not None:
        return max_completion_tokens
    return getattr(request, "max_tokens", None)


def build_multimodal_engine_prompt(
    request: Any,
    *,
    messages: list[dict[str, Any]],
    model_config: Any,
    tokenizer: Any,
    chat_template: Optional[str],
    chat_template_content_format: Any,
    add_generation_prompt: bool,
    continue_final_message: bool,
    tool_dicts: Optional[list[dict[str, Any]]],
    documents: Optional[list[dict[str, str]]],
    chat_template_kwargs: Optional[dict[str, Any]],
    truncate_prompt_tokens: Optional[int],
    add_special_tokens: bool,
    max_model_len: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build an engine_prompt for plugin-handled multimodal chat requests."""
    engine_prompt: dict[str, Any] = {
        "prompt_token_ids": [],
        "multi_modal_data": [],
    }
    if getattr(model_config, "model_type", None) != "kimi_k25":
        return messages, engine_prompt

    resolved_content_format = resolve_chat_template_content_format(
        chat_template,
        tool_dicts,
        chat_template_content_format,
        tokenizer,
        trust_remote_code=getattr(model_config, "trust_remote_code", True),
    )
    conversation: list[dict[str, Any]] = []
    for message in copy.deepcopy(messages):
        if is_multimodal_messages([message]):
            conversation.append(message)
        else:
            normalized, _ = parse_chat_messages_futures(
                [message],
                model_config,
                tokenizer,
                content_format=resolved_content_format,
            )
            conversation.extend(normalized)

    additional_params = getattr(request, "additional_params", None)
    if additional_params is not None:
        engine_prompt["additional_params"] = additional_params

    template_kwargs: dict[str, Any] = {
        "chat_template": chat_template,
        "add_generation_prompt": add_generation_prompt,
        "continue_final_message": continue_final_message,
        "tools": tool_dicts,
        "documents": documents,
    }
    template_kwargs.update(chat_template_kwargs or {})
    if getattr(request, "reasoning_effort", None) is not None:
        template_kwargs["reasoning_effort"] = request.reasoning_effort

    engine_prompt["chat_template_options"] = {
        "template_kwargs": template_kwargs,
        "add_special_tokens": add_special_tokens,
        "truncate_prompt_tokens": truncate_prompt_tokens,
        "max_model_len": max_model_len,
        "max_tokens": _resolve_request_max_tokens(request),
        "trust_remote_code": getattr(model_config, "trust_remote_code", True),
    }
    return conversation, engine_prompt
