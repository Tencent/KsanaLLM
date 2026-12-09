# Copyright 2026 Tencent Inc.  All rights reserved.
# Adapted from SGLang sglang/srt/parser/hunyuan_reasoning.py.

from __future__ import annotations

import logging
from typing import Any, Optional

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.parser.template_detection import ReasoningToggleConfig, detect_reasoning_pattern

logger = logging.getLogger(__name__)


def uses_hunyuan_reasoning_effort(
    reasoning_parser: Optional[str], reasoning_config: Optional[ReasoningToggleConfig]
) -> bool:
    return (
        reasoning_parser == "hunyuan"
        and reasoning_config is not None
        and reasoning_config.special_case == "hunyuan_effort"
    )


def normalize_hunyuan_reasoning_effort(
    request: ChatCompletionRequest,
    reasoning_parser: Optional[str],
    reasoning_config: Optional[ReasoningToggleConfig],
) -> None:
    if not uses_hunyuan_reasoning_effort(reasoning_parser, reasoning_config):
        return

    effort = request.reasoning_effort
    if effort is None and request.chat_template_kwargs is not None:
        effort = request.chat_template_kwargs.get("reasoning_effort")
    if effort is None:
        normalized_effort = "high"
    elif effort in ("none", "no_think"):
        normalized_effort = "no_think"
    elif effort in ("minimal", "low"):
        normalized_effort = "low"
    elif effort in ("medium", "high", "xhigh", "max"):
        normalized_effort = "high"
    else:
        raise ValueError(
            "Hunyuan reasoning_effort must be one of none, minimal, low, "
            "medium, high, xhigh, or max"
        )

    request.reasoning_effort = normalized_effort
    if request.chat_template_kwargs is None:
        request.chat_template_kwargs = {}
    else:
        request.chat_template_kwargs = dict(request.chat_template_kwargs)
    request.chat_template_kwargs["reasoning_effort"] = normalized_effort


def maybe_normalize_hunyuan_reasoning_effort(
    request: ChatCompletionRequest,
    *,
    reasoning_parser: Optional[str],
    tokenizer: Any = None,
    chat_template: Optional[str] = None,
) -> None:
    """Normalize Hunyuan reasoning effort when the Hunyuan parser is active."""
    if reasoning_parser != "hunyuan":
        return
    raw_template = chat_template or getattr(tokenizer, "chat_template", None)
    reasoning_cfg = None
    if raw_template:
        try:
            _, reasoning_cfg = detect_reasoning_pattern(raw_template)
        except Exception:  # pylint: disable=broad-except
            logger.warning(
                "Failed to detect the Hunyuan reasoning template; "
                "reasoning_effort will be passed through unchanged.",
                exc_info=True,
            )
            reasoning_cfg = None
    normalize_hunyuan_reasoning_effort(request, reasoning_parser, reasoning_cfg)
