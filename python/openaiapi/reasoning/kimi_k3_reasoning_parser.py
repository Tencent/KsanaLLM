# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 Tencent Inc.  All rights reserved.
"""Reasoning parser for the Kimi K3 (XTML) chat format.

Text channel handling adapted from SGLang:
https://github.com/sgl-project/sglang/blob/1fdd6c89214d5c2f8a3529867b29de996ceb3237/python/sglang/srt/parser/reasoning_parser.py
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional, Union

from openaiapi.kimi_k3_format import (
    CONTENT_MARKERS,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    TOOLS_OPEN,
    normalize_channel_markers,
    partial_suffix_len,
    strip_partial_marker_suffix,
    strip_response_wrappers,
)
from openaiapi.openai_protocol import ChatCompletionRequest, DeltaMessage
from openaiapi.reasoning.abs_reasoning_parsers import (
    ReasoningParser,
    ReasoningParserManager,
)
from openaiapi.utils import get_enable_thinking_from_request


def _encode_marker(tokenizer: Any, text: str) -> list[int]:
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise ValueError("Kimi-K3 reasoning boundary requires tokenizer.encode")
    try:
        token_ids = encode(text, add_special_tokens=False)
    except TypeError:
        token_ids = encode(text)
    if not token_ids:
        raise ValueError("Kimi-K3 reasoning boundary is not encodable")
    return [int(token_id) for token_id in token_ids]


@ReasoningParserManager.register_module("kimi_k3")
class KimiK3ReasoningParser(ReasoningParser):
    """Reasoning parser for the Kimi K3 (XTML) think channel."""

    think_start_token = THINK_OPEN
    think_end_token = THINK_CLOSE
    think_start_token_ids: Optional[list[int]] = None
    think_end_token_ids: Optional[list[int]] = None

    def __init__(self):
        super().__init__()
        self.think_start_token = self.__class__.think_start_token
        self.think_end_token = self.__class__.think_end_token
        self._thinking_enabled = True

    @classmethod
    def get_engine_think_end_token_ids(cls, tokenizer) -> list[int]:
        cls.think_start_token_ids = _encode_marker(tokenizer, cls.think_start_token)
        return _encode_marker(tokenizer, cls.think_end_token)

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        request.skip_special_tokens = False
        if hasattr(request, "spaces_between_special_tokens"):
            request.spaces_between_special_tokens = False
        return request

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        if not self._thinking_enabled:
            return True
        last_close = self._last_token_sequence_index(
            input_ids, self.think_end_token_ids or []
        )
        last_open = self._last_token_sequence_index(
            input_ids, self.think_start_token_ids or []
        )
        return last_close > last_open

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        if not self._thinking_enabled:
            return input_ids
        index = self._last_token_sequence_index(
            input_ids, self.think_end_token_ids or []
        )
        if index == -1:
            return []
        return input_ids[index + len(self.think_end_token_ids or []):]

    def _clean_content(self, text: str, request=None) -> str:
        content, marker, tools = text.partition(TOOLS_OPEN)
        if request is not None and request.tool_choice == "none":
            return strip_response_wrappers(content)
        return strip_response_wrappers(content) + marker + tools

    @staticmethod
    def _skipped_think_channel(text: str) -> bool:
        before_close, marker, _ = text.partition(RESPONSE_CLOSE)
        return bool(marker) and not any(
            token in before_close for token in (THINK_CLOSE, RESPONSE_OPEN, TOOLS_OPEN)
        )

    def _split_channels(self, text: str, in_reasoning: bool) -> tuple[str, Optional[str]]:
        """A None content means the think channel is still open."""
        if not in_reasoning and THINK_CLOSE not in text:
            return "", text
        text = text.split(THINK_OPEN, 1)[-1]
        if self._skipped_think_channel(text):
            return "", text.replace(THINK_CLOSE, "")
        close_idx = text.find(THINK_CLOSE)
        tools_idx = text.find(TOOLS_OPEN)
        if close_idx != -1 and not (tools_idx != -1 and tools_idx < close_idx):
            return text[:close_idx], text[close_idx + len(THINK_CLOSE):]
        channel_idx = min((index for index in (text.find(RESPONSE_OPEN), tools_idx) if index != -1), default=-1)
        if channel_idx != -1:
            return strip_partial_marker_suffix(text[:channel_idx]), text[channel_idx:]
        return text, None

    def extract_reasoning_content(
        self, model_output: str, request: Optional[ChatCompletionRequest] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        text = normalize_channel_markers(model_output)
        if request is not None:
            self._thinking_enabled = get_enable_thinking_from_request(request, "kimi_k3")
        if not self._thinking_enabled:
            return None, self._clean_content(text, request) or None
        reasoning, content = self._split_channels(text, self._in_reasoning or THINK_OPEN in text)
        return strip_partial_marker_suffix(reasoning) or None, self._clean_content(content or "", request) or None

    def _drain_content(self, previous_text: str, current_text: str) -> str:
        text, self._buffer = self._buffer, ""
        previous_text = normalize_channel_markers(previous_text)
        current_text = normalize_channel_markers(current_text)
        skipped_think = self._thinking_enabled and self._skipped_think_channel(current_text)
        tools_started = TOOLS_OPEN in previous_text
        if tools_started or TOOLS_OPEN in text:
            # Tools owns its suffix. Recover a held late think-close from the
            # caller's history, so tool text never enters our EOS buffer.
            if skipped_think:
                if tools_started:
                    hold = partial_suffix_len(previous_text, (THINK_CLOSE,))
                    text = normalize_channel_markers((previous_text[-hold:] if hold else "") + text)
                hold = partial_suffix_len(text, (THINK_CLOSE,))
                text = (text[:-hold] if hold else text).replace(THINK_CLOSE, "")
            return text if tools_started else self._clean_content(text)

        markers = (TOOLS_OPEN, *CONTENT_MARKERS, THINK_CLOSE) if skipped_think else (TOOLS_OPEN, *CONTENT_MARKERS)
        hold = partial_suffix_len(text, markers)
        if hold:
            text, self._buffer = text[:-hold], text[-hold:]
        for marker in CONTENT_MARKERS:
            text = text.replace(marker, "")
        return text.replace(THINK_CLOSE, "") if skipped_think else text

    def extract_reasoning_content_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> Union[DeltaMessage, None]:
        if not previous_text:
            # The chat template normally prefills the think-open marker.
            self._in_reasoning = self._thinking_enabled
        self._buffer = normalize_channel_markers(self._buffer + delta_text)
        reasoning = ""
        if self._in_reasoning:
            reasoning, content = self._split_channels(self._buffer, True)
            if content is None:
                self._buffer = reasoning
                if not self.stream_reasoning:
                    return None
                hold = partial_suffix_len(reasoning, (THINK_OPEN, THINK_CLOSE, TOOLS_OPEN, *CONTENT_MARKERS))
                reasoning = strip_partial_marker_suffix(reasoning[:-hold] if hold else reasoning)
                self._buffer = self._buffer[len(reasoning):]
                return DeltaMessage(reasoning_content=reasoning) if reasoning else None
            if self._skipped_think_channel(self._buffer):
                # Replay only when response-close reveals a skipped think channel.
                _, content = self._split_channels(normalize_channel_markers(current_text), True)
            self._buffer = content
            self._in_reasoning = False
        content = self._drain_content(previous_text, current_text)
        if not reasoning and not content:
            return None
        return DeltaMessage(reasoning_content=reasoning or None, content=content or None)

    def _response_text(self, text: str) -> str:
        text = normalize_channel_markers(text)
        if self._thinking_enabled:
            _, content = self._split_channels(text, True)
            text = content or ""
        text = text.split(TOOLS_OPEN, 1)[0]
        hold = partial_suffix_len(text, (TOOLS_OPEN, *CONTENT_MARKERS))
        return self._clean_content(text[:-hold] if hold else text)

    def strip_content_streaming(self, previous_text: str, current_text: str) -> Union[DeltaMessage, None]:
        """Project only response text when Serving has no downstream tool parser."""
        previous = self._response_text(previous_text)
        current = self._response_text(current_text)
        delta = current[len(previous):] if current.startswith(previous) else current
        return DeltaMessage(content=delta) if delta else None

    def flush_streaming(self) -> Union[DeltaMessage, None]:
        pending, self._buffer = strip_partial_marker_suffix(self._buffer), ""
        if not pending:
            return None
        if self._in_reasoning:
            return DeltaMessage(reasoning_content=pending)
        return DeltaMessage(content=self._clean_content(pending))
