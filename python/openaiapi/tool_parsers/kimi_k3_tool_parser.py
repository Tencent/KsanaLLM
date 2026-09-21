# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 Tencent Inc.  All rights reserved.
"""Tool-call parser for the Kimi K3 (XTML) chat format.

Tool extraction ported from vLLM; incremental channel handling follows SGLang:
https://github.com/sgl-project/sglang/blob/1fdd6c89214d5c2f8a3529867b29de996ceb3237/python/sglang/srt/function_call/kimik3_detector.py
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Optional, Union

import re

from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from openaiapi.tool_parsers.abstract_tool_parser import (
    ToolParser,
    ToolParserManager,
)

from openaiapi.kimi_k3_format import (
    CONTENT_MARKERS, TOOLS_OPEN, TOOLS_CLOSE, normalize_channel_markers,
    partial_suffix_len, strip_partial_marker_suffix, strip_response_wrappers,
)
from utilize.logger import get_logger

logger = get_logger(__name__)

_O, _C, _S = r"<\|open\|>", r"<\|close\|>", r"<\|sep\|>"
_TEXT_UNTIL_SEP = r"(?:(?!" + _S + r").)*?"


@ToolParserManager.register_module("kimi_k3")
class KimiK3ToolParser(ToolParser):
    supports_required_and_named = True
    structural_tag_model = "kimi_k3"

    def __init__(self):
        super().__init__()
        self._tools_open_re = re.compile(_O + r"\s*tools\s*" + _S)
        self._tools_close_re = re.compile(_C + r"\s*tools\s*" + _S)
        self._call_re = re.compile(
            _O
            + r"\s*call\s+(?P<attrs>"
            + _TEXT_UNTIL_SEP
            + r")"
            + _S
            + r"(?P<body>.*?)"
            + _C
            + r"\s*call\s*"
            + _S,
            re.DOTALL,
        )
        self._arg_re = re.compile(
            _O
            + r"\s*argument\s+(?P<attrs>"
            + _TEXT_UNTIL_SEP
            + r")"
            + _S
            + r"(?P<val>.*?)"
            + _C
            + r"\s*argument\s*"
            + _S,
            re.DOTALL,
        )
        self._attr_re = re.compile(r'(?P<k>\w+)="(?P<v>[^"]*)"')
        self._sent_content_idx = 0

    def adjust_request(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionRequest:
        request = super().adjust_request(request)
        request.skip_special_tokens = False
        if hasattr(request, "spaces_between_special_tokens"):
            request.spaces_between_special_tokens = False
        return request

    def _attrs(self, text: str) -> dict[str, str]:
        return {
            match["k"]: match["v"].replace("&quot;", '"').replace("&amp;", "&")
            for match in self._attr_re.finditer(text)
        }

    def _decode_call(self, attrs: str, body: str) -> Optional[ToolCall]:
        call_attrs = self._attrs(attrs)
        tool_name = call_attrs.get("tool", "")
        tool_index = call_attrs.get("index", "")
        arguments: dict = {}
        for arg_match in self._arg_re.finditer(body):
            arg_attrs = self._attrs(arg_match["attrs"])
            key = arg_attrs.get("key", "")
            arg_type = arg_attrs.get("type", "string")
            raw_value = arg_match["val"]
            if arg_type == "string":
                arguments[key] = raw_value
            else:
                try:
                    arguments[key] = json.loads(raw_value)
                except json.JSONDecodeError:
                    arguments[key] = raw_value
        if not tool_name:
            return None
        tool_call_id = tool_name
        if tool_index:
            try:
                tool_call_id = f"{tool_name}:{int(tool_index) - 1}"
            except ValueError:
                tool_call_id = f"{tool_name}:{tool_index}"
        return ToolCall(
            id=tool_call_id,
            type="function",
            function=FunctionCall(
                name=tool_name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            ),
        )

    def _emit_normal_text(self, limit: Optional[int] = None) -> Optional[str]:
        if limit is None:
            limit = len(self.temp_text) - partial_suffix_len(self.temp_text, (TOOLS_OPEN, *CONTENT_MARKERS))
        if limit <= self._sent_content_idx:
            return None
        pending = self.temp_text[self._sent_content_idx:limit]
        self._sent_content_idx = limit
        for marker in CONTENT_MARKERS:
            pending = pending.replace(marker, "")
        return pending or None

    def flush_streaming(self, current_text: str) -> Union[DeltaMessage, None]:
        if TOOLS_OPEN in self.temp_text:
            return None  # Complete calls were already emitted; truncated calls stay unparsed.
        content = strip_partial_marker_suffix(self._emit_normal_text(len(self.temp_text)) or "")
        return DeltaMessage(content=content) if content else None

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        del request
        model_output = normalize_channel_markers(model_output)
        tools_open = self._tools_open_re.search(model_output)
        if tools_open is None:
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=strip_response_wrappers(model_output) or None,
            )
        before = model_output[:tools_open.start()]
        try:
            start = tools_open.end()
            tools_close = self._tools_close_re.search(model_output, start)
            section = (
                model_output[start:]
                if tools_close is None
                else model_output[start:tools_close.start()]
            )
            tool_calls = [
                tool_call
                for match in self._call_re.finditer(section)
                if (tool_call := self._decode_call(match["attrs"], match["body"]))
                is not None
            ]
            self.prev_tool_call_arr = [
                {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                }
                for tool_call in tool_calls
            ]
            if not tool_calls:
                return ExtractedToolCallInformation(
                    tools_called=False,
                    tool_calls=[],
                    content=strip_response_wrappers(before) or None,
                )
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=strip_response_wrappers(before) or None,
            )
        except Exception:
            logger.exception("Error extracting K3 tool calls.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=strip_response_wrappers(before) or None
            )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> Union[DeltaMessage, None]:
        del previous_text, current_text, previous_token_ids, current_token_ids, delta_token_ids, request
        self.temp_text = normalize_channel_markers(self.temp_text + delta_text)
        tools_start = self.temp_text.find(TOOLS_OPEN)
        if tools_start == -1:
            content = self._emit_normal_text()
            return DeltaMessage(content=content) if content else None
        content = self._emit_normal_text(limit=tools_start)
        section = self.temp_text[tools_start + len(TOOLS_OPEN):]
        section = section.split(TOOLS_CLOSE, 1)[0]
        calls = [
            tool_call
            for match in self._call_re.finditer(section)
            if (tool_call := self._decode_call(match["attrs"], match["body"]))
            is not None
        ]
        sent_call_count = self.current_tool_id + 1
        if len(calls) <= sent_call_count:
            return DeltaMessage(content=content) if content else None
        new_calls = calls[sent_call_count:]
        deltas = [
            DeltaToolCall(
                index=sent_call_count + offset,
                id=tool_call.id,
                type="function",
                function=DeltaFunctionCall(
                    name=tool_call.function.name,
                    arguments=tool_call.function.arguments,
                ),
            )
            for offset, tool_call in enumerate(new_calls)
        ]
        self.current_tool_id = len(calls) - 1
        self.prev_tool_call_arr = [
            {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            }
            for tool_call in calls
        ]
        return DeltaMessage(content=content, tool_calls=deltas)
