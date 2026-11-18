# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Hermes / Qwen3 tool calls: ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``, one per call.

An unwrapped format: there is no outer section, each call carries its own markers.
Arguments stream as the raw generated JSON text.
"""

import json
import re
from typing import Optional, Tuple

from .abstract_output_parser import partial_suffix
from .base_format_output_parser import BaseFormatOutputParser


class HermesOutputParser(BaseFormatOutputParser):
    tool_calls_start_token = "<tool_call>"
    tool_call_end_token = "</tool_call>"
    tool_calls_prefix = "\n"     # the Qwen3 / Hermes templates put a newline before each call

    # Arguments stream once the name is known; the lookahead keeps the start split-invariant.
    _head_re = re.compile(r'\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"arguments"\s*:\s*(?=\S)')

    def start_tool_call(self) -> None:
        self._name: Optional[str] = None
        self._args_start = 0
        self._sent = 0

    def stream_tool_call(self, text: str) -> Optional[Tuple[str, str, int]]:
        if self._name is None:
            match = self._head_re.match(text)
            if match is None:
                return None
            self._name, self._args_start = json.loads(match.group(1)), match.end()
        end = self._arguments_end(text)
        arguments = text[self._args_start + self._sent:end]
        self._sent += len(arguments)
        return self._name, arguments, 0

    def parse_tool_call(self, text: str) -> Tuple[str, str]:
        body = text[:len(text) - len(self._call_end[0])]
        call = json.loads(body)   # JSONDecodeError is a ValueError
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            raise ValueError("tool call is not an object with a name")
        partial = self.stream_tool_call(body)
        if partial is None:    # unusual key order: arguments are not streamed
            return call["name"], json.dumps(call.get("arguments", {}), ensure_ascii=False)
        return partial[0], partial[1]

    def _arguments_end(self, text: str) -> int:
        """End of the stable arguments text: before a partial end marker, trailing space and the closing ``}``."""
        end = len(text) - partial_suffix(text, self._call_end)
        while end > self._args_start + self._sent and text[end - 1].isspace():
            end -= 1
        if end > self._args_start + self._sent and text[end - 1] == "}":
            end -= 1
        return end
