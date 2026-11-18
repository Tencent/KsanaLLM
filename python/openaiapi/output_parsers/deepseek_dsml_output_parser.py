# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""DeepSeek V3.2 / V4 / V4.1 DSML output: ``<think>`` reasoning and DSML tool calls.

A tool section without ``</think>`` ends reasoning (``tool_calls_start_ends_reasoning``); a second
``</think>`` after reasoning ended is dropped (``drop_extra_think_end``), as deepseek-recipe does.
Arguments stream as they are generated and match SGLang + deepseek-recipe byte for byte.
DSML 标签内部的空白由同一个匹配器处理，完整匹配与跨增量前缀匹配保持一致。
"""

import functools
import json
import re
from typing import List, Optional, Sequence, Tuple

from openaiapi.encoding_dsv41 import to_json

from .abstract_output_parser import find_marker, partial_suffix
from .base_format_output_parser import BaseFormatOutputParser

_DSML = "｜DSML｜"
_EOS = "<｜end▁of▁sentence｜>"


class DeepSeekV32OutputParser(BaseFormatOutputParser):
    """DSML output. Arguments stream as they are generated and match SGLang + deepseek-recipe byte for byte."""

    block_name, invoke_name, parameter_name = "function_calls", "invoke", "parameter"
    tool_calls_prefix = "\n\n"
    tool_calls_start_ends_reasoning = True
    drop_extra_think_end = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._compile()

    @classmethod
    def _compile(cls):
        block, invoke = f"{_DSML}{cls.block_name}", f"{_DSML}{cls.invoke_name}"
        cls.tool_calls_start_token, cls.tool_calls_end_token = f"<{block}>", f"</{block}>"
        cls.tool_call_start_token, cls.tool_call_end_token = f"<{invoke}", f"</{invoke}>"

    def __init__(self, enable_thinking: bool, parse_tools: bool = True, tokenizer=None, *,
                 parse_text_tools: bool = False):
        super().__init__(enable_thinking, parse_tools, tokenizer=tokenizer, parse_text_tools=parse_text_tools)
        dsml = self.spell(_DSML)
        pieces = tuple(dict.fromkeys((dsml, _DSML))) if parse_text_tools else (dsml,)
        self._parameter_end = tuple(f"</{piece}{self.parameter_name}>" for piece in pieces)
        self._name_re, self._header_re, self._parameter_re = _call_patterns(
            pieces, self.invoke_name, self.parameter_name)
        # 标记由固定片段和可选空白构成，匹配器同时返回完整结束位置或尚未完成的前缀。
        self._marker_parts = {}
        for marker in self._section_start + self._section_end + self._call_start + self._call_end + self._parameter_end:
            for piece in pieces:
                at = marker.find(piece)
                if at >= 0:
                    head = marker[:at + len(piece)]
                    tail = marker[at + len(piece):]
                    parts = (head, tail.rstrip(">").strip()) + ((">",) if tail.endswith(">") else ())
                    self._marker_parts[marker] = parts
                    break

    def _find_marker(self, text: str, markers: Sequence[str], start: int = 0) -> Tuple[int, str]:
        best = (-1, "")
        for marker in markers:
            parts = self._marker_parts.get(marker)
            if parts is None:
                pos, matched = find_marker(text, (marker,), start)
            else:
                pos, matched = text.find(parts[0], start), ""
                while pos >= 0:
                    end, partial = _match_marker(text, pos, parts)
                    if not partial and end >= 0:
                        matched = text[pos:end]
                        break
                    pos = text.find(parts[0], pos + 1)
            if pos >= 0 and (best[0] < 0 or pos < best[0]):
                best = pos, matched
        return best

    def _partial_suffix(self, text: str, markers: Sequence[str]) -> int:
        literal = tuple(marker for marker in markers if marker not in self._marker_parts)
        hold = partial_suffix(text, literal)
        pos = text.rfind("<")
        if pos >= 0:
            for marker in markers:
                parts = self._marker_parts.get(marker)
                if parts is not None and _match_marker(text, pos, parts)[1]:
                    hold = max(hold, len(text) - pos)
        if any(marker in self._section_start for marker in markers):
            # recipe 将工具区前的换行作为标记分隔符，跨增量时一并保留到边界确认。
            begin = len(text) - hold
            while begin > 0 and text[begin - 1] == "\n":
                begin -= 1
            hold = len(text) - begin
        return hold

    def _find_tool_section(self) -> Optional[Tuple[int, int]]:
        section = super()._find_tool_section()
        if section is None:
            return None
        begin, end = section
        while begin > 0 and self._buf[begin - 1] == "\n":
            begin -= 1
        return begin, end

    def feed(self, delta_text, delta_token_ids):
        # EOS is one special token and therefore never split across deltas.
        return super().feed(delta_text.replace(_EOS, ""), delta_token_ids)

    def start_tool_call(self) -> None:
        self._name: Optional[str] = None
        self._value: Optional[bool] = None  # is_string of the parameter being generated
        self._params = 0
        self._out: List[str] = []           # argument text not returned yet

    def stream_tool_call(self, text: str) -> Optional[Tuple[str, str, int]]:
        pos = 0
        if self._name is None:
            match = self._name_re.match(text)
            if match is None:
                return None
            self._name, pos = match.group(1), match.end()
        pos = self._advance(text, pos)
        arguments, self._out = "".join(self._out), []
        return self._name, arguments, pos

    def parse_tool_call(self, text: str) -> Tuple[str, str]:
        end, _ = self._find_marker(text, self._call_end)
        body = text[:end] if end >= 0 else text
        partial = self.stream_tool_call(body)
        if partial is None:
            raise ValueError(f"invalid invoke header: {text[:80]!r}")
        if self._value is not None:
            raise ValueError("invoke closed inside a parameter")
        name, arguments, pos = partial
        rest = body[pos:]
        if self._params == 0 and rest.strip().startswith("{"):   # direct JSON arguments
            parsed = json.loads(rest)   # JSONDecodeError is a ValueError
            if not isinstance(parsed, dict):
                raise ValueError("invoke JSON body is not an object")
            return name, json.dumps(parsed, ensure_ascii=False)
        for match in self._parameter_re.finditer(rest):   # tolerate stray text between parameters
            key, is_string, value = match.groups()
            arguments += self._key(key, is_string == "true") + (to_json(value) if is_string == "true" else value)
        if rest.strip() and not list(self._parameter_re.finditer(rest)):
            raise ValueError("unrecognized DSML call body")
        return name, arguments + ("}" if self._params else "{}")

    def _key(self, key: str, is_string: bool) -> str:
        self._params += 1
        return ("{" if self._params == 1 else ", ") + to_json(key) + ": " + ('"' if is_string else "")

    def _advance(self, text: str, pos: int) -> int:
        """Consume complete parameters and the stable part of the one being generated."""
        while True:
            if self._value is None:
                match = self._header_re.match(text, pos)
                if match is None:
                    return pos
                self._value = match.group(2) == "true"
                self._out.append(self._key(match.group(1), self._value))
                pos = match.end()
            end, marker = self._find_marker(text, self._parameter_end, pos)
            stop = end if end >= 0 else len(text) - self._partial_suffix(text[pos:], self._parameter_end)
            if stop > pos:
                raw = text[pos:stop]
                self._out.append(json.dumps(raw, ensure_ascii=False)[1:-1] if self._value else raw)
                pos = stop
            if end < 0:
                return pos
            self._out.append('"' if self._value else "")
            self._value, pos = None, end + len(marker)


class DeepSeekV4OutputParser(DeepSeekV32OutputParser):
    block_name = "tool_calls"


class DeepSeekV41OutputParser(DeepSeekV32OutputParser):
    block_name, invoke_name, parameter_name = " calls", " invoke", " parameter"


DeepSeekV32OutputParser._compile()


def _match_marker(text: str, start: int, parts: Tuple[str, ...]) -> Tuple[int, bool]:
    """匹配由固定片段及片段间可选空白组成的标记。

    返回结束位置和是否为未完成前缀。失配返回 ``(-1, False)``，未完成前缀
    返回 ``(-1, True)``。空白可以跨任意多个增量，不截断参数内容。
    """
    pos = start
    for index, part in enumerate(parts):
        if index:
            while pos < len(text) and text[pos].isspace():
                pos += 1
        remaining = text[pos:]
        if len(remaining) < len(part) and part.startswith(remaining):
            return -1, True
        if not text.startswith(part, pos):
            return -1, False
        pos += len(part)
    return pos, False


@functools.lru_cache(maxsize=None)
def _call_patterns(pieces: Tuple[str, ...], invoke_name: str, parameter_name: str):
    """创建调用头和参数头规则，DSML 身份由请求的输出文法策略决定。"""
    dsml = "(?:" + "|".join(map(re.escape, pieces)) + ")"
    invoke = rf"{dsml}\s*{re.escape(invoke_name.strip())}"
    param = rf"{dsml}\s*{re.escape(parameter_name.strip())}"
    return (re.compile(rf'<{invoke}\s+name="([^"]+)"\s*>'),
            re.compile(rf'\s*<{param}\s+name="([^"]+)"\s+string="(true|false)"\s*>'),
            re.compile(rf'<{param}\s+name="([^"]+)"\s+string="(true|false)"\s*>(.*?)</{param}\s*>', re.DOTALL))
