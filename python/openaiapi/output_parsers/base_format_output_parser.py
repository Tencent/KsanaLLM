# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""``BaseFormatOutputParser``: base class for formats that delimit reasoning and tool calls with markers.

Same role as SGLang's ``BaseFormatDetector``, but the base class owns all streaming logic
(boundaries, buffering, numbering, truncation) and makes no assumption about the call body;
subclasses only parse one call body and must not override ``feed`` / ``finish``.
"""

from typing import ClassVar, List, Optional, Sequence, Tuple

from utilize.logger import get_logger

from .abstract_output_parser import (PARSER_METRICS, BaseOutputParser, Markers, ParserEvent, ParserEventType,
                                     append_text_event, as_markers, find_marker, partial_suffix, token_markers)

logger = get_logger(__name__)


class BaseFormatOutputParser(BaseOutputParser):
    """Reasoning, content and tool calls delimited by text markers.

    Thinking and tools are declared independently; every marker may be one string or
    several alternatives, and may span any number of tokens (matching is on text).

    Given the tokenizer, a part of a marker that is one token in the vocabulary (``</think>``,
    ``｜DSML｜``, ``<tool_call>``) only counts when that token was generated: the detokenizer
    replaces such ids by placeholders (``token_markers``), and the same text spelled with ordinary
    tokens stays content, as in deepseek-recipe and SGLang. ``parse_text_tools`` is reserved for
    model-native tool grammars that constrain marker text rather than token identities.

    - Thinking: ``think_start_token`` (recognized once, at the start of the output) and
      ``think_end_token``. Used as-is, this class is a reasoning-only parser.
    - Tools, wrapped (DSML): ``tool_calls_start_token`` opens a section holding calls
      ``tool_call_start_token ... tool_call_end_token``, closed by ``tool_calls_end_token``.
    - Tools, unwrapped (Hermes, Qwen3): leave ``tool_call_start_token`` empty; each
      ``tool_calls_start_token ... tool_call_end_token`` is one call.
    - Tools until the end of output (Llama ``<|python_tag|>``): also leave
      ``tool_call_end_token`` empty; the call is parsed when the output finishes.

    After a section or an unwrapped call ends, the parser returns to content, so later
    sections are parsed too. Whitespace-only content next to tool calls (before the first,
    between two, after the last) is a separator and is dropped, like SGLang's
    ``tool_call_separator``; content with any other character is kept verbatim.
    Subclasses implement ``parse_tool_call`` (and optionally
    ``stream_tool_call``); argument text is append-only.
    """

    think_start_token: ClassVar[Markers] = "<think>"
    think_end_token: ClassVar[Markers] = "</think>"
    tool_calls_start_token: ClassVar[Markers] = ""
    tool_calls_end_token: ClassVar[Markers] = ""
    tool_call_start_token: ClassVar[Markers] = ""
    tool_call_end_token: ClassVar[Markers] = ""
    # Separator the chat format places before a tool section; dropped with the marker.
    tool_calls_prefix: ClassVar[str] = ""
    # The tool section start also ends reasoning when the think end marker is missing.
    tool_calls_start_ends_reasoning: ClassVar[bool] = False
    # A think end marker in content (the model closed thinking twice) is dropped instead of
    # kept as text. Protocol rule, like deepseek-recipe's ExtraEndOfThinking.
    drop_extra_think_end: ClassVar[bool] = False

    _REASONING, _CONTENT, _TOOLS = range(3)

    def __init__(self, enable_thinking: bool, parse_tools: bool = True, tokenizer=None, *,
                 parse_text_tools: bool = False):
        declared = [as_markers(m) for m in (self.think_start_token, self.think_end_token, self.tool_calls_start_token,
                                            self.tool_calls_end_token, self.tool_call_start_token,
                                            self.tool_call_end_token)]
        self.token_markers, self._placeholders = token_markers(tokenizer, [m for ms in declared for m in ms])
        (self._think_start, self._think_end, self._section_start, self._section_end, self._call_start,
         self._call_end) = (tuple(map(self.spell, ms)) for ms in declared)
        # 原生工具文法约束的是文本，工具标记可由普通 token 拼出。自由输出只识别标记 token。
        if parse_text_tools:
            self._section_start, self._section_end, self._call_start, self._call_end = (
                tuple(dict.fromkeys(spelled + literal))
                for spelled, literal in zip((self._section_start, self._section_end, self._call_start,
                                            self._call_end), declared[2:]))
        self._section_markers = tuple(self.tool_calls_prefix + m for m in self._section_start) + self._section_start
        self._state = self._REASONING if enable_thinking else self._CONTENT
        self._at_start = True
        self._parse_tools = parse_tools and bool(self._section_start)
        self._buf = ""
        self._end_search = 0            # call end search offset inside an open call
        self._call_index = 0
        self._call_open = False
        self._call_name: Optional[str] = None
        self._in_gap = True             # no visible content since the last boundary: whitespace may be a separator
        self._seen_tool_call = False
        self._finished = False
        self.missing_reasoning_end = False

    @classmethod
    def get_engine_think_end_token_ids(cls, tokenizer) -> List[int]:
        """Token ids of the (first) think end marker, for the engine's reasoning boundary."""
        markers = as_markers(cls.think_end_token)
        if not markers:
            return []
        return [int(i) for i in tokenizer.encode(markers[0], add_special_tokens=False)]

    def spell(self, text: str) -> str:
        """``text`` with its single-token pieces as they appear in the parser's input (placeholders)."""
        for piece, placeholder in self._placeholders.items():
            text = text.replace(piece, placeholder)
        return text

    def _restore(self, events: List[ParserEvent]) -> List[ParserEvent]:
        """Placeholders that did not form a marker go out as the token's text."""
        for event in events:
            for piece, placeholder in self._placeholders.items():
                if placeholder in event.text:
                    event.text = event.text.replace(placeholder, piece)
                if event.name and placeholder in event.name:
                    event.name = event.name.replace(placeholder, piece)
        return events

    # ---- subclass hooks
    def parse_tool_call(self, text: str) -> Tuple[str, str]:
        """Finish the call: ``text`` is the unconsumed rest of the call including its end marker (if any).

        Returns ``(name, arguments)`` where ``arguments`` is the JSON text not yet returned
        by ``stream_tool_call``. Raises ValueError on malformed input.
        """
        raise NotImplementedError

    def stream_tool_call(self, text: str) -> Optional[Tuple[str, str, int]]:
        """Unfinished call: ``(name, new arguments text, consumed length of text)``, or None if no name yet."""
        return None

    def start_tool_call(self) -> None:
        """Reset per-call state before a new call opens."""

    # ---- OutputParser
    def feed(self, delta_text: str, delta_token_ids: Sequence[int]) -> List[ParserEvent]:
        events: List[ParserEvent] = []
        self._buf += delta_text
        if self._at_start and not self._strip_think_start():
            return events
        while self._step(events):
            pass
        return self._restore(events)

    def finish(self) -> List[ParserEvent]:
        if self._finished:
            return []
        self._finished = True
        events: List[ParserEvent] = []
        if self._state == self._TOOLS:
            if self._call_open and not self._call_end:     # the call runs to the end of the output
                self._close_call(events, self._buf)
            elif self._call_open:
                self._emit_open_call(events, final=True)
        elif self._state == self._CONTENT and self._in_gap and self._seen_tool_call and not self._buf.strip():
            pass                                           # trailing separator
        else:
            kind = ParserEventType.REASONING_DELTA if self._state == self._REASONING else ParserEventType.CONTENT_DELTA
            append_text_event(events, kind, self._buf)
        self._buf = ""
        return self._restore(events)

    # ---- internals
    def _strip_think_start(self) -> bool:
        stripped = self._buf.lstrip()
        offset = len(self._buf) - len(stripped)
        if any(len(stripped) < len(m) and m.startswith(stripped) for m in self._think_start):
            return False   # may still become a think start marker
        self._at_start = False
        marker = next((m for m in self._think_start if stripped.startswith(m)), None)
        if marker is not None:
            self._buf = self._buf[offset + len(marker):]
            self._state = self._REASONING
        return True

    def _find_marker(self, text: str, markers: Sequence[str], start: int = 0) -> Tuple[int, str]:
        """返回最早的完整标记及其实际文本，子类可定义协议允许的标记形式。"""
        return find_marker(text, markers, start)

    def _partial_suffix(self, text: str, markers: Sequence[str]) -> int:
        """返回仍可能构成标记的尾部长度，与完整标记匹配使用相同规则。"""
        return partial_suffix(text, markers)

    def _find_tool_section(self) -> Optional[Tuple[int, int]]:
        start, marker = self._find_marker(self._buf, self._section_start)
        if start < 0:
            return None
        prefix = self.tool_calls_prefix
        begin = start - len(prefix) if prefix and self._buf.endswith(prefix, 0, start) else start
        return begin, start + len(marker)

    def _step(self, events: List[ParserEvent]) -> bool:
        if self._state == self._REASONING:
            return self._step_text(events, True, self._parse_tools and self.tool_calls_start_ends_reasoning)
        if self._state == self._CONTENT:
            return self._step_text(events, False, self._parse_tools)
        return self._step_tools(events)

    def _step_text(self, events: List[ParserEvent], reasoning: bool, tools: bool) -> bool:
        buf = self._buf
        kind = ParserEventType.REASONING_DELTA if reasoning else ParserEventType.CONTENT_DELTA
        think_end, end_marker = self._find_marker(buf, self._think_end) if reasoning else (-1, "")
        section = self._find_tool_section() if tools else None
        if not reasoning and self.drop_extra_think_end:
            extra, extra_marker = self._find_marker(buf, self._think_end)
            if extra >= 0 and (section is None or extra < section[0]):
                self._buf = buf[:extra] + buf[extra + len(extra_marker):]
                PARSER_METRICS["extra_reasoning_end"] += 1
                logger.warning("Extra think end marker in content dropped")
                return True
        if think_end >= 0 and (section is None or think_end < section[0]):
            append_text_event(events, kind, buf[:think_end])
            self._buf = buf[think_end + len(end_marker):]
            self._state, self._in_gap = self._CONTENT, True
            return True
        if not reasoning and self._in_gap and tools:
            before = buf[:section[0]] if section is not None else buf[:len(buf) - self._partial_suffix(
                buf, self._section_markers)]
            if not before.strip():
                if section is None:
                    return False                           # whitespace so far: wait for what follows
                buf = self._buf = buf[section[0]:]         # separator between calls: drop it
                section = (0, section[1] - section[0])
            else:
                self._in_gap = False
        if section is not None:
            append_text_event(events, kind, buf[:section[0]])
            self._buf = buf[section[1]:]
            if reasoning:
                self.missing_reasoning_end = True
                PARSER_METRICS["missing_reasoning_end"] += 1
                logger.warning("Think end marker missing; tool section starts inside reasoning")
            self._state = self._TOOLS
            return True
        end_markers = self._think_end if reasoning or self.drop_extra_think_end else ()
        hold = self._partial_suffix(buf, end_markers + (self._section_markers if tools else ()))
        append_text_event(events, kind, buf[:len(buf) - hold])
        self._buf = buf[len(buf) - hold:]
        return False

    def _step_tools(self, events: List[ParserEvent]) -> bool:
        if not self._call_open:
            if not self._call_start:            # unwrapped: the section is the call
                self._open_call()
                return True
            buf = self._buf
            call, _ = self._find_marker(buf, self._call_start)
            end, end_marker = self._find_marker(buf, self._section_end)
            if end >= 0 and (call < 0 or end < call):
                self._buf = buf[end + len(end_marker):]
                self._state, self._in_gap = self._CONTENT, True
                return True
            if call < 0:   # separators between calls; keep only a possible marker prefix
                hold = self._partial_suffix(buf, self._call_start + self._section_end)
                self._buf = buf[len(buf) - hold:]
                return False
            self._buf = buf[call:]
            self._open_call()
            return True
        end, end_marker = self._find_marker(self._buf, self._call_end, self._end_search) if self._call_end else (-1, "")
        if end < 0:
            self._emit_open_call(events, final=False)
            if self._call_end:
                self._end_search = len(self._buf) - self._partial_suffix(self._buf, self._call_end)
            return False
        end += len(end_marker)
        block, self._buf = self._buf[:end], self._buf[end:]
        self._close_call(events, block)
        if not self._call_start:
            self._state, self._in_gap = self._CONTENT, True
        return True

    def _close_call(self, events: List[ParserEvent], block: str) -> None:
        try:
            name, arguments = self.parse_tool_call(block)
            complete = True
        except ValueError as error:
            logger.warning("Malformed tool call skipped: %s", error)
            PARSER_METRICS["malformed_tool_call"] += 1
            name, arguments, complete = None, "", False
        if complete:
            self._emit_call(events, name, arguments)
            self._seen_tool_call = True
        if self._call_name is not None:
            events.append(ParserEvent(ParserEventType.TOOL_CALL_END, tool_index=self._call_index, complete=complete))
            self._call_index += 1
        self._call_open = False

    def _open_call(self) -> None:
        self._call_open, self._call_name, self._end_search = True, None, 0
        self.start_tool_call()

    def _emit_open_call(self, events: List[ParserEvent], final: bool) -> None:
        partial = self.stream_tool_call(self._buf)
        if partial is not None:
            name, arguments, consumed = partial
            self._buf = self._buf[consumed:]
            self._emit_call(events, name, arguments)
        if final and self._call_name is not None:   # truncated: keep the generated prefix
            events.append(ParserEvent(ParserEventType.TOOL_CALL_END, tool_index=self._call_index, complete=False))

    def _emit_call(self, events: List[ParserEvent], name: str, arguments: str) -> None:
        if self._call_name is None:
            self._call_name = name
            events.append(ParserEvent(ParserEventType.TOOL_CALL_START, tool_index=self._call_index, name=name))
        if arguments:
            events.append(ParserEvent(ParserEventType.TOOL_CALL_ARGUMENTS_DELTA, arguments,
                                      tool_index=self._call_index))
