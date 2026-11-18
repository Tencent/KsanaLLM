# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""``OutputParser``: a reasoning parser followed by a ``ToolParser`` (the default composition).

Same composition as vLLM's ``DelegatingParser``. The reasoning part is either an existing
``ReasoningParser`` or a native ``BaseOutputParser`` (whose content events go to the tool
parser). With a ``ReasoningParser`` the streaming hand-off mirrors
``KsanaOpenAIServingChat._chat_completion_stream_generator`` so that existing parsers keep
their streaming behavior; non-streaming folds the stream.
"""

from typing import Dict, List, Optional, Sequence, Union

from openaiapi.openai_protocol import ChatCompletionRequest, DeltaMessage
from openaiapi.reasoning import ReasoningParser
from openaiapi.tool_parsers import ToolParser

from .abstract_output_parser import BaseOutputParser, ParserEvent, ParserEventType, append_text_event


class OutputParser(BaseOutputParser):
    """Reasoning first, then the remaining content goes to the tool parser. Either part may be None."""

    def __init__(self, reasoning_parser: Union[ReasoningParser, BaseOutputParser, None],
                 tool_parser: Optional[ToolParser], request: ChatCompletionRequest, *,
                 keep_tool_call_ids: bool = True):
        self.reasoning, self.tool, self.request = reasoning_parser, tool_parser, request
        if isinstance(reasoning_parser, BaseOutputParser):   # its input carries the marker placeholders
            self.token_markers, self.spell = reasoning_parser.token_markers, reasoning_parser.spell
        # Pass the ids the tool parser sets on DeltaToolCall (v1 keeps them unless ids are history-based).
        self.keep_tool_call_ids = keep_tool_call_ids
        self._text = ""
        self._ids: List[int] = []
        self._reasoning_done = False
        self._pending, self._pending_ids = "", []
        self._calls: Dict[int, List] = {}   # tool index -> [started, arguments held until the name arrives]
        self._finished = False

    def feed(self, delta_text: str, delta_token_ids: Sequence[int]) -> List[ParserEvent]:
        if isinstance(self.reasoning, BaseOutputParser):
            return self._route(self.reasoning.feed(delta_text, delta_token_ids))
        previous_text, previous_ids = self._text, self._ids
        self._text = previous_text + delta_text
        self._ids = previous_ids + list(delta_token_ids)
        delta_ids = list(delta_token_ids)
        reasoning, tool = self.reasoning, self.tool
        if tool is None and reasoning is None:
            message = DeltaMessage(content=delta_text)
        elif tool is None:
            message = reasoning.extract_reasoning_content_streaming(
                previous_text, self._text, delta_text, previous_ids, self._ids, delta_ids)
            if message and message.content and hasattr(reasoning, "strip_content_streaming"):
                stripped = reasoning.strip_content_streaming(previous_text, self._text)
                message.content = stripped.content if stripped else None
        elif (reasoning is not None and not self._reasoning_done
              and reasoning._in_reasoning):  # pylint: disable=protected-access
            message = reasoning.extract_reasoning_content_streaming(
                previous_text, self._text, delta_text, previous_ids, self._ids, delta_ids)
            if reasoning.is_reasoning_end(delta_ids) or not reasoning._in_reasoning:  # pylint: disable=protected-access
                # Reasoning ended: the rest of this delta waits for the tool parser.
                self._reasoning_done = True
                self._pending_ids = reasoning.extract_content_ids(delta_ids)
                self._pending = (message.content or "") if message else ""
                if message:
                    message.content = None
                self._pending += getattr(reasoning, "_buffer", "")
                if hasattr(reasoning, "_buffer"):
                    reasoning._buffer = ""  # pylint: disable=protected-access
        else:
            if self._pending:
                delta_text, delta_ids = self._pending + delta_text, self._pending_ids + delta_ids
                previous_text, previous_ids = self._text[:-len(delta_text)], self._ids[:len(self._ids) - len(delta_ids)]
                self._pending, self._pending_ids = "", []
            message = tool.extract_tool_calls_streaming(
                previous_text=previous_text, current_text=self._text, delta_text=delta_text,
                previous_token_ids=previous_ids, current_token_ids=self._ids, delta_token_ids=delta_ids,
                request=self.request)
        return self._events(message)

    def finish(self) -> List[ParserEvent]:
        if self._finished:
            return []
        self._finished = True
        events: List[ParserEvent] = []
        if isinstance(self.reasoning, BaseOutputParser):
            events += self._route(self.reasoning.finish())
        elif self._pending:
            pending, self._pending = self._pending, ""
            events += self._events(self._tool_delta(pending) if self.tool else DeltaMessage(content=pending))
        if isinstance(self.reasoning, ReasoningParser):
            final = self.reasoning.flush_streaming()
            if final and self.tool is not None and final.content:
                tools = self._tool_delta(final.content)
                final.content = tools.content if tools else None
                final.tool_calls = tools.tool_calls if tools else []
            events += self._events(final)
        if self.tool is not None:
            events += self._events(self.tool.flush_streaming(self._text))
        events += [ParserEvent(ParserEventType.TOOL_CALL_END, tool_index=index)
                   for index, (started, _) in self._calls.items() if started]
        return events

    def _route(self, events: List[ParserEvent]) -> List[ParserEvent]:
        """Native reasoning parser: pass its events through, feed its content to the tool parser."""
        if self.tool is None:
            return events
        routed: List[ParserEvent] = []
        for event in events:
            if event.type is not ParserEventType.CONTENT_DELTA:
                routed.append(event)
                continue
            previous = self._text
            self._text += event.text
            routed += self._events(self.tool.extract_tool_calls_streaming(
                previous_text=previous, current_text=self._text, delta_text=event.text, previous_token_ids=[],
                current_token_ids=[], delta_token_ids=[], request=self.request))
        return routed

    def _tool_delta(self, text: str) -> Optional[DeltaMessage]:
        return self.tool.extract_tool_calls_streaming(self._text, self._text, text, self._ids, self._ids, [],
                                                      self.request)

    def _events(self, message: Optional[DeltaMessage]) -> List[ParserEvent]:
        events: List[ParserEvent] = []
        if message is None:
            return events
        append_text_event(events, ParserEventType.REASONING_DELTA, message.reasoning_content or "")
        append_text_event(events, ParserEventType.CONTENT_DELTA, message.content or "")
        for call in message.tool_calls or []:
            state = self._calls.setdefault(call.index, [False, ""])
            function = call.function
            name, arguments = (function.name, function.arguments or "") if function else (None, "")
            if not state[0] and name:
                state[0] = True
                events.append(ParserEvent(ParserEventType.TOOL_CALL_START, tool_index=call.index, name=name,
                                          tool_call_id=call.id if self.keep_tool_call_ids else None))
                arguments, state[1] = state[1] + arguments, ""
            if not state[0]:
                state[1] += arguments
            elif arguments:
                events.append(ParserEvent(ParserEventType.TOOL_CALL_ARGUMENTS_DELTA, arguments, tool_index=call.index))
        return events
