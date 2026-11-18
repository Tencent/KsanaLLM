# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Per-choice Chat Completions assembly (``ChatStreamProcessor``) and serialization (``ChatCompletionFormatter``)."""

import json
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from openaiapi.output_parsers import PARSER_METRICS, ParserEvent, ParserEventType
from openaiapi.openai_protocol import (ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage,
                                       ChoiceLogprobs, DeltaFunctionCall, DeltaMessage, DeltaToolCall, FunctionCall,
                                       ToolCall)
from utilize.logger import get_logger

logger = get_logger(__name__)

LogprobsConverter = Callable[[list, List[int]], Optional[ChoiceLogprobs]]


class ChatStreamProcessor:
    """Consumes one choice's ``ParserEvent``s and produces ``DeltaMessage``s.

    Owns tool-call ids, ``parallel_tool_calls`` filtering, logprobs alignment and the finish reason.
    Logprobs of tokens the parser is still holding are attached to the next emitted delta.
    """

    def __init__(self, make_tool_call_id: Callable[[str, int], str], *, history_tool_calls: int = 0,
                 parallel_tool_calls: Optional[bool] = True, tool_names: Sequence[str] = (),
                 convert_logprobs: Optional[LogprobsConverter] = None):
        self._make_tool_call_id = make_tool_call_id
        self._history = history_tool_calls
        self._parallel = parallel_tool_calls is not False
        self._tool_names = set(tool_names)
        self._convert_logprobs = convert_logprobs
        self._tool_ids: Dict[int, str] = {}
        self._pending_ids: List[int] = []
        self._pending_logprobs: list = []
        self.has_complete_tool_call = False

    def process(self, events: List[ParserEvent], token_ids: Sequence[int] = (),
                logprobs: Optional[list] = None) -> Tuple[Optional[DeltaMessage], Optional[ChoiceLogprobs]]:
        if self._convert_logprobs is not None and logprobs:
            self._pending_ids.extend(token_ids)
            self._pending_logprobs.extend(logprobs)
        delta = self._delta(events)
        return (delta, self.take_logprobs()) if delta is not None else (None, None)

    def take_logprobs(self) -> Optional[ChoiceLogprobs]:
        if not self._pending_ids:
            return None
        ids, entries = self._pending_ids, self._pending_logprobs
        self._pending_ids, self._pending_logprobs = [], []
        return self._convert_logprobs([entries], ids)

    def finish_reason(self, engine_reason: str) -> str:
        """A normal stop with a complete tool call is ``tool_calls``; other engine reasons are kept."""
        return "tool_calls" if engine_reason == "stop" and self.has_complete_tool_call else engine_reason

    def _delta(self, events: List[ParserEvent]) -> Optional[DeltaMessage]:
        reasoning, content = [], []
        calls: Dict[int, DeltaToolCall] = {}
        for event in events:
            kind, index = event.type, event.tool_index
            if kind is ParserEventType.REASONING_DELTA:
                reasoning.append(event.text)
            elif kind is ParserEventType.CONTENT_DELTA:
                content.append(event.text)
            elif kind is ParserEventType.TOOL_CALL_START:
                if not self._parallel and index > 0:
                    continue
                if self._tool_names and event.name not in self._tool_names:
                    PARSER_METRICS["undeclared_tool_name"] += 1
                    logger.warning("Model called undeclared function %r", event.name)
                tool_id = event.tool_call_id or self._make_tool_call_id(event.name, self._history + index)
                self._tool_ids[index] = tool_id
                calls[index] = DeltaToolCall(id=tool_id, type="function", index=index,
                                             function=DeltaFunctionCall(name=event.name, arguments=""))
            elif index not in self._tool_ids:
                continue
            elif kind is ParserEventType.TOOL_CALL_ARGUMENTS_DELTA:
                call = calls.setdefault(index, DeltaToolCall(index=index, function=DeltaFunctionCall(arguments="")))
                call.function.arguments += event.text
            elif kind is ParserEventType.TOOL_CALL_END and event.complete:
                self.has_complete_tool_call = True
        if not (reasoning or content or calls):
            return None
        delta = DeltaMessage(tool_calls=list(calls.values())) if calls else DeltaMessage()
        if reasoning:
            delta.reasoning_content = "".join(reasoning)
        if content:
            delta.content = "".join(content)
        return delta


class ChatCompletionFormatter:
    """Serializes deltas as SSE chunks, or folds them into a ``ChatCompletionResponse``."""

    def __init__(self, request_id: str, model_name: str):
        self.request_id = request_id
        self.model_name = model_name
        self.created = int(time.time())

    def format_stream_chunk(self, index: int, delta: Optional[DeltaMessage] = None,
                            finish_reason: Optional[str] = None, logprobs: Optional[ChoiceLogprobs] = None,
                            usage: Optional[dict] = None, times: Optional[dict] = None) -> str:
        choice = {"index": index,
                  "delta": delta.model_dump(exclude_unset=True, exclude_none=True) if delta is not None else {},
                  "logprobs": logprobs.model_dump() if logprobs is not None else None,
                  "finish_reason": finish_reason}
        chunk = {"id": self.request_id, "object": "chat.completion.chunk", "created": self.created,
                 "model": self.model_name, "choices": [choice]}
        if usage:
            chunk["usage"] = usage
        if times:
            chunk["times"] = times
        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    def format_response(self, choices: List[Tuple[List[DeltaMessage], List[ChoiceLogprobs], str]],
                        role: str, usage, times=None, echo: str = "") -> ChatCompletionResponse:
        """``choices``: per choice, its deltas, logprobs chunks and finish reason."""
        response_choices = []
        for index, (deltas, logprobs, finish_reason) in enumerate(choices):
            reasoning = "".join(delta.reasoning_content or "" for delta in deltas)
            content = echo + "".join(delta.content or "" for delta in deltas)
            calls: Dict[int, List[str]] = {}
            for delta in deltas:
                for call in delta.tool_calls:
                    merged = calls.setdefault(call.index, [call.id, "", ""])
                    merged[1] += call.function.name or ""
                    merged[2] += call.function.arguments or ""
            message = ChatMessage(role=role, reasoning_content=reasoning or None, content=content or None,
                                  tool_calls=[ToolCall(id=tool_id, function=FunctionCall(name=name, arguments=args))
                                              for tool_id, name, args in calls.values()])
            entries = [entry for chunk in logprobs for entry in chunk.content]
            response_choices.append(ChatCompletionResponseChoice(
                index=index, message=message, finish_reason=finish_reason,
                logprobs=ChoiceLogprobs(content=entries) if entries else None))
        response = ChatCompletionResponse(id=self.request_id, created=self.created, model=self.model_name,
                                          choices=response_choices, usage=usage, times=times)
        return ChatCompletionResponse(**response.model_dump(exclude_none=True))
