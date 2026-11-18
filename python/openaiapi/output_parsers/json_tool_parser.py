# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Tool calls generated under the JSON schema of a named or ``required`` tool choice.

Without a native structural tag, ``RequestConverter._get_guided_json_from_tool``
constrains generation to plain JSON, independent of the model's tool format:

- named function: the output is the arguments object itself;
- ``required``: the output is ``[{"name": ..., "parameters": {...}}, ...]``.

Arguments are streamed as raw generated text, so streaming and non-streaming agree.
Equivalent to SGLang's ``JsonArrayParser``; ``OutputParser`` combines it with any reasoning parser.
"""

import json
from typing import List, Optional, Sequence, Union

from openaiapi.openai_protocol import (ChatCompletionNamedToolChoiceParam, ChatCompletionRequest,
                                       DeltaFunctionCall, DeltaMessage, DeltaToolCall,
                                       ExtractedToolCallInformation, FunctionCall, ToolCall)
from openaiapi.tool_parsers import ToolParser


class JsonToolParser(ToolParser):

    def __init__(self, request: ChatCompletionRequest):
        super().__init__()
        choice = request.tool_choice
        self.function_name = choice.function.name if isinstance(choice, ChatCompletionNamedToolChoiceParam) else None
        self._text = ""
        # required: incremental JSON scan of the call array
        self._pos = self._depth = 0
        self._in_string = self._escape = False
        self._expect = None        # "key" / "value" at object depth 2
        self._key = self._key_start = None
        self._name_start = None
        self._call: Optional[dict] = None
        self._index = 0

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        deltas = [self.extract_tool_calls_streaming("", model_output, model_output, [], [], [], request),
                  self.flush_streaming(model_output)]
        calls: dict = {}
        for delta in filter(None, deltas):
            for call in delta.tool_calls:
                merged = calls.setdefault(call.index, ["", ""])
                merged[0] += call.function.name or ""
                merged[1] += call.function.arguments or ""
        tool_calls = [ToolCall(function=FunctionCall(name=name, arguments=args)) for name, args in calls.values()]
        return ExtractedToolCallInformation(tools_called=bool(tool_calls), tool_calls=tool_calls, content=None)

    def extract_tool_calls_streaming(self, previous_text: str, current_text: str, delta_text: str,
                                     previous_token_ids: Sequence[int], current_token_ids: Sequence[int],
                                     delta_token_ids: Sequence[int],
                                     request: ChatCompletionRequest) -> Union[DeltaMessage, None]:
        if not delta_text:
            return None
        if self.function_name is not None:
            return self._delta(0, self.function_name if self._index == 0 else None, delta_text, start=True)
        self._text += delta_text
        calls = self._scan()
        return DeltaMessage(tool_calls=calls) if calls else None

    def flush_streaming(self, current_text: str) -> Union[DeltaMessage, None]:
        if self.function_name is not None:   # named choice always yields its call
            return self._delta(0, self.function_name, "", start=True) if self._index == 0 else None
        calls: List[DeltaToolCall] = []
        if self._call is not None and self._call["name"] is not None:   # truncated call
            self._emit(calls, end=len(self._text))
        return DeltaMessage(tool_calls=calls) if calls else None

    def _delta(self, index: int, name: Optional[str], arguments: str, start: bool = False) -> DeltaMessage:
        if start and name is not None:
            self._index = 1
        return DeltaMessage(tool_calls=[DeltaToolCall(index=index, function=DeltaFunctionCall(name=name,
                                                                                              arguments=arguments))])

    def _emit(self, calls: List[DeltaToolCall], end: int) -> None:
        """Emit the open call's name once, then its parameters text up to ``end``."""
        call = self._call
        name = None if call["started"] else call["name"]
        call["started"] = True
        arguments = ""
        if call["params_start"] is not None:
            stop = min(end, call["params_end"] or end)
            arguments = self._text[call["params_start"] + call["sent"]:stop]
            call["sent"] += len(arguments)
        if name is not None or arguments:
            calls.append(DeltaToolCall(index=call["index"], function=DeltaFunctionCall(name=name, arguments=arguments)))

    def _scan(self) -> List[DeltaToolCall]:
        calls: List[DeltaToolCall] = []
        text = self._text
        for pos in range(self._pos, len(text)):
            char = text[pos]
            if self._in_string:
                if self._escape:
                    self._escape = False
                elif char == "\\":
                    self._escape = True
                elif char == '"':
                    self._in_string = False
                    self._string_end(pos)
                continue
            if char == '"':
                self._in_string = True
                if self._depth == 2 and self._expect == "key":
                    self._key_start = pos
                elif self._depth == 2 and self._expect == "value" and self._key == "name":
                    self._name_start = pos
            elif char in "{[":
                self._depth += 1
                if self._depth == 2 and char == "{":
                    self._call = {"index": self._index, "name": None, "params_start": None, "params_end": None,
                                  "sent": 0, "started": False}
                    self._expect = "key"
                elif self._depth == 3 and self._expect == "value" and self._key == "parameters":
                    self._call["params_start"] = pos
            elif char in "}]":
                self._depth -= 1
                if self._depth == 2 and self._expect == "value" and self._key == "parameters":
                    self._call["params_end"] = pos + 1
                    self._expect = None
                elif self._depth == 1 and self._call is not None:
                    if self._call["name"] is not None:
                        if self._call["params_start"] is None:
                            self._call.update(params_start=0, params_end=0)
                            calls.append(DeltaToolCall(index=self._call["index"], function=DeltaFunctionCall(
                                name=None if self._call["started"] else self._call["name"], arguments="{}")))
                        else:
                            self._emit(calls, end=pos)
                        self._index += 1
                    self._call = None
            elif self._depth == 2:
                if char == ":":
                    self._expect = "value"
                elif char == ",":
                    self._expect = "key"
        self._pos = len(text)
        if self._call is not None and self._call["name"] is not None:
            self._emit(calls, end=len(text))
        return calls

    def _string_end(self, pos: int) -> None:
        if self._depth != 2:
            return
        if self._expect == "key" and self._key_start is not None:
            self._key = json.loads(self._text[self._key_start:pos + 1])
            self._key_start = None
        elif self._expect == "value" and self._name_start is not None:
            self._call["name"] = json.loads(self._text[self._name_start:pos + 1])
            self._name_start = None
