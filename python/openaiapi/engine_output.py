# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Engine output for Chat Completions v2: cumulative snapshots to per-choice deltas, incremental decode."""

from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

from openaiapi.request_converter import RequestConverter


class EngineError(RuntimeError):
    """The engine reported a failed ``finish_status``."""


@dataclass(slots=True)
class EngineOutputDelta:
    choice_index: int
    token_ids: List[int]
    logprobs: Optional[list] = None        # one entry per token in ``token_ids``
    finish_reason: Optional[str] = None    # set only on the final delta of a choice


class EngineOutputStream:
    """Wraps ``PyAsyncStreamingIterator`` (or a non-streaming output) and yields ``EngineOutputDelta``.

    The engine reports cumulative tokens per choice; deltas are computed here. After the
    last snapshot every choice gets a final delta carrying its finish reason.
    """

    def __init__(self, output: Any, streaming: bool, num_choices: int = 1):
        self._output = output
        self._streaming = streaming
        self._num_choices = num_choices
        self.last_output: Any = None
        self.completion_tokens = 0

    def abort(self) -> None:
        abort = getattr(self._output, "abort", None)
        if callable(abort):
            abort()

    async def _snapshots(self):
        if not self._streaming:
            yield self._output
            return
        async for output in self._output:
            yield output

    async def __aiter__(self) -> AsyncIterator[EngineOutputDelta]:
        lengths: List[int] = []
        async for output in self._snapshots():
            if output is None:
                continue
            status = getattr(output, "finish_status", None)
            if status is not None and hasattr(status, "OK") and not status.OK():
                message = status.GetMessage() if hasattr(status, "GetMessage") else ""
                raise EngineError(message or "Generation failed")
            self.last_output = output
            all_logprobs = getattr(output, "logprobs", None) or []
            for index, tokens in enumerate(output.output_tokens):
                lengths += [0] * (index + 1 - len(lengths))
                new = list(tokens[lengths[index]:])
                if not new:
                    continue
                lengths[index] = len(tokens)
                logprobs = all_logprobs[index] if index < len(all_logprobs) else None
                logprobs = logprobs[len(logprobs) - len(new):] if logprobs and len(logprobs) >= len(new) else None
                yield EngineOutputDelta(index, new, logprobs)
        self.completion_tokens = sum(lengths)
        finish_reason = RequestConverter._determine_finish_reason  # pylint: disable=protected-access
        for index in range(max(len(lengths), self._num_choices)):
            yield EngineOutputDelta(index, [], None, finish_reason(self.last_output, choice_index=index))


class IncrementalDetokenizer:
    """Per-choice incremental decode (vLLM style): decode a short window instead of the whole output.

    Text ending in an incomplete UTF-8 character is held until the next token completes it.
    ``token_markers`` (the output parser's) maps marker token ids to placeholders written in their
    place, so the parser can tell a generated marker token from the same text in ordinary tokens.
    """

    def __init__(self, tokenizer, skip_special_tokens: bool = True, spaces_between_special_tokens: bool = True,
                 token_markers: Optional[Dict[int, str]] = None):
        self._tokenizer = tokenizer
        self._kwargs = dict(skip_special_tokens=skip_special_tokens,
                            spaces_between_special_tokens=spaces_between_special_tokens)
        self._markers = token_markers or {}
        self.token_ids: List[int] = []
        self._prefix_offset = 0
        self._read_offset = 0

    def decode(self, new_token_ids: Sequence[int]) -> str:
        if not self._markers:
            return self._decode(new_token_ids)
        text, run = [], []
        for token_id in new_token_ids:
            if token_id in self._markers:
                text += [self._decode(run, flush=True), self._markers[token_id]]
                run = []
            else:
                run.append(token_id)
        return "".join(text) + self._decode(run)

    def _decode(self, new_token_ids: Sequence[int], flush: bool = False) -> str:
        """Window decode of ordinary tokens; ``flush`` returns all held text (a marker token follows)."""
        self.token_ids.extend(new_token_ids)
        if flush:
            prefix = self._tokenizer.decode(self.token_ids[self._prefix_offset:self._read_offset], **self._kwargs)
            text = self._tokenizer.decode(self.token_ids[self._prefix_offset:], **self._kwargs)
            self._prefix_offset = self._read_offset = len(self.token_ids)
            return text[len(prefix):]
        prefix = self._tokenizer.decode(self.token_ids[self._prefix_offset:self._read_offset], **self._kwargs)
        text = self._tokenizer.decode(self.token_ids[self._prefix_offset:], **self._kwargs)
        if len(text) <= len(prefix) or text.endswith("\ufffd"):
            return ""
        self._prefix_offset, self._read_offset = self._read_offset, len(self.token_ids)
        return text[len(prefix):]
