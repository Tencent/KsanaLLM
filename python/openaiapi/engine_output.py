# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Engine output for Chat Completions v2: cumulative snapshots to per-choice deltas, incremental decode."""

from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Set, Tuple, Union



def determine_finish_reason(ksana_output: Any, choice_index: int = 0) -> str:
    """读取 C++ 停止判断给出的每个 choice 原因；旧输出默认返回 stop。"""
    reasons = getattr(ksana_output, "finish_reasons", [])
    return reasons[choice_index] if 0 <= choice_index < len(reasons) and reasons[choice_index] else "stop"


class EngineError(RuntimeError):
    """The engine reported a failed ``finish_status``."""


@dataclass(slots=True)
class EngineOutputDelta:
    choice_index: int
    token_ids: List[int]
    logprobs: Optional[list] = None        # one entry per token in ``token_ids``
    finish_reason: Optional[str] = None    # set only on the final delta of a choice
    matched_stop: Union[None, int, str] = None  # set only on the final delta of a choice


def extract_matched_stop(output: Any, choice_index: int = 0) -> Union[None, int, str]:
    """Safely extract per-choice ``matched_stop`` from engine output or legacy mocks."""
    if output is None:
        return None
    raw = getattr(output, "matched_stop", None)
    if raw is None:
        return None
    if isinstance(raw, (str, int)) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, Sequence):
        if 0 <= choice_index < len(raw):
            item = raw[choice_index]
            if isinstance(item, (str, int)) and not isinstance(item, bool):
                return item
        return None
    return None


def _normalize_stop_token_ids(stop_token_ids: Optional[Sequence[int]]) -> Set[int]:
    if not stop_token_ids:
        return set()
    return {
        int(tid)
        for tid in stop_token_ids
        if isinstance(tid, int) and not isinstance(tid, bool)
    }


def trim_trailing_stop_token(
    token_ids: Sequence[int],
    *,
    finish_reason: Optional[str],
    matched_stop: Union[None, int, str],
    stop_token_ids: Optional[Sequence[int]] = None,
    no_stop_trim: bool = False,
) -> Tuple[List[int], Union[None, int, str]]:
    """Trim a trailing stop token for mocks or legacy outputs without C++ stop trimming."""
    tokens = list(token_ids)
    stop_set = _normalize_stop_token_ids(stop_token_ids)
    if (
        not no_stop_trim
        and tokens
        and stop_set
        and tokens[-1] in stop_set
        and (finish_reason == "stop" or matched_stop == tokens[-1])
    ):
        trimmed = tokens.pop()
        if matched_stop is None:
            matched_stop = trimmed
    return tokens, matched_stop


class EngineOutputStream:
    """Wraps ``PyAsyncStreamingIterator`` (or a non-streaming output) and yields ``EngineOutputDelta``.

    The engine reports cumulative tokens per choice; deltas are computed here. After the
    last snapshot every choice gets a final delta carrying its finish reason and matched stop.
    When ``stop_token_ids`` are provided and ``no_stop_trim`` is False, at most one trailing
    stop token is held back as a fallback trim for mocks or un-trimmed outputs.
    """

    def __init__(
        self,
        output: Any,
        streaming: bool,
        num_choices: int = 1,
        *,
        stop_token_ids: Optional[Sequence[int]] = None,
        no_stop_trim: bool = False,
    ):
        self._output = output
        self._streaming = streaming
        self._num_choices = num_choices
        self._stop_token_ids = _normalize_stop_token_ids(stop_token_ids)
        self._no_stop_trim = bool(no_stop_trim)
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
        seen_lengths: List[int] = []
        emitted_counts: List[int] = []
        held: Dict[int, Tuple[int, Any]] = {}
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
                if index >= len(seen_lengths):
                    grow = index + 1 - len(seen_lengths)
                    seen_lengths.extend([0] * grow)
                    emitted_counts.extend([0] * grow)
                prev_len = seen_lengths[index]
                total_len = len(tokens)
                if total_len <= prev_len:
                    continue
                new = list(tokens[prev_len:])
                seen_lengths[index] = total_len
                logprobs = all_logprobs[index] if index < len(all_logprobs) else None
                logprobs = (
                    list(logprobs[len(logprobs) - len(new):])
                    if logprobs and len(logprobs) >= len(new)
                    else None
                )
                if index in held:
                    prev_tok, prev_lp = held.pop(index)
                    if prev_lp is not None and logprobs is None:
                        emitted_counts[index] += 1
                        yield EngineOutputDelta(index, [prev_tok], [prev_lp])
                    else:
                        new.insert(0, prev_tok)
                        if logprobs is not None:
                            logprobs.insert(0, prev_lp)
                if self._stop_token_ids and not self._no_stop_trim and new[-1] in self._stop_token_ids:
                    held_tok = new.pop()
                    held_lp = logprobs.pop() if logprobs else None
                    held[index] = (held_tok, held_lp)
                if not new:
                    continue
                emitted_counts[index] += len(new)
                yield EngineOutputDelta(index, new, logprobs if logprobs else None)
        total_choices = max(len(seen_lengths), self._num_choices)
        final_reasons: List[str] = []
        final_matched: List[Union[None, int, str]] = []
        for index in range(total_choices):
            reason = determine_finish_reason(self.last_output, choice_index=index)
            matched = extract_matched_stop(self.last_output, choice_index=index)
            held_entry = held.pop(index, None)
            if held_entry is not None:
                held_tok, held_lp = held_entry
                if reason == "stop" or matched == held_tok:
                    if matched is None:
                        matched = held_tok
                else:
                    emitted_counts += [0] * (index + 1 - len(emitted_counts))
                    emitted_counts[index] += 1
                    yield EngineOutputDelta(
                        index,
                        [held_tok],
                        [held_lp] if held_lp is not None else None,
                    )
            final_reasons.append(reason)
            final_matched.append(matched)
        self.completion_tokens = sum(emitted_counts)
        for index in range(total_choices):
            yield EngineOutputDelta(
                index,
                [],
                None,
                final_reasons[index],
                final_matched[index],
            )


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

    def _safe_decode(self, token_ids: Sequence[int]) -> str:
        try:
            return self._tokenizer.decode(token_ids, **self._kwargs)
        except TypeError:
            return self._tokenizer.decode(
                token_ids, skip_special_tokens=self._kwargs["skip_special_tokens"]
            )

    def _decode(self, new_token_ids: Sequence[int], flush: bool = False) -> str:
        """Window decode of ordinary tokens; ``flush`` returns all held text (a marker token follows)."""
        self.token_ids.extend(new_token_ids)
        prefix = (
            self._safe_decode(self.token_ids[self._prefix_offset:self._read_offset])
            if self._read_offset > self._prefix_offset
            else ""
        )
        if flush:
            text = (
                self._safe_decode(self.token_ids[self._prefix_offset:])
                if self.token_ids[self._prefix_offset:]
                else prefix
            )
            self._prefix_offset = self._read_offset = len(self.token_ids)
            return text[len(prefix):]
        text = (
            self._safe_decode(self.token_ids[self._prefix_offset:])
            if self.token_ids[self._prefix_offset:]
            else prefix
        )
        if len(text) <= len(prefix) or text.endswith("\ufffd"):
            return ""
        self._prefix_offset, self._read_offset = self._read_offset, len(self.token_ids)
        return text[len(prefix):]

    def flush(self) -> str:
        """Flush any held incomplete UTF-8 characters at stream end."""
        return self._decode([], flush=True)
