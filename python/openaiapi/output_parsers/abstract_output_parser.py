# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""``BaseOutputParser`` and ``ParserEvent``: per-choice output parsing for Chat Completions v2.

A ``BaseOutputParser`` turns decoded text deltas into ``ParserEvent`` objects.
Streaming and non-streaming responses share the same events: a non-streaming
response is the fold of all events.
"""

import collections
import enum
import functools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

from utilize.logger import get_logger

logger = get_logger(__name__)

# Parser anomaly counters (e.g. ``missing_reasoning_end``). Read by tests and
# exported by whoever wires a metrics backend.
PARSER_METRICS: collections.Counter = collections.Counter()


class ParserEventType(enum.Enum):
    REASONING_DELTA = enum.auto()
    CONTENT_DELTA = enum.auto()
    TOOL_CALL_START = enum.auto()        # tool_index, name, optional protocol tool_call_id
    TOOL_CALL_ARGUMENTS_DELTA = enum.auto()  # tool_index, text (append-only JSON fragment)
    TOOL_CALL_END = enum.auto()          # tool_index, complete


@dataclass(slots=True)
class ParserEvent:
    type: ParserEventType
    text: str = ""
    tool_index: int = -1
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    complete: bool = True


class BaseOutputParser:
    """One instance per choice. ``finish`` is called exactly once and flushes everything held."""

    # Token id -> placeholder character for marker tokens recognized by id (see ``token_markers``).
    # The detokenizer writes the placeholder for those ids, so text the model spelled with ordinary
    # tokens never matches a marker.
    token_markers: Dict[int, str] = {}

    def spell(self, text: str) -> str:
        """``text`` as this parser receives it when the model generated its marker tokens."""
        return text

    def feed(self, delta_text: str, delta_token_ids: Sequence[int]) -> List[ParserEvent]:
        raise NotImplementedError

    def finish(self) -> List[ParserEvent]:
        raise NotImplementedError


def append_text_event(events: List[ParserEvent], kind: ParserEventType, text: str) -> None:
    """Append text, merging with a trailing event of the same kind."""
    if not text:
        return
    if events and events[-1].type is kind:
        events[-1].text += text
    else:
        events.append(ParserEvent(kind, text))


def partial_suffix(text: str, markers: Sequence[str]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a marker."""
    hold = 0
    for marker in markers:
        for size in range(min(len(marker) - 1, len(text)), hold, -1):
            if text.endswith(marker[:size]):
                hold = size
                break
    return hold


Markers = Union[str, Sequence[str]]


def as_markers(markers: Markers) -> Tuple[str, ...]:
    """A marker declaration (one string or several) as a tuple without empty strings."""
    return tuple(m for m in ((markers,) if isinstance(markers, str) else markers) if m)


def find_marker(text: str, markers: Sequence[str], start: int = 0) -> Tuple[int, str]:
    """Earliest ``(position, marker)`` of any marker at or after ``start``; ``(-1, "")`` if none."""
    best = (-1, "")
    for marker in markers:
        pos = text.find(marker, start)
        if pos >= 0 and (best[0] < 0 or pos < best[0]):
            best = (pos, marker)
    return best


_PLACEHOLDER_BASE = 0xF0000   # Unicode plane 15 private use: never produced by a tokenizer


@functools.lru_cache(maxsize=64)
def _single_token_pieces(tokenizer, markers: Tuple[str, ...]) -> Tuple[Tuple[str, int], ...]:
    """Vocabulary entries (added tokens when the tokenizer lists them) that occur in a marker."""
    vocab_fn = getattr(tokenizer, "get_added_vocab", None) or getattr(tokenizer, "get_vocab", None)
    pieces = []
    for piece, token_id in (vocab_fn() if vocab_fn else {}).items():
        # Only tokens decoding to their own text even with skip_special_tokens: the placeholder replaces it.
        if (len(piece) > 1 and any(piece in marker for marker in markers)
                and tokenizer.decode([token_id], skip_special_tokens=True) == piece):
            pieces.append((piece, int(token_id)))
    return tuple(sorted(pieces, key=lambda item: -len(item[0])))


def token_markers(tokenizer, markers: Sequence[str]) -> Tuple[Dict[int, str], Dict[str, str]]:
    """Single-token pieces of ``markers`` (e.g. ``</think>``, ``｜DSML｜``) and their placeholders.

    Returns ``(token id -> placeholder, piece -> placeholder)``. Such a piece is a marker only when the
    model generated that token, as in deepseek-recipe and SGLang; the same text spelled with ordinary
    tokens is content. Empty without a tokenizer (text matching, e.g. for parsers fed raw text).
    """
    if tokenizer is None:
        return {}, {}
    pieces = _single_token_pieces(tokenizer, tuple(markers))
    by_piece = {piece: chr(_PLACEHOLDER_BASE + i) for i, (piece, _) in enumerate(pieces)}
    return {token_id: by_piece[piece] for piece, token_id in pieces}, by_piece
