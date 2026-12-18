# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Bounded, thread-safe LRU token cache with batch-miss encoding for text spans.

Designed for prompt tokenizers that split prompts around control/special tokens
and encode the intervening plain-text spans (such as system prompts, tool
schemas, and multi-turn conversation history).
"""

import os
import threading
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# Estimated per-entry Python object overhead (SpanEntry, bytes headers, OrderedDict node).
_CHARGE_OVERHEAD = 256
# Estimated bytes per token when falling back to a tuple of Python ints.
_FALLBACK_TOKEN_BYTES = 40


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if not val:
        return default
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class PlainSpanCacheConfig:
    """Configuration for bounded span token caching and batch miss encoding."""

    enabled: bool = False
    min_bytes: int = 128
    max_entry_bytes: int = 4 << 20
    max_bytes: int = 32 << 20
    max_entries: int = 20000
    batch_enabled: bool = False

    @classmethod
    def from_env(cls) -> "PlainSpanCacheConfig":
        return cls(
            enabled=_env_bool("KSANA_TOKENIZER_CACHE_ENABLED", False),
            min_bytes=_env_int("KSANA_TOKENIZER_CACHE_MIN_BYTES", 128),
            max_entry_bytes=max(1, _env_int("KSANA_TOKENIZER_CACHE_MAX_ENTRY_BYTES", 4 << 20)),
            max_bytes=max(1, _env_int("KSANA_TOKENIZER_CACHE_MAX_BYTES", 32 << 20)),
            max_entries=max(1, _env_int("KSANA_TOKENIZER_CACHE_MAX_ENTRIES", 20000)),
            batch_enabled=_env_bool("KSANA_TOKENIZER_BATCH_ENABLED", False),
        )


@dataclass(frozen=True)
class SpanEntry:
    """Token ids for one span, packed as unsigned int bytes when possible."""

    payload: Optional[bytes]
    fallback_ids: Optional[Tuple[int, ...]]
    tokens: int
    charged: int

    @classmethod
    def from_ids(cls, ids: Iterable[int], text_bytes_len: int) -> "SpanEntry":
        values = ids if isinstance(ids, (list, tuple)) else list(ids)
        try:
            payload = array("I", values).tobytes()
        except (OverflowError, TypeError):
            fallback = values if isinstance(values, tuple) else tuple(values)
            return cls(None, fallback, len(fallback),
                       text_bytes_len + len(fallback) * _FALLBACK_TOKEN_BYTES + _CHARGE_OVERHEAD)
        return cls(payload, None, len(values), text_bytes_len + len(payload) + _CHARGE_OVERHEAD)

    def ids(self) -> Sequence[int]:
        return memoryview(self.payload).cast("I") if self.payload is not None else self.fallback_ids


class PlainSpanTokenCache:
    """Thread-safe byte- and entry-bounded LRU cache for plain-text span token ids."""

    def __init__(self, config: Optional[PlainSpanCacheConfig] = None):
        self.config = config or PlainSpanCacheConfig.from_env()
        self._lock = threading.Lock()
        self._entries: "OrderedDict[bytes, SpanEntry]" = OrderedDict()
        self._ready_bytes = 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._ready_bytes = 0

    def get(self, text_bytes: bytes) -> Optional[Sequence[int]]:
        if not self._lookup_enabled(text_bytes):
            return None
        with self._lock:
            entry = self._entries.get(text_bytes)
            if entry is None:
                return None
            self._entries.move_to_end(text_bytes)
            return entry.ids()

    def put(self, text_bytes: bytes, ids: Sequence[int]) -> Optional[SpanEntry]:
        """Cache ``ids`` for ``text_bytes``; ``None`` when the span is not worth caching."""
        if not self._lookup_enabled(text_bytes):
            return None
        entry = SpanEntry.from_ids(ids, len(text_bytes))
        if not self._is_entry_cacheable(text_bytes, entry):
            return None

        with self._lock:
            existing = self._entries.get(text_bytes)
            if existing is not None:
                self._entries.move_to_end(text_bytes)
                return existing

            self._entries[text_bytes] = entry
            self._ready_bytes += entry.charged
            while self._ready_bytes > self.config.max_bytes or len(self._entries) > self.config.max_entries:
                _, evicted = self._entries.popitem(last=False)
                self._ready_bytes -= evicted.charged
        return entry

    def encode_spans(
        self,
        texts: Sequence[str],
        encode_single: Callable[[str], List[int]],
        encode_batch: Optional[Callable[[List[str]], List[List[int]]]] = None,
    ) -> List[Sequence[int]]:
        """Encode ``texts`` in order, reusing cached spans and batching unique misses."""
        if not texts:
            return []

        if not self.config.enabled:
            return self._encode_misses(texts, encode_single, encode_batch)

        results: List[Optional[Sequence[int]]] = [None] * len(texts)
        # Group identical non-empty spans by UTF-8 bytes before acquiring the cache lock.
        unique: Dict[bytes, List[int]] = {}
        for idx, text in enumerate(texts):
            if not text:
                results[idx] = ()
                continue
            unique.setdefault(text.encode("utf-8"), []).append(idx)

        misses: List[Tuple[bytes, str, List[int]]] = []
        with self._lock:
            for text_bytes, positions in unique.items():
                if self._lookup_enabled(text_bytes):
                    entry = self._entries.get(text_bytes)
                    if entry is not None:
                        self._entries.move_to_end(text_bytes)
                        ids = entry.ids()
                        for pos in positions:
                            results[pos] = ids
                        continue
                misses.append((text_bytes, texts[positions[0]], positions))

        if not misses:
            return results  # type: ignore[return-value]

        encoded = self._encode_misses([text for _, text, _ in misses], encode_single, encode_batch)

        for (text_bytes, _, positions), token_ids in zip(misses, encoded):
            entry = self.put(text_bytes, token_ids) if self._lookup_enabled(text_bytes) else None
            ids = entry.ids() if entry is not None else token_ids
            for pos in positions:
                results[pos] = ids

        return results  # type: ignore[return-value]

    def _lookup_enabled(self, text_bytes: bytes) -> bool:
        """Whether spans of this size are eligible for caching at all."""
        return (
            self.config.enabled
            and self.config.min_bytes <= len(text_bytes) <= self.config.max_entry_bytes
        )

    def _is_entry_cacheable(self, text_bytes: bytes, entry: SpanEntry) -> bool:
        return (
            self._lookup_enabled(text_bytes)
            and entry.charged <= self.config.max_entry_bytes
            and entry.charged <= self.config.max_bytes
        )

    def _encode_misses(
        self,
        texts: Sequence[str],
        encode_single: Callable[[str], List[int]],
        encode_batch: Optional[Callable[[List[str]], List[List[int]]]],
    ) -> List[List[int]]:
        if not (self.config.batch_enabled and encode_batch is not None and len(texts) > 1):
            return [encode_single(text) for text in texts]

        batch_result = encode_batch(list(texts))
        if len(batch_result) != len(texts):
            raise ValueError(
                "encode_batch returned %d results for %d spans" % (len(batch_result), len(texts))
            )
        return batch_result
