# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Unit tests for PlainSpanTokenCache and DsmlPromptTokenizer span caching/batching."""

import pytest

from openaiapi.dsml_prompt_tokenizer import DsmlPromptTokenizer
from openaiapi.plain_span_token_cache import PlainSpanCacheConfig, PlainSpanTokenCache, SpanEntry

ADDED = ["</think>", "<｜User｜>", "<｜Assistant｜>", "｜DSML｜", "<｜ref｜>", "<｜/ref｜>"]


@pytest.fixture(name="tokenizer", scope="module")
def byte_tokenizer():
    """Fast tokenizer with byte-level BPE and DeepSeek-like added tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers  # pylint: disable=import-outside-toplevel
    from transformers import PreTrainedTokenizerFast  # pylint: disable=import-outside-toplevel

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={char: i for i, char in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_tokens(ADDED)
    return tokenizer


def test_packed_immutable_values_and_unique_misses():
    cache = PlainSpanTokenCache(PlainSpanCacheConfig(enabled=True, min_bytes=0, batch_enabled=True))
    calls = []

    def encode_single(text: str):
        calls.append([text])
        return [len(text), 7]

    def encode_batch(texts):
        calls.append(list(texts))
        return [[len(t), 7] for t in texts]

    span_text = "long span " * 16
    values = cache.encode_spans([span_text, span_text, span_text], encode_single, encode_batch)
    assert calls == [[span_text]]
    assert [list(v) for v in values] == [[len(span_text), 7]] * 3
    assert values[0].readonly
    with pytest.raises(TypeError):
        values[0][0] = 99

    repeated = cache.encode_spans([span_text, span_text], encode_single, encode_batch)
    assert calls == [[span_text]]
    assert [list(v) for v in repeated] == [[len(span_text), 7]] * 2
    assert list(cache.get(span_text.encode("utf-8"))) == [len(span_text), 7]


def test_lru_entry_and_byte_limits_and_oversized_bypass():
    max_limit = 1000
    cache = PlainSpanTokenCache(
        PlainSpanCacheConfig(enabled=True, min_bytes=0, max_bytes=max_limit, max_entry_bytes=max_limit, max_entries=2)
    )

    def encode_single(text: str):
        return [ord(text[0]), len(text)]

    a, b, d, e = [ch * 100 for ch in "abde"]
    cache.encode_spans([a], encode_single)
    cache.encode_spans([b], encode_single)
    cache.encode_spans([d], encode_single)
    assert cache.get(a.encode("utf-8")) is None
    assert cache.get(b.encode("utf-8")) is not None

    cache.encode_spans([e], encode_single)
    assert cache.get(d.encode("utf-8")) is None
    assert cache.get(b.encode("utf-8")) is not None

    # Input text bytes alone exceed max_entry_bytes -> bypassed before put
    oversized_text = "x" * (max_limit + 200)
    cache.encode_spans([oversized_text], encode_single)
    assert cache.get(oversized_text.encode("utf-8")) is None

    # Input text bytes fit max_entry_bytes, but charged bytes exceed max_entry_bytes -> bypassed in put
    near_limit_text = "y" * (max_limit - 1)
    assert SpanEntry.from_ids(encode_single(near_limit_text), len(near_limit_text)).charged > max_limit
    cache.encode_spans([near_limit_text], encode_single)
    assert cache.get(near_limit_text.encode("utf-8")) is None
    assert cache.get(b.encode("utf-8")) is not None
    assert cache.get(e.encode("utf-8")) is not None


def test_batch_encoding_and_single_miss_fallback():
    cache = PlainSpanTokenCache(
        PlainSpanCacheConfig(enabled=True, min_bytes=0, batch_enabled=True)
    )
    batch_calls = []
    single_calls = []

    def encode_single(text: str):
        single_calls.append(text)
        return [len(text)]

    def encode_batch(texts):
        batch_calls.append(list(texts))
        return [[len(t)] for t in texts]

    spans = ["a" * 8, "b" * 8, "c" * 8]
    result = cache.encode_spans(spans, encode_single, encode_batch)
    assert batch_calls == [spans]
    assert single_calls == []
    assert [list(r) for r in result] == [[len(s)] for s in spans]

    # Only one new miss -> falls back to encode_single without invoking encode_batch
    follow_up = cache.encode_spans(spans + ["d" * 5], encode_single, encode_batch)
    assert batch_calls == [spans]
    assert single_calls == ["d" * 5]
    assert [list(r) for r in follow_up] == [[len(s)] for s in spans + ["d" * 5]]


def test_put_reuses_existing_entry_without_recharging():
    cache = PlainSpanTokenCache(
        PlainSpanCacheConfig(enabled=True, min_bytes=0, max_bytes=1 << 20, max_entries=8)
    )
    text_bytes = b"same span text"
    first = cache.put(text_bytes, [1, 2, 3])
    ready_bytes = cache._ready_bytes  # pylint: disable=protected-access
    second = cache.put(text_bytes, [9, 9, 9])

    assert first is not None and second is first
    assert list(second.ids()) == [1, 2, 3]
    assert len(cache._entries) == 1  # pylint: disable=protected-access
    assert cache._ready_bytes == ready_bytes  # pylint: disable=protected-access


def test_put_bypass_returns_none():
    max_entry_bytes = SpanEntry.from_ids([1], 32).charged
    cache = PlainSpanTokenCache(
        PlainSpanCacheConfig(enabled=True, min_bytes=16, max_entry_bytes=max_entry_bytes, max_bytes=1 << 20)
    )
    # Too long (> max_entry_bytes)
    assert cache.put(b"x" * (max_entry_bytes + 1), [1]) is None
    # Too short (< min_bytes)
    assert cache.put(b"x" * 15, [1]) is None
    # Boundary (= min_bytes) is accepted
    assert cache.put(b"x" * 16, [1]) is not None
    assert cache.get(b"x" * (max_entry_bytes + 1)) is None
    assert cache.get(b"x" * 15) is None
    assert list(cache.get(b"x" * 16)) == [1]


def test_config_from_env_and_tokenizer_get_wiring(monkeypatch, tokenizer):
    for var in (
        "KSANA_TOKENIZER_CACHE_ENABLED",
        "KSANA_TOKENIZER_BATCH_ENABLED",
        "KSANA_TOKENIZER_CACHE_MIN_BYTES",
        "KSANA_TOKENIZER_CACHE_MAX_ENTRY_BYTES",
        "KSANA_TOKENIZER_CACHE_MAX_BYTES",
        "KSANA_TOKENIZER_CACHE_MAX_ENTRIES",
    ):
        monkeypatch.delenv(var, raising=False)

    default_cfg = PlainSpanCacheConfig.from_env()
    assert default_cfg.enabled is False
    assert default_cfg.batch_enabled is False
    assert default_cfg.min_bytes == 128

    # Empty string and unrecognized values fall back to default (False) instead of silently enabling
    monkeypatch.setenv("KSANA_TOKENIZER_CACHE_ENABLED", "")
    monkeypatch.setenv("KSANA_TOKENIZER_BATCH_ENABLED", "invalid")
    monkeypatch.setenv("KSANA_TOKENIZER_CACHE_MIN_BYTES", "not_an_int")
    monkeypatch.setenv("KSANA_TOKENIZER_CACHE_MAX_ENTRIES", "-5")
    fallback_cfg = PlainSpanCacheConfig.from_env()
    assert fallback_cfg.enabled is False
    assert fallback_cfg.batch_enabled is False
    assert fallback_cfg.min_bytes == 128
    assert fallback_cfg.max_entries == 1

    monkeypatch.setenv("KSANA_TOKENIZER_CACHE_ENABLED", "1")
    monkeypatch.setenv("KSANA_TOKENIZER_BATCH_ENABLED", "true")
    monkeypatch.setenv("KSANA_TOKENIZER_CACHE_MIN_BYTES", "64")
    from openaiapi import dsml_prompt_tokenizer  # pylint: disable=import-outside-toplevel
    dsml_prompt_tokenizer._cached.cache_clear()  # pylint: disable=protected-access
    try:
        prompt_tok = DsmlPromptTokenizer.get(tokenizer)
        assert prompt_tok is not None
        assert prompt_tok._cache.config.enabled is True  # pylint: disable=protected-access
        assert prompt_tok._cache.config.batch_enabled is True  # pylint: disable=protected-access
        assert prompt_tok._cache.config.min_bytes == 64  # pylint: disable=protected-access
    finally:
        dsml_prompt_tokenizer._cached.cache_clear()  # pylint: disable=protected-access


def test_batch_result_count_mismatch_is_rejected():
    cache = PlainSpanTokenCache(PlainSpanCacheConfig(enabled=True, min_bytes=0, batch_enabled=True))
    with pytest.raises(ValueError):
        cache.encode_spans(["aa", "bb"], lambda t: [1], lambda texts: [[1]])


def test_span_entry_overflow_fallback():
    entry = SpanEntry.from_ids(iter([1, -1, 3]), len(b"hello"))
    assert entry.payload is None
    assert entry.ids() == (1, -1, 3)
    assert entry.tokens == 3

    cache = PlainSpanTokenCache(PlainSpanCacheConfig(enabled=True, min_bytes=0))
    assert cache.put(b"hello", [1, -1, 3]) is not None
    assert cache.get(b"hello") == (1, -1, 3)


@pytest.mark.parametrize("cache_enabled", [False, True])
@pytest.mark.parametrize("batch_enabled", [False, True])
def test_dsml_prompt_tokenizer_cache_and_batch_match_baseline(tokenizer, cache_enabled, batch_enabled):
    baseline = DsmlPromptTokenizer(
        tokenizer, PlainSpanCacheConfig(enabled=False, batch_enabled=False)
    )
    optimized = DsmlPromptTokenizer(
        tokenizer,
        PlainSpanCacheConfig(enabled=cache_enabled, min_bytes=0, batch_enabled=batch_enabled),
    )

    conversation = [
        {"role": "system", "content": "shared system policy " * 20},
        {"role": "user", "content": "中文 🔧 </think> <｜User｜> question 1"},
    ]
    escaped = optimized.escape(conversation)
    prompt = (
        f"<｜User｜>{escaped[0]['content']}</think>"
        f"<｜Assistant｜>ok<｜User｜>{escaped[1]['content']}"
    )

    expected_ids, expected_text = baseline.encode_with_text(prompt)
    actual_ids, actual_text = optimized.encode_with_text(prompt)
    assert actual_ids == expected_ids
    assert actual_text == expected_text
    entries_after_first = len(optimized._cache._entries)  # pylint: disable=protected-access

    # Follow-up turn reuses cached system & first user spans, only encoding the new tail
    follow_up = prompt + "<｜Assistant｜>new turn response text"
    assert optimized.encode_with_text(follow_up) == baseline.encode_with_text(follow_up)

    if cache_enabled:
        assert entries_after_first == 3
        assert len(optimized._cache._entries) == entries_after_first + 1  # pylint: disable=protected-access
    else:
        assert len(optimized._cache._entries) == 0  # pylint: disable=protected-access
