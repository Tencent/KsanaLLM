# Copyright 2026 Tencent Inc.  All rights reserved.
"""EngineOutputStream and IncrementalDetokenizer."""

import asyncio
import random

from types import SimpleNamespace

import pytest

from openaiapi.engine_output import (
    EngineError,
    EngineOutputStream,
    IncrementalDetokenizer,
    extract_matched_stop,
    trim_trailing_stop_token,
)


class Status:
    def __init__(self, ok=True, message=""):
        self._ok = ok
        self._message = message

    def OK(self):  # pylint: disable=invalid-name
        return self._ok

    def GetMessage(self):  # pylint: disable=invalid-name
        return self._message


class ByteTokenizer:
    def decode(self, ids, skip_special_tokens=False, spaces_between_special_tokens=True):
        del skip_special_tokens, spaces_between_special_tokens
        return bytes(ids).decode("utf-8", errors="replace")


class FakeTokenizer:
    def __init__(self, special_tokens=("<think>", "</think>", "<｜end▁of▁sentence｜>", "｜DSML｜")):
        self._special = {token: 0x110000 + i for i, token in enumerate(special_tokens)}
        self._skipped = {self._special["<｜end▁of▁sentence｜>"]} if "<｜end▁of▁sentence｜>" in self._special else set()
        self._reverse = {tid: tok for tok, tid in self._special.items()}

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        out = []
        pos = 0
        ordered = sorted(self._special, key=len, reverse=True)
        while pos < len(text):
            for tok in ordered:
                if text.startswith(tok, pos):
                    out.append(self._special[tok])
                    pos += len(tok)
                    break
            else:
                out.append(ord(text[pos]))
                pos += 1
        return out

    def decode(self, ids, skip_special_tokens=False, spaces_between_special_tokens=True):
        del spaces_between_special_tokens
        parts = []
        for tid in ids:
            if skip_special_tokens and tid in self._skipped:
                continue
            parts.append(self._reverse.get(tid) or chr(tid))
        return "".join(parts)


class FakeStreamingIterator:
    def __init__(self, snapshots):
        self._snapshots = list(snapshots)
        self.aborted = False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for item in self._snapshots:
            if self.aborted:
                break
            yield item

    def abort(self):
        self.aborted = True


def snapshot(output_tokens, finish_reasons=None, logprobs=None, status=None):
    return SimpleNamespace(
        output_tokens=output_tokens,
        finish_reasons=finish_reasons or ([""] * len(output_tokens)),
        finish_status=status or Status(),
        logprobs=logprobs,
        prefix_cache_hit_tokens=0,
    )


def cumulative_snapshots(choices_tokens, num_choices, finish_reasons, logprobs=None):
    snaps = []
    # Yield partial choice 0 first, then choice 1, then remaining of choice 0, then final reasons.
    snaps.append(snapshot([choices_tokens[0][:2], []], [""] * num_choices,
                          [logprobs[0][:2], []] if logprobs else None))
    snaps.append(snapshot([choices_tokens[0][:2], choices_tokens[1]], [""] * num_choices,
                          [logprobs[0][:2], logprobs[1]] if logprobs else None))
    snaps.append(snapshot(choices_tokens, [""] * num_choices, logprobs))
    snaps.append(snapshot(choices_tokens, finish_reasons, logprobs))
    return snaps


@pytest.mark.parametrize("seed", range(5))
def test_incremental_decode_equals_full_decode(seed):
    tokenizer = ByteTokenizer()
    ids = list("思考 thinking → 工具 🔧 done".encode("utf-8"))
    rng, decoder, text, pos = random.Random(seed), IncrementalDetokenizer(tokenizer), "", 0
    while pos < len(ids):
        step = rng.randint(1, 4)
        piece = decoder.decode(ids[pos:pos + step])
        assert "�" not in piece      # incomplete characters are held back
        text, pos = text + piece, pos + step
    assert text == tokenizer.decode(ids)


def test_incremental_decode_skips_special_tokens():
    tokenizer = FakeTokenizer()
    ids = tokenizer.encode("a<｜end▁of▁sentence｜>b")
    decoder = IncrementalDetokenizer(tokenizer, skip_special_tokens=True)
    assert "".join(decoder.decode([i]) for i in ids) == "ab"


def collect(stream):
    async def run():
        return [delta async for delta in stream]
    return asyncio.run(run())


def test_stream_turns_cumulative_snapshots_into_deltas():
    logprobs = [[[(65, -0.1)], [(66, -0.2)], [(67, -0.3)]], [[(68, -1.0)]]]
    snaps = cumulative_snapshots([[65, 66, 67], [68]], 2, ["stop", "length"], logprobs)
    stream = EngineOutputStream(FakeStreamingIterator(snaps + [snaps[-1]]), streaming=True, num_choices=2)
    deltas = [(d.choice_index, d.token_ids, d.logprobs, d.finish_reason) for d in collect(stream)]
    assert deltas == [
        (0, [65, 66], [[(65, -0.1)], [(66, -0.2)]], None), (1, [68], [[(68, -1.0)]], None),
        (0, [67], [[(67, -0.3)]], None),
        (0, [], None, "stop"), (1, [], None, "length")]
    assert stream.completion_tokens == 4


def test_non_streaming_output_is_one_snapshot():
    stream = EngineOutputStream(snapshot([[1, 2]], ["length"]), streaming=False)
    assert [(d.token_ids, d.finish_reason) for d in collect(stream)] == [([1, 2], None), ([], "length")]


def test_engine_error_raises():
    snaps = [snapshot([[1]]), snapshot([[1]], status=Status(False, "boom"))]
    with pytest.raises(EngineError, match="boom"):
        collect(EngineOutputStream(FakeStreamingIterator(snaps), streaming=True))


def test_abort_reaches_the_engine_iterator():
    iterator = FakeStreamingIterator([])
    EngineOutputStream(iterator, streaming=True).abort()
    assert iterator.aborted


def test_extract_matched_stop_handles_scalar_list_bool_and_bounds():
    assert extract_matched_stop(None) is None
    assert extract_matched_stop(SimpleNamespace(matched_stop=151645), 0) == 151645
    assert extract_matched_stop(SimpleNamespace(matched_stop="STOP"), 0) == "STOP"
    assert extract_matched_stop(SimpleNamespace(matched_stop=True), 0) is None
    out = SimpleNamespace(matched_stop=[151645, "END", True, None])
    assert extract_matched_stop(out, 0) == 151645
    assert extract_matched_stop(out, 1) == "END"
    assert extract_matched_stop(out, 2) is None
    assert extract_matched_stop(out, 3) is None
    assert extract_matched_stop(out, 10) is None


def test_trim_trailing_stop_token_respects_finish_reason_and_no_stop_trim():
    tokens, matched = trim_trailing_stop_token(
        [10, 20, 99],
        finish_reason="stop",
        matched_stop=None,
        stop_token_ids=[99],
        no_stop_trim=False,
    )
    assert tokens == [10, 20]
    assert matched == 99

    kept_tokens, kept_matched = trim_trailing_stop_token(
        [10, 20, 99],
        finish_reason="stop",
        matched_stop=99,
        stop_token_ids=[99],
        no_stop_trim=True,
    )
    assert kept_tokens == [10, 20, 99]
    assert kept_matched == 99

    len_tokens, len_matched = trim_trailing_stop_token(
        [10, 20, 99],
        finish_reason="length",
        matched_stop=None,
        stop_token_ids=[99],
        no_stop_trim=False,
    )
    assert len_tokens == [10, 20, 99]
    assert len_matched is None


def test_engine_output_stream_holds_trims_and_flushes_stop_tokens_with_logprobs():
    def _snap(output_tokens, finish_reasons, logprobs, matched_stop):
        return SimpleNamespace(
            output_tokens=output_tokens,
            finish_reasons=finish_reasons,
            finish_status=Status(),
            logprobs=logprobs,
            matched_stop=matched_stop,
            prefix_cache_hit_tokens=0,
        )

    # Mid-stream stop token 99 is flushed once followed by 20; trailing 99 is trimmed on finish.
    snaps = [
        _snap([[10, 99], [30, 99]], ["", ""], [[[0.1], [0.2]], [[0.3], [0.4]]], [None, None]),
        _snap(
            [[10, 99, 20, 99], [30, 99]],
            ["stop", "length"],
            [[[0.1], [0.2], [0.5], [0.6]], [[0.3], [0.4]]],
            [None, None],
        ),
    ]
    stream = EngineOutputStream(
        FakeStreamingIterator(snaps),
        streaming=True,
        num_choices=2,
        stop_token_ids=[99],
        no_stop_trim=False,
    )
    deltas = collect(stream)
    c0_tokens = [tok for d in deltas if d.choice_index == 0 for tok in d.token_ids]
    c0_lps = [lp for d in deltas if d.choice_index == 0 and d.logprobs for lp in d.logprobs]
    c1_tokens = [tok for d in deltas if d.choice_index == 1 for tok in d.token_ids]
    c1_lps = [lp for d in deltas if d.choice_index == 1 and d.logprobs for lp in d.logprobs]
    assert c0_tokens == [10, 99, 20]
    assert c0_lps == [[0.1], [0.2], [0.5]]
    assert c1_tokens == [30, 99]  # finish_reason="length" flushes held stop token
    assert c1_lps == [[0.3], [0.4]]
    assert stream.completion_tokens == 5
    finals = {d.choice_index: (d.finish_reason, d.matched_stop) for d in deltas if d.finish_reason is not None}
    assert finals == {0: ("stop", 99), 1: ("length", None)}

    # no_stop_trim=True preserves trailing stop token
    stream_keep = EngineOutputStream(
        FakeStreamingIterator(snaps),
        streaming=True,
        num_choices=2,
        stop_token_ids=[99],
        no_stop_trim=True,
    )
    keep_deltas = collect(stream_keep)
    assert [tok for d in keep_deltas if d.choice_index == 0 for tok in d.token_ids] == [10, 99, 20, 99]
    assert stream_keep.completion_tokens == 6
