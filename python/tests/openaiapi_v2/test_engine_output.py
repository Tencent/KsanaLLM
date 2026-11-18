# Copyright 2026 Tencent Inc.  All rights reserved.
"""EngineOutputStream and IncrementalDetokenizer."""

import asyncio
import random

import pytest
from openaiapi.engine_output import EngineError, EngineOutputStream, IncrementalDetokenizer

from .utils import ByteTokenizer, FakeStreamingIterator, FakeTokenizer, Status, cumulative_snapshots, snapshot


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
