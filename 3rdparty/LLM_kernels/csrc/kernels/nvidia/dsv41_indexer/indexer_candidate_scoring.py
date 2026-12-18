# Copyright 2026 Tencent Inc. All rights reserved.
"""Score the existing hierarchical candidate domain directly from paged FP8 keys."""

import triton
import triton.language as tl


@triton.jit
def _indexer_candidate_sort(candidates, row_lens, CAP: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, CAP)
    limit = tl.load(row_lens + row)
    ids = tl.load(candidates + row * CAP + offsets)
    ids = tl.where((ids >= 0) & (ids < limit), ids, 2147483647)
    ordered = tl.sort(ids, descending=False)
    previous = tl.gather(ordered, tl.maximum(offsets - 1, 0), axis=0)
    valid = (ordered != 2147483647) & ((offsets == 0) | (ordered != previous))
    tl.store(candidates + row * CAP + offsets, tl.where(valid, ordered, -1))


@triton.jit(do_not_specialize=["elements"])
def _indexer_candidate_clear(output, elements, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    tl.store(output + offsets, -float("inf"), mask=offsets < elements)


# Keep runtime scalars independent of the example values in generate_indexer_candidate_scoring.py.
@triton.jit(do_not_specialize=["table_stride", "cache_stride", "output_stride", "queries"])
def _indexer_candidate_mqa(q, cache, scale_words, weights, table, lengths, candidates, batch_ids, output,
                           table_stride, cache_stride, output_stride, queries,
                           PAGE: tl.constexpr, H: tl.constexpr, D: tl.constexpr, CAP: tl.constexpr,
                           GROUP: tl.constexpr, TILE: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    offsets = tile * TILE + tl.arange(0, TILE)
    blocks = tl.load(candidates + row * CAP + offsets // GROUP)
    logical = blocks * GROUP + offsets % GROUP
    visible = tl.load(lengths + row)
    valid = (blocks >= 0) & (logical < visible) & (logical < output_stride)
    if queries > 0:
        request = row // queries
    else:
        request = tl.load(batch_ids + row)
    # Physical cache offsets exceed signed int32 for long, multi-request batches.
    physical = tl.load(table + request * table_stride + logical // PAGE, mask=valid, other=0).to(tl.int64)
    within = logical % PAGE
    heads, dims = tl.arange(0, H), tl.arange(0, D)
    query = tl.load(q + (row * H + heads[:, None]) * D + dims[None, :])
    packed = tl.load(cache + physical[:, None] * cache_stride + within[:, None] * D + dims[None, :],
                     mask=valid[:, None], other=0)
    key = packed.to(tl.float8e4nv, bitcast=True)
    scales = tl.load(scale_words + physical * (cache_stride // 4) + PAGE * D // 4 + within,
                     mask=valid, other=0)
    head_weights = tl.load(weights + row * H + heads)
    dot = tl.dot(query, tl.trans(key), out_dtype=tl.float32, max_num_imprecise_acc=128)
    score = tl.sum(tl.maximum(dot, 0) * head_weights[:, None], axis=0) * scales
    tl.store(output + row * output_stride + logical, score, mask=valid)
