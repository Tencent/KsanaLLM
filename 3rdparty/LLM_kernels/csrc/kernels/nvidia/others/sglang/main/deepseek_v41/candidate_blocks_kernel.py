# Adapted from
# https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py
# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/attention/dsa/candidate_blocks.py
#
# Copyright 2026 Tencent Inc.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["WIDTH", "STRIDE", "BLOCKS"])
def _candidate_scores_kernel(
    X,
    LENS,
    OUT,
    WIDTH,
    STRIDE,
    BLOCKS,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    TILE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    length = tl.load(LENS + row)
    offsets = tl.arange(0, GROUP_PAD)
    num_tiles = tl.cdiv(BLOCKS, TILE)
    for tile in range(num_tiles):
        blocks = tile * TILE + tl.arange(0, TILE)
        cols = blocks[:, None] * GROUP + offsets[None, :]
        in_bounds = (cols < WIDTH) & (offsets[None, :] < GROUP)
        values = tl.load(
            X + row * STRIDE + cols, in_bounds & (cols < length), other=-float("inf")
        ).to(tl.float32)
        scores = tl.reduce(values, axis=1, combine_fn=_maximum_with_nan)
        scores = tl.where(
            (length > 0) & (blocks == (length - 1) // GROUP), float("inf"), scores
        )
        tl.debug_barrier()
        tl.store(OUT + row * STRIDE + blocks, scores, blocks < BLOCKS)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["width", "nblocks"])
def _candidate_flags_kernel(
    candidates,
    starts,
    flags,
    stride_row,
    stride_col,
    stride_start,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    K: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    offsets = tl.arange(0, 1024)
    for tile in range(tl.cdiv(nblocks + 1, 1024)):
        slots = tile * 1024 + offsets
        tl.store(flags + row * (nblocks + 1) + slots, 0, slots <= nblocks)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    cols = tl.arange(0, triton.next_power_of_2(K))
    block = tl.load(
        candidates + row * stride_row + cols * stride_col, cols < K, other=-1
    ).to(tl.int64)
    # Preserve the packed-column clamp for candidates beyond the logits width.
    block = tl.where(start + block * BLOCK_SIZE >= width, nblocks, block)
    tl.debug_barrier()
    tl.store(flags + row * (nblocks + 1) + block, 1, (cols < K) & (block >= 0))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["width", "nblocks"])
def _mask_candidates_kernel(
    logits,
    starts,
    ends,
    flags,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    valid = (cols >= start) & (cols < end) & (cols < width)
    block = (cols - start) // BLOCK_SIZE
    keep = tl.load(flags + row * (nblocks + 1) + block, valid, other=0)
    edge = tl.load(flags + row * (nblocks + 1) + nblocks)
    keep = (keep != 0) | ((cols == width - 1) & (edge != 0))
    tl.store(
        logits + row * stride_row + cols * stride_col,
        -float("inf"),
        (cols < width) & ~(valid & keep),
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
