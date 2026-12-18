"""Qwen4-Exp QSA block-index expansion triton kernel — AOT port for KsanaLLM.

Source: sglang PR #36497
    python/sglang/srt/layers/attention/qsa/kernel.py
    (_expand_qsa_block_indices_kernel + triton_expand_qsa_block_indices)

The kernel body is kept semantically identical to upstream. Modifications
for the KsanaLLM AOT pipeline (same pattern as qwen4_exp_ple_triton):

  * the wrapper returns ``(output, kernel_handle)`` so
    ``generate_qsa_triton.py`` can capture the compiled JIT handle via
    ``moe/common.performance_kernel``; production inference loads the
    pre-compiled cubin through ``TritonWrapper``.

Expands fast-topk compressed-block indices (relative, valid blocks first,
-1 padding) into fixed-width logical token indices: each valid block covers
``COMPRESS_RATIO`` consecutive tokens; the in-flight tail group (the tokens
after the last complete group) is appended. Valid entries stay contiguous
— required by the FA2 packing path. For Qwen4-Exp the geometry is fixed:
block_topk=512, compress_ratio=4, token_topk=2048, final_topk=2051,
OUTPUT_BLOCK_SIZE=next_pow2(2051)=4096, num_warps=8.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _expand_qsa_block_indices_kernel(
    block_indices,
    query_positions,
    sequence_lengths,
    output,
    block_stride: tl.constexpr,
    output_stride: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    FINAL_TOPK: tl.constexpr,
    OUTPUT_BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, OUTPUT_BLOCK_SIZE)
    sequence_length = tl.load(sequence_lengths + row)

    source_block_cols = cols // COMPRESS_RATIO
    offsets = cols % COMPRESS_RATIO
    blocks = tl.load(
        block_indices + row * block_stride + source_block_cols,
        mask=(cols < TOKEN_TOPK) & (source_block_cols < BLOCK_TOPK),
        other=-1,
    )
    expanded = blocks * COMPRESS_RATIO + offsets
    expanded_valid = (
        (cols < TOKEN_TOPK)
        & (blocks >= 0)
        & (expanded >= 0)
        & (expanded < sequence_length)
    )

    valid_block_count = tl.sum(
        (
            (cols < BLOCK_TOPK)
            & (
                tl.load(
                    block_indices + row * block_stride + cols,
                    mask=cols < BLOCK_TOPK,
                    other=-1,
                )
                >= 0
            )
        ).to(tl.int32),
        axis=0,
    )
    valid_token_count = tl.minimum(valid_block_count * COMPRESS_RATIO, TOKEN_TOPK)

    query_position = tl.load(query_positions + row)
    visible_tokens = query_position + 1
    tail_start = (visible_tokens // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_offset = cols - valid_token_count
    tail_count = visible_tokens - tail_start
    tail = tail_start + tail_offset
    tail_valid = (
        (tail_offset >= 0)
        & (tail_offset < COMPRESS_RATIO - 1)
        & (tail_offset < tail_count)
        & (tail < sequence_length)
    )

    result = tl.where(
        expanded_valid & (cols < valid_token_count),
        expanded,
        tl.where(tail_valid, tail, -1),
    )
    tl.store(
        output + row * output_stride + cols,
        result,
        mask=cols < FINAL_TOPK,
    )


def triton_expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    kernel: bool = False,
):
    """Run the expansion kernel and return (output, kernel_handle).

    CUDA fast path for fast_topk output (valid blocks precede -1 padding).
    Production inference goes through the C++ TritonWrapper; the returned
    handle is only for the AOT generator.
    """
    rows, block_topk = block_indices.shape
    final_topk = token_topk + compress_ratio - 1
    output = torch.empty(
        (rows, final_topk), dtype=torch.int32, device=block_indices.device
    )
    if rows == 0:
        if kernel:
            return output, None
        return output
    handle = _expand_qsa_block_indices_kernel[(rows,)](
        block_indices,
        query_positions,
        sequence_lengths,
        output,
        block_indices.stride(0),
        output.stride(0),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_TOPK=token_topk,
        FINAL_TOPK=final_topk,
        OUTPUT_BLOCK_SIZE=triton.next_power_of_2(final_topk),
        num_warps=8,
    )
    if kernel:
        return output, handle
    return output


__all__ = [
    "_expand_qsa_block_indices_kernel",
    "triton_expand_qsa_block_indices",
]
