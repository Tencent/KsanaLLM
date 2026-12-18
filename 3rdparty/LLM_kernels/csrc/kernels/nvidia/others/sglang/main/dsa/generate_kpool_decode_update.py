#!/usr/bin/env python3
# Copyright 2026 Tencent Inc.  All rights reserved.
"""Generate Triton cubin/json/ptx for the kpool_decode_update kernel.

Usage:
    python generate_kpool_decode_update.py \
        --pool-size 4 --tail-size 5 --slots-per-page 64 \
        --page-size 64 --head-dim 128 --preshuffle-tile 0 \
        --output_dir <dir>

Only the *baked* constexpr keys appear in the kernel file name — the C++
loader reconstructs the same name from those keys. The three values that are
runtime-varying at request time (req_pool_size = batch, buf_numel_per_page,
block_table_cols) are passed as ordinary positional args here only to trigger
JIT compilation; they are NOT part of the cache key.

  * POOL_SIZE   = index_kpool            (tokens per pool group)
  * TAIL_SIZE   = index_kpool + tail_extra_slots (tail ring width)
  * SLOTS_PER_PAGE                       (pool slots per index-cache page)
  * PAGE_SIZE                            (index-cache page size, = BLOCK_SIZE_K)
  * HEAD_DIM                             (= INDEX_HEAD_DIM)
  * PRESHUFFLE_TILE                      (0 on CUDA; HIP/ROCm-only layout)
  * ROUND_SCALE                          (fixed to True for this target)

Derived constexprs (not in the name, fixed by the keys above):
  * S_OFFSET_NBYTES_IN_PAGE = SLOTS_PER_PAGE * HEAD_DIM
  * BLOCK_D                 = next_power_of_2(HEAD_DIM)
"""

import argparse
import os
import sys

import torch
import triton

_current_dir = os.path.dirname(os.path.abspath(__file__))
# nvidia/ is 4 levels above dsa/ (dsa -> main -> sglang -> others -> nvidia);
# putting it on sys.path lets us import the shared `moe.common` helpers.
_nvidia_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_current_dir))))
sys.path.insert(0, _nvidia_dir)

from moe.common import dump_kernel  # noqa: E402

from kpool_decode_update_kernel import _kpool_decode_update_and_maybe_write_cache_kernel  # noqa: E402


def _launch(
    pool_size: int,
    tail_size: int,
    slots_per_page: int,
    page_size: int,
    head_dim: int,
    preshuffle_tile: int,
    round_scale: bool,
    num_tokens: int,
):
    device = "cuda"

    # Runtime-varying values: dummy shapes only to trigger JIT compilation.
    # buf_numel_per_page is the real fp8 indexer K+scale layout width.
    req_pool_size = 7
    block_table_cols = 9
    buf_numel_per_page = page_size * (head_dim + 4)

    # IMPORTANT: Triton's JIT frontend does two things that change the compiled
    # cubin's *runtime* param count, both of which would desync it from the C++
    # loader's fixed arg vector:
    #   (a) it deduplicates scalar (non-constexpr) args that share the same
    #       value into a single cubin parameter, and
    #   (b) it folds a stride arg that is statically derivable from a tensor's
    #       contiguity (e.g. stride0 = dim1_size * stride1 for a contiguous 3D
    #       tensor) into other params, removing it from the signature.
    # The kernel passes 9 strides + 3 runtime ints = 12 scalar args, and the
    # C++ loader passes all 12. To keep a stable 1:1 mapping every dummy scalar
    # value is distinct AND every dummy tensor is non-contiguous via
    # as_strided with arbitrary (non-derivable) strides, so neither (a) nor
    # (b) fires. The kernel masks loads with `offs < HEAD_DIM`; the views point
    # into a single oversized buffer so all accesses stay in bounds.
    big_bf = torch.zeros(num_tokens * 2048, dtype=torch.bfloat16, device=device)
    big_f = torch.zeros(num_tokens * 2048, dtype=torch.float, device=device)
    big_i = torch.zeros(num_tokens * 2048, dtype=torch.int32, device=device)
    big_u = torch.zeros(2 * buf_numel_per_page + 4096, dtype=torch.uint8, device=device)

    def _view(buf, shape, strides, off, dt=None):
        t = torch.as_strided(buf, shape, strides, off)
        return t.view(dt) if dt is not None else t

    # Nine distinct, non-derivable stride values.
    s_tk0, s_tk1, s_ts0, s_ts1 = 1001, 1003, 1007, 1009
    s_key, s_ss, s_ape = 1013, 1019, 1021
    s_bt0, s_bt1 = 1027, 1031

    tail_k = _view(big_bf, (req_pool_size, tail_size, head_dim), (s_tk0, s_tk1, 1), 0, torch.bfloat16)
    tail_score = _view(big_bf, (req_pool_size, tail_size, head_dim), (s_ts0, s_ts1, 1), 1, torch.bfloat16)
    key = _view(big_bf, (num_tokens, head_dim), (s_key, 1), 2, torch.bfloat16)
    slot_score = _view(big_bf, (num_tokens, head_dim), (s_ss, 1), 3, torch.bfloat16)
    # ape is fp32 (the loader casts the BF16 checkpoint table before upload).
    ape = _view(big_f, (pool_size, head_dim), (s_ape, 1), 4)
    block_tables = _view(big_i, (num_tokens, block_table_cols), (s_bt0, s_bt1), 5)
    buf = _view(big_u, (2, buf_numel_per_page), (buf_numel_per_page, 1), 0)
    req_pool_indices = _view(big_i, (num_tokens,), (1,), 9)
    seq_lens = _view(big_i, (num_tokens,), (1,), 11)
    for i in range(num_tokens):
        seq_lens[i] = tail_size + i + 1  # pos < seq_len so a real path is compiled

    scalar_args = [
        tail_k.stride(0), tail_k.stride(1),
        tail_score.stride(0), tail_score.stride(1),
        key.stride(0), slot_score.stride(0), ape.stride(0),
        block_tables.stride(0), block_tables.stride(1),
        req_pool_size, buf_numel_per_page, block_table_cols,
    ]
    assert len(set(scalar_args)) == len(scalar_args), (
        f"JIT dummy scalar args must all be distinct (Triton dedups equal-valued "
        f"scalars into one cubin param), got {scalar_args}"
    )

    s_offset_nbytes_in_page = slots_per_page * head_dim
    block_d = triton.next_power_of_2(head_dim)

    buf_fp8 = buf.view(torch.float8_e4m3fn)
    buf_fp32 = buf.view(torch.float32)

    kernel = _kpool_decode_update_and_maybe_write_cache_kernel[(num_tokens,)](
        buf_fp8,
        buf_fp32,
        tail_k,
        tail_score,
        key,
        slot_score,
        ape,
        block_tables,
        req_pool_indices,
        seq_lens,
        tail_k.stride(0),
        tail_k.stride(1),
        tail_score.stride(0),
        tail_score.stride(1),
        key.stride(0),
        slot_score.stride(0),
        ape.stride(0),
        block_tables.stride(0),
        block_tables.stride(1),
        req_pool_size,
        buf_numel_per_page,
        block_table_cols,
        PAGE_SIZE=page_size,
        POOL_SIZE=pool_size,
        TAIL_SIZE=tail_size,
        HEAD_DIM=head_dim,
        S_OFFSET_NBYTES_IN_PAGE=s_offset_nbytes_in_page,
        PRESHUFFLE_TILE=preshuffle_tile,
        ROUND_SCALE=round_scale,
        BLOCK_D=block_d,
        SLOTS_PER_PAGE=slots_per_page,
        num_warps=4,
        num_stages=2,
    )
    return kernel


def _kernel_name(
    pool_size: int,
    tail_size: int,
    slots_per_page: int,
    page_size: int,
    head_dim: int,
    preshuffle_tile: int,
    round_scale: bool,
) -> str:
    return (
        f"_kpool_decode_update_and_maybe_write_cache_kernel"
        f"_PS_{pool_size}"
        f"_TS_{tail_size}"
        f"_SPP_{slots_per_page}"
        f"_PGS_{page_size}"
        f"_HD_{head_dim}"
        f"_PT_{preshuffle_tile}"
        f"_RS_{int(round_scale)}"
    )


def _default_config() -> dict:
    return {"config": {"num_warps": 4, "num_stages": 2}}


def main():
    parser = argparse.ArgumentParser(description="Generate kpool_decode_update Triton kernel artifacts")
    parser.add_argument("--pool-size", type=int, required=True, help="index_kpool: tokens per pool group")
    parser.add_argument("--tail-size", type=int, required=True, help="index_kpool + tail_extra_slots (tail ring width)")
    parser.add_argument("--slots-per-page", type=int, required=True, help="pool slots per index-cache page")
    parser.add_argument("--page-size", type=int, required=True, help="index-cache page size (= BLOCK_SIZE_K)")
    parser.add_argument("--head-dim", type=int, required=True, help="indexer head dim (= INDEX_HEAD_DIM)")
    parser.add_argument("--preshuffle-tile", type=int, required=True, help="0 on CUDA; HIP preshuffle tile")
    parser.add_argument("--num-tokens", type=int, default=1024, help="Token count used only for JIT trigger")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    round_scale = True  # ROUND_SCALE is fixed to True for this target.

    # Direct compile + dump (no CUDAGraph timing): the cubin is grid-independent,
    # and the non-contiguous dummy strides used to defeat Triton's stride-folding
    # are not worth capturing inside a graph just for a cosmetic timing print.
    compiled = _launch(
        args.pool_size,
        args.tail_size,
        args.slots_per_page,
        args.page_size,
        args.head_dim,
        args.preshuffle_tile,
        round_scale,
        args.num_tokens,
    )
    name = _kernel_name(
        args.pool_size,
        args.tail_size,
        args.slots_per_page,
        args.page_size,
        args.head_dim,
        args.preshuffle_tile,
        round_scale,
    )
    dump_kernel(compiled, args.output_dir, name, _default_config())
    print(f"Generated {name}.{{cubin,json,ptx}} in {args.output_dir}")


if __name__ == "__main__":
    main()
