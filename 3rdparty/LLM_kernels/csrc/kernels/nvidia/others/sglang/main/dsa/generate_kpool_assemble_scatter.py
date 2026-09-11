#!/usr/bin/env python3
# Copyright 2026 Tencent Inc.  All rights reserved.
"""Generate Triton cubin/json/ptx for the kpool_assemble_scatter kernels.

Two kernels are baked from a single source file
(``kpool_assemble_scatter_kernel.py``):

  1. ``_kpool_assemble_softmax_rotate_write_cache_kernel``
     – constexpr keys: PS, TS, SPP, HD, PT, RS, HWM
     – HWM (HAS_WRITE_MASK) is compiled in both 0 and 1 variants.
  2. ``_scatter_kpool_tail_updates_kernel``
     – constexpr keys: PS, TS, HD

Only the *baked* constexpr keys appear in the kernel file name — the C++
loader reconstructs the same name from those keys.

Usage:
    python generate_kpool_assemble_scatter.py \
        --pool-size 4 --tail-size 5 --slots-per-page 64 \
        --head-dim 128 --preshuffle-tile 0 \
        --output_dir <dir>
"""

import argparse
import os
import sys

import torch
import triton

_current_dir = os.path.dirname(os.path.abspath(__file__))
_nvidia_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_current_dir))))
sys.path.insert(0, _nvidia_dir)

from moe.common import dump_kernel  # noqa: E402

from kpool_assemble_scatter_kernel import (  # noqa: E402
    _kpool_assemble_softmax_rotate_write_cache_kernel,
    _scatter_kpool_tail_updates_kernel,
)


def _launch_assemble(
    pool_size: int,
    tail_size: int,
    slots_per_page: int,
    head_dim: int,
    preshuffle_tile: int,
    round_scale: bool,
    has_write_mask: bool,
    num_tokens: int,
):
    device = "cuda"

    buf_numel_per_page = slots_per_page * (head_dim + 4)
    n_pools = num_tokens

    # Distinct non-derivable stride values to defeat Triton stride-folding.
    big_bf = torch.zeros(num_tokens * 2048, dtype=torch.bfloat16, device=device)
    big_f = torch.zeros(num_tokens * 2048, dtype=torch.float, device=device)
    big_i = torch.zeros(num_tokens * 2048, dtype=torch.int32, device=device)
    big_b = torch.ones(num_tokens * 2048, dtype=torch.bool, device=device)
    big_u = torch.zeros(2 * buf_numel_per_page + 4096, dtype=torch.uint8, device=device)

    def _view(buf, shape, strides, off, dt=None):
        t = torch.as_strided(buf, shape, strides, off)
        return t.view(dt) if dt is not None else t

    s_ck, s_cs, s_tk0, s_tk1, s_ts0, s_ts1, s_ape = 1033, 1039, 1049, 1051, 1061, 1063, 1069

    chunk_k = _view(big_bf, (tail_size + pool_size, head_dim), (s_ck, 1), 0, torch.bfloat16)
    chunk_score = _view(big_bf, (tail_size + pool_size, head_dim), (s_cs, 1), 1, torch.bfloat16)
    tail_k = _view(big_bf, (n_pools, tail_size, head_dim), (s_tk0, s_tk1, 1), 2, torch.bfloat16)
    tail_score = _view(big_bf, (n_pools, tail_size, head_dim), (s_ts0, s_ts1, 1), 3, torch.bfloat16)
    # ape is fp32 (the loader casts the BF16 checkpoint table before upload).
    ape = _view(big_f, (pool_size, head_dim), (s_ape, 1), 4)
    buf = _view(big_u, (2, buf_numel_per_page), (buf_numel_per_page, 1), 0)
    req_pool_idx = _view(big_i, (n_pools,), (1,), 5)
    n_from_tail = _view(big_i, (n_pools,), (1,), 6)
    chunk_src_start = _view(big_i, (n_pools,), (1,), 7)
    tail_logical_base = _view(big_i, (n_pools,), (1,), 8)
    loc = _view(big_i, (n_pools,), (1,), 9)
    write_mask = _view(big_b, (n_pools,), (1,), 10)

    scalar_args = [
        chunk_k.stride(0), tail_k.stride(0), tail_k.stride(1), ape.stride(0),
        buf_numel_per_page,
    ]
    assert len(set(scalar_args)) == len(scalar_args), (
        f"JIT dummy scalar args must all be distinct, got {scalar_args}"
    )

    s_offset_nbytes_in_page = slots_per_page * head_dim
    block_d = triton.next_power_of_2(head_dim)

    buf_fp8 = buf.view(torch.float8_e4m3fn)
    buf_fp32 = buf.view(torch.float32)

    kernel = _kpool_assemble_softmax_rotate_write_cache_kernel[(n_pools,)](
        buf_fp8,
        buf_fp32,
        chunk_k,
        chunk_score,
        tail_k,
        tail_score,
        req_pool_idx,
        n_from_tail,
        chunk_src_start,
        tail_logical_base,
        ape,
        loc,
        write_mask,
        chunk_k.stride(0),
        tail_k.stride(0),
        tail_k.stride(1),
        ape.stride(0),
        buf_numel_per_page,
        POOL_SIZE=pool_size,
        TAIL_SIZE=tail_size,
        HEAD_DIM=head_dim,
        S_OFFSET_NBYTES_IN_PAGE=s_offset_nbytes_in_page,
        PRESHUFFLE_TILE=preshuffle_tile,
        ROUND_SCALE=round_scale,
        HAS_WRITE_MASK=has_write_mask,
        BLOCK_D=block_d,
        SLOTS_PER_PAGE=slots_per_page,
        num_warps=4,
        num_stages=2,
    )
    return kernel


def _launch_scatter(
    pool_size: int,
    tail_size: int,
    head_dim: int,
    num_tokens: int,
):
    device = "cuda"
    n_rows = num_tokens

    big_bf = torch.zeros(num_tokens * 2048, dtype=torch.bfloat16, device=device)
    big_f = torch.zeros(num_tokens * 2048, dtype=torch.float, device=device)
    big_i = torch.zeros(num_tokens * 2048, dtype=torch.int32, device=device)

    def _view(buf, shape, strides, off, dt=None):
        t = torch.as_strided(buf, shape, strides, off)
        return t.view(dt) if dt is not None else t

    s_ck, s_cs, s_tk0, s_tk1, s_ts0, s_ts1 = 1087, 1091, 1093, 1097, 1103, 1109

    chunk_k = _view(big_bf, (tail_size + pool_size, head_dim), (s_ck, 1), 0, torch.bfloat16)
    chunk_score = _view(big_bf, (tail_size + pool_size, head_dim), (s_cs, 1), 1, torch.bfloat16)
    tail_k = _view(big_bf, (n_rows, tail_size, head_dim), (s_tk0, s_tk1, 1), 2, torch.bfloat16)
    tail_score = _view(big_bf, (n_rows, tail_size, head_dim), (s_ts0, s_ts1, 1), 3, torch.bfloat16)
    req_pool_idx = _view(big_i, (n_rows,), (1,), 4)
    dst_logical_start = _view(big_i, (n_rows,), (1,), 5)
    chunk_src_start = _view(big_i, (n_rows,), (1,), 6)
    n_write = _view(big_i, (n_rows,), (1,), 7)
    n_write[0] = pool_size

    scalar_args = [chunk_k.stride(0), tail_k.stride(0), tail_k.stride(1)]
    assert len(set(scalar_args)) == len(scalar_args), (
        f"JIT dummy scalar args must all be distinct, got {scalar_args}"
    )

    block_d = triton.next_power_of_2(head_dim)

    kernel = _scatter_kpool_tail_updates_kernel[(n_rows, pool_size)](
        chunk_k,
        chunk_score,
        tail_k,
        tail_score,
        req_pool_idx,
        dst_logical_start,
        chunk_src_start,
        n_write,
        chunk_k.stride(0),
        tail_k.stride(0),
        tail_k.stride(1),
        POOL_SIZE=pool_size,
        TAIL_SIZE=tail_size,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )
    return kernel


def _assemble_kernel_name(
    pool_size: int,
    tail_size: int,
    slots_per_page: int,
    head_dim: int,
    preshuffle_tile: int,
    round_scale: bool,
    has_write_mask: bool,
) -> str:
    return (
        f"_kpool_assemble_softmax_rotate_write_cache_kernel"
        f"_PS_{pool_size}"
        f"_TS_{tail_size}"
        f"_SPP_{slots_per_page}"
        f"_HD_{head_dim}"
        f"_PT_{preshuffle_tile}"
        f"_RS_{int(round_scale)}"
        f"_HWM_{int(has_write_mask)}"
    )


def _scatter_kernel_name(
    pool_size: int,
    tail_size: int,
    head_dim: int,
) -> str:
    return (
        f"_scatter_kpool_tail_updates_kernel"
        f"_PS_{pool_size}"
        f"_TS_{tail_size}"
        f"_HD_{head_dim}"
    )


def _default_config() -> dict:
    return {"config": {"num_warps": 4, "num_stages": 2}}


def main():
    parser = argparse.ArgumentParser(description="Generate kpool_assemble_scatter Triton kernel artifacts")
    parser.add_argument("--pool-size", type=int, required=True, help="index_kpool: tokens per pool group")
    parser.add_argument("--tail-size", type=int, required=True, help="index_kpool + tail_extra_slots (tail ring width)")
    parser.add_argument("--slots-per-page", type=int, required=True, help="pool slots per index-cache page")
    parser.add_argument("--head-dim", type=int, required=True, help="indexer head dim (= INDEX_HEAD_DIM)")
    parser.add_argument("--preshuffle-tile", type=int, required=True, help="0 on CUDA; HIP preshuffle tile")
    parser.add_argument("--num-tokens", type=int, default=1024, help="Token count used only for JIT trigger")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    round_scale = True

    # Assemble kernel: compile both HAS_WRITE_MASK variants.
    for hwm in (False, True):
        compiled = _launch_assemble(
            args.pool_size,
            args.tail_size,
            args.slots_per_page,
            args.head_dim,
            args.preshuffle_tile,
            round_scale,
            hwm,
            args.num_tokens,
        )
        name = _assemble_kernel_name(
            args.pool_size,
            args.tail_size,
            args.slots_per_page,
            args.head_dim,
            args.preshuffle_tile,
            round_scale,
            hwm,
        )
        dump_kernel(compiled, args.output_dir, name, _default_config())
        print(f"Generated {name}.{{cubin,json,ptx}} in {args.output_dir}")

    # Scatter kernel: single variant.
    compiled = _launch_scatter(
        args.pool_size,
        args.tail_size,
        args.head_dim,
        args.num_tokens,
    )
    name = _scatter_kernel_name(
        args.pool_size,
        args.tail_size,
        args.head_dim,
    )
    dump_kernel(compiled, args.output_dir, name, _default_config())
    print(f"Generated {name}.{{cubin,json,ptx}} in {args.output_dir}")


if __name__ == "__main__":
    main()
