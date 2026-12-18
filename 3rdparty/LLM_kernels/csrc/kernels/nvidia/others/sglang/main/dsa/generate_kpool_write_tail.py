#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
"""Generate fused multi-token KPOOL artifacts for fixed-length paged buckets."""

import argparse
import os
import re
import sys

import torch
import triton

_current_dir = os.path.dirname(os.path.abspath(__file__))
_nvidia_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_current_dir))))
sys.path.insert(0, _nvidia_dir)

from moe.common import dump_kernel  # noqa: E402
from kpool_write_tail_kernel import _kpool_write_tail_and_maybe_compress_kernel  # noqa: E402


def _kernel_name(num_tokens, pool_size, tail_size, slots_per_page, head_dim):
    return (
        f"_kpool_write_tail_and_maybe_compress_kernel_N_{num_tokens}"
        f"_PS_{pool_size}_TS_{tail_size}_SPP_{slots_per_page}_HD_{head_dim}_RS_1"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-tokens", type=int, required=True)
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--tail-size", type=int, required=True)
    parser.add_argument("--slots-per-page", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    assert args.num_tokens >= 2
    assert args.tail_size >= args.pool_size - 1 + args.num_tokens
    os.makedirs(args.output_dir, exist_ok=True)

    batch = 2
    dim = args.head_dim
    device = "cuda"
    pitch = args.slots_per_page * (dim + 4)
    max_pools = triton.cdiv(args.num_tokens, args.pool_size)
    cache = torch.empty((batch, pitch), dtype=torch.uint8, device=device)
    chunk = torch.empty((batch * args.num_tokens, dim), dtype=torch.bfloat16, device=device)
    score = torch.empty_like(chunk)
    tail = torch.empty((batch, args.tail_size, dim), dtype=torch.bfloat16, device=device)
    tail_score = torch.empty_like(tail)
    req = torch.empty((batch,), dtype=torch.int32, device=device)
    start = torch.empty_like(req)
    loc = torch.empty((batch, max_pools), dtype=torch.int32, device=device)
    ape = torch.empty((args.pool_size, dim), dtype=torch.float32, device=device)

    # Compile without executing dummy metadata. All six scalar parameters use
    # do_not_specialize so even write_loc_stride == 1 remains in the C++ ABI.
    compiled = _kpool_write_tail_and_maybe_compress_kernel.warmup(
        cache.view(torch.float8_e4m3fn), cache.view(torch.float32), chunk, score,
        tail, tail_score, req, start, loc, ape,
        dim, args.tail_size * dim, dim, dim, max_pools, pitch,
        N=args.num_tokens, POOL_SIZE=args.pool_size, TAIL_SIZE=args.tail_size,
        SLOTS_PER_PAGE=args.slots_per_page, HEAD_DIM=dim, ROUND_SCALE=True,
        BLOCK_D=triton.next_power_of_2(dim), num_warps=4, num_stages=2, grid=(batch,),
    )
    # Fail the AOT build if a compiler change alters the runtime parameter layout:
    # ten pointers, six int32 scalars, then one or two Triton scratch pointers.
    entry = re.search(r"\.entry\s+\w+\s*\((.*?)\)", compiled.asm["ptx"], re.S)
    assert entry is not None, "Missing PTX entry signature"
    param_types = re.findall(r"\.param\s+\.(\w+)", entry.group(1))
    business_types = ["u64"] * 10 + ["u32"] * 6
    assert param_types in (
        business_types + ["u64"],
        business_types + ["u64"] * 2,
    ), f"Unexpected kernel ABI: triton={triton.__version__}, params={param_types}"
    # TritonArgs supplies null scratch pointers; never emit a kernel that needs
    # scratch allocation. Require metadata for each scratch parameter present.
    scratch_count = len(param_types) - len(business_types)
    scratch_sizes = {
        "global_scratch_size": getattr(compiled.metadata, "global_scratch_size", None),
        "profile_scratch_size": getattr(compiled.metadata, "profile_scratch_size", 0 if scratch_count == 1 else None),
    }
    assert all(size == 0 for size in scratch_sizes.values()), (
        f"Null scratch pointers require zero scratch sizes: triton={triton.__version__}, {scratch_sizes}"
    )
    name = _kernel_name(args.num_tokens, args.pool_size, args.tail_size, args.slots_per_page, dim)
    dump_kernel(compiled, args.output_dir, name, {"config": {"num_warps": 4, "num_stages": 2}})
    print(f"Generated {name}.{{cubin,json,ptx}} in {args.output_dir}")


if __name__ == "__main__":
    main()
