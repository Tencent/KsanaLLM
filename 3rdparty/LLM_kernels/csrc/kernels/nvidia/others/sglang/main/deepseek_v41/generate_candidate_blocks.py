#!/usr/bin/env python3
# Copyright 2026 Tencent Inc.  All rights reserved.
"""Generate Triton cubin/json/ptx for the DSV4.1 candidate-block kernels.

Usage:
    python generate_candidate_blocks.py --group 8 \
        --logits-dtype float32 --lens-dtype int32 --output_dir <dir>

Kernel file names:
  * _candidate_scores_kernel  tags (G, LD, LI)
  * _mask_candidates_kernel   tags (G, LD, LI)
  * _candidate_flags_kernel   tags (G, K) — one artifact per topk_blocks value
    (K is constexpr in the kernel, see FLAGS_K_VARIANTS)

Everything else is a runtime scalar under do_not_specialize, so the same
cubin serves any rows/width/stride combination:
  * _candidate_scores_kernel:  WIDTH, STRIDE, BLOCKS
  * _candidate_flags_kernel:   STRIDE_ROW, STRIDE_COL, NBLOCKS
  * _mask_candidates_kernel:   WIDTH, STRIDE_ROW, STRIDE_COL, NBLOCKS

The scores kernel runs one program per row and walks its column tiles
sequentially; TILE covers SCORES_TILE_COLUMNS logits columns (4096 -> 512
blocks at GROUP=8) and the artifact is built with SCORES_NUM_WARPS warps.
Block scores are written back into the logits row itself (score of block b
at column b), so the logits row is consumed in place: the caller must finish
its top-k over the raw logits before launching this kernel. The mask kernel
uses a fixed TILE of 1024 (MASK_TILE, as in vLLM).

All kernels bake the PDL grid-dependency protocol (USE_PDL constexpr +
launch_pdl): gdc_wait before the first dependent load, gdc_launch_dependents
after the last store. The C++ launcher follows with allow_pdl=true, gated by
GetEnablePDL() at runtime (KLLM_DISABLE_PDL makes the attribute a no-op).
"""

import argparse
import os
import sys

import torch
import triton

_current_dir = os.path.dirname(os.path.abspath(__file__))
# .../others/sglang/main/deepseek_v41 -> .../kernels/nvidia, where moe/common.py lives.
_nvidia_kernel_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_current_dir))))
sys.path.insert(0, _current_dir)
sys.path.insert(0, _nvidia_kernel_dir)

from moe.common import dump_kernel, performance_kernel  # noqa: E402

from candidate_blocks_kernel import (  # noqa: E402
    _candidate_flags_kernel,
    _candidate_scores_kernel,
    _mask_candidates_kernel,
)

# The flags kernel's K (candidates per row) is constexpr: one artifact per
# topk_blocks value the C++ side dispatches over (512 / 1024 / 2048).
FLAGS_K_VARIANTS = [512, 1024, 2048]

FIXED_NUM_WARPS = 4
FIXED_NUM_STAGES = 2

SCORES_TILE_COLUMNS = 4096
SCORES_NUM_WARPS = 8

# The mask kernel's column tile is fixed, in this generator and in C++.
MASK_TILE = 1024

_DTYPE_TAGS = {
    "float32": "f32",
    "bfloat16": "bf16",
    "int32": "i32",
    "int64": "i64",
}


def scores_tile(group: int) -> int:
    group_pad = triton.next_power_of_2(group)
    return max(1, SCORES_TILE_COLUMNS // group_pad)


def _launch_scores(rows, width, group, logits_dtype, lens_dtype):
    blocks = triton.cdiv(width, group)
    # OUT aliases X on purpose: this is the production layout (block scores
    # written back into the dead logits row after the caller's top-k).
    logits = torch.randn(rows, width, device="cuda", dtype=logits_dtype)
    lens = torch.randint(
        1, width + 1, (rows,), device="cuda", dtype=lens_dtype
    )
    tile = scores_tile(group)

    kernel = _candidate_scores_kernel[(rows,)](
        logits,
        lens,
        logits,
        width,  # WIDTH
        logits.stride(0),  # STRIDE
        blocks,  # BLOCKS
        GROUP=group,
        GROUP_PAD=triton.next_power_of_2(group),
        TILE=tile,
        num_warps=SCORES_NUM_WARPS,
        num_stages=FIXED_NUM_STAGES,
        launch_pdl=True,
        USE_PDL=True,
    )
    return logits, kernel


def _launch_flags(rows, width, group, k):
    # The flags kernel has no logits/lens args; only G and K vary. HAS_STARTS
    # is baked False and ROW_REPEAT 1 (single-token rows, zero-based columns).
    #
    # Triton value-specializes int args equal to 1 into constexprs, which
    # would silently drop them from the AOT runtime signature and desync the
    # C++ marshaling. Warm up with non-1 column/row strides on padded buffers
    # (the kernel multiplies at runtime; our C++ side passes the dense 1/0s).
    nblocks = triton.cdiv(width, group)
    candidates = torch.randint(-1, nblocks, (rows, k), device="cuda", dtype=torch.int32)
    cand_pad = torch.full((rows, k * 2), -1, device="cuda", dtype=torch.int32)
    cand_pad[:, ::2] = candidates
    cand_strided = cand_pad[:, ::2]
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)  # unused (HAS_STARTS False)
    flags = torch.empty((rows, nblocks + 1), device="cuda", dtype=torch.uint8)

    kernel = _candidate_flags_kernel[(rows,)](
        cand_strided,
        starts,
        flags,
        cand_strided.stride(0),  # STRIDE_ROW
        cand_strided.stride(1),  # STRIDE_COL
        0,  # STRIDE_START
        width,  # WIDTH
        nblocks,  # NBLOCKS
        BLOCK_SIZE=group,
        K=k,
        HAS_STARTS=False,
        ROW_REPEAT=1,
        num_warps=FIXED_NUM_WARPS,
        num_stages=FIXED_NUM_STAGES,
        launch_pdl=True,
        USE_PDL=True,
    )
    return flags, kernel


def _launch_mask(rows, width, group, logits_dtype, lens_dtype):
    nblocks = triton.cdiv(width, group)
    logits = torch.randn(rows, width, device="cuda", dtype=logits_dtype)
    logits_pad = torch.zeros((rows, width * 2), device="cuda", dtype=logits_dtype)
    logits_pad[:, ::2] = logits
    logits_strided = logits_pad[:, ::2]
    lens = torch.randint(
        1, width + 1, (rows,), device="cuda", dtype=lens_dtype
    )
    lens_pad = torch.zeros(rows * 2, device="cuda", dtype=lens_dtype)
    lens_pad[::2] = lens
    lens_strided = lens_pad[::2]
    starts = torch.zeros(rows, device="cuda", dtype=lens_dtype)  # unused (HAS_STARTS False)
    flags = torch.zeros(
        (rows, nblocks + 1), device="cuda", dtype=torch.uint8
    ).bernoulli_()

    kernel = _mask_candidates_kernel[(rows, triton.cdiv(width, MASK_TILE))](
        logits_strided,
        starts,
        lens_strided,
        flags,
        logits_strided.stride(0),  # STRIDE_ROW
        logits_strided.stride(1),  # STRIDE_COL
        0,  # STRIDE_START
        lens_strided.stride(0),  # STRIDE_END
        width,  # WIDTH
        nblocks,  # NBLOCKS
        BLOCK_SIZE=group,
        HAS_STARTS=False,
        ROW_REPEAT=1,
        TILE=MASK_TILE,
        num_warps=FIXED_NUM_WARPS,
        num_stages=FIXED_NUM_STAGES,
        launch_pdl=True,
        USE_PDL=True,
    )
    return logits_strided, kernel


def _kernel_name(base, group, logits_tag, lens_tag):
    return f"{base}_G_{group}_LD_{logits_tag}_LI_{lens_tag}"


def main():
    parser = argparse.ArgumentParser(
        description="Generate DSV4.1 candidate-block Triton kernel artifacts"
    )
    parser.add_argument("--group", type=int, required=True, help="Candidate block size (e.g. 8)")
    parser.add_argument(
        "--logits-dtype",
        type=str,
        default="float32",
        choices=sorted(_DTYPE_TAGS.keys() & {"float32", "bfloat16"}),
        help="Indexer logits dtype tag LD",
    )
    parser.add_argument(
        "--lens-dtype",
        type=str,
        default="int32",
        choices=sorted(_DTYPE_TAGS.keys() & {"int32", "int64"}),
        help="seq_lens dtype tag LI",
    )
    parser.add_argument(
        "--rows", type=int, default=64, help="Row count used only for JIT trigger"
    )
    parser.add_argument(
        "--width", type=int, default=4096, help="Logits width used only for JIT trigger"
    )
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    if args.logits_dtype not in _DTYPE_TAGS or args.lens_dtype not in _DTYPE_TAGS:
        parser.error("unsupported dtype combination")

    os.makedirs(args.output_dir, exist_ok=True)

    logits_dtype = getattr(torch, args.logits_dtype)
    lens_dtype = getattr(torch, args.lens_dtype)
    logits_tag = _DTYPE_TAGS[args.logits_dtype]
    lens_tag = _DTYPE_TAGS[args.lens_dtype]

    config = {
        "config": {
            "num_warps": FIXED_NUM_WARPS,
            "num_stages": FIXED_NUM_STAGES,
        }
    }

    jobs = [
        (_candidate_scores_kernel.fn.__name__, _launch_scores, SCORES_NUM_WARPS),
        (_mask_candidates_kernel.fn.__name__, _launch_mask, FIXED_NUM_WARPS),
    ]
    for base, launch, num_warps in jobs:
        def fn(launch=launch):
            out, k = launch(
                args.rows, args.width, args.group, logits_dtype, lens_dtype
            )
            return (out, k)

        compiled, us, _ = performance_kernel(fn)
        name = _kernel_name(base, args.group, logits_tag, lens_tag)
        # The json's num_warps drives the C++ launch block dim, so it must
        # match what the kernel was actually compiled with.
        kernel_config = {
            "config": {"num_warps": num_warps, "num_stages": FIXED_NUM_STAGES}
        }
        dump_kernel(compiled, args.output_dir, name, kernel_config)
        print(
            f"Generated {name}.{{cubin,json,ptx}} in {args.output_dir}"
            f" (kernel_time={us:.1f} us)"
        )

    for k_variant in FLAGS_K_VARIANTS:
        def launch_flags(k_variant=k_variant):
            out, k = _launch_flags(args.rows, args.width, args.group, k_variant)
            return (out, k)

        compiled, us, _ = performance_kernel(launch_flags)
        name = f"{_candidate_flags_kernel.fn.__name__}_G_{args.group}_K_{k_variant}"
        dump_kernel(compiled, args.output_dir, name, config)
        print(
            f"Generated {name}.{{cubin,json,ptx}} in {args.output_dir}"
            f" (kernel_time={us:.1f} us)"
        )


if __name__ == "__main__":
    main()
