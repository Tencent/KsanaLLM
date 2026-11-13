#!/usr/bin/env python3
"""Generate Triton cubin/json/ptx for the Qwen4-Exp PLE ngram-hash kernel.

Compiles `_qwen4_ngram_hash_kernel` (fixed constexpr geometry: NGRAM_SIZE=3,
HEADS_PER_NGRAM=8, NGRAM_HEADS=16, BLOCK_SIZE=256) and dumps artifacts to
<output_dir>.  Follows the same pattern as
moe/qwen4_exp_hc_mix/generate_hc_mix.py: wrap the JIT call in a fn() that
returns (output, kernel_handle) so `moe/common.performance_kernel` can capture
the compiled kernel.

Usage:
    python generate_ple_ngram_hash.py --output_dir /path/to/triton_kernels
"""

import argparse
import os
import sys

import torch

_here = os.path.dirname(os.path.abspath(__file__))
# moe/common.py lives four levels up (others/sglang/main/<here> -> nvidia/moe).
_moe_dir = os.path.normpath(os.path.join(_here, "..", "..", "..", "..", "moe"))
sys.path.insert(0, _moe_dir)
sys.path.insert(0, _here)

from common import dump_kernel, performance_kernel  # noqa: E402
from ple_ngram_hash_triton import fused_ple_ngram_hash  # noqa: E402

KERNEL_NAME = "_qwen4_ngram_hash_kernel"
_NUM_WARPS = 4
_NUM_STAGES = 3


def generate_kernel_variant(output_dir: str) -> None:
    """Compile the ngram-hash kernel (single fixed-geometry variant)."""
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda")
    num_tokens = 4  # decode-size batch; exercises the masked tail path
    contexts = torch.randint(0, 200000, (num_tokens, 3), dtype=torch.long, device=device)
    multipliers = torch.randint(1, 1 << 30, (3,), dtype=torch.long, device=device)
    vocab_sizes = torch.randint(4096, 1 << 24, (16,), dtype=torch.long, device=device)
    offsets = torch.arange(0, 16 * (1 << 24), 1 << 24, dtype=torch.long, device=device)
    eos_token_id = 151645

    def fn():
        out, k = fused_ple_ngram_hash(contexts, multipliers, vocab_sizes, offsets, eos_token_id)
        return (out, k)

    compiled_kernel, kernel_time_us, _ = performance_kernel(fn)

    out_check, _ = fused_ple_ngram_hash(contexts, multipliers, vocab_sizes, offsets, eos_token_id)
    assert out_check.shape == (num_tokens, 16), (
        f"Expected out shape ({num_tokens}, 16), got {tuple(out_check.shape)}"
    )

    default_config = {
        "config": {
            # Recorded in <name>.json so the C++ wrapper knows how many
            # warps/stages the cubin expects.
            "num_warps": _NUM_WARPS,
            "num_stages": _NUM_STAGES,
        }
    }

    dump_kernel(compiled_kernel, output_dir, KERNEL_NAME, default_config)
    print(
        f"Generated {KERNEL_NAME}.{{cubin,json,ptx}} in {output_dir} "
        f"(kernel_time={kernel_time_us:.1f} us)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate Qwen4-Exp PLE ngram-hash triton kernel artifacts"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for .cubin / .json / .ptx files",
    )
    args = parser.parse_args()
    generate_kernel_variant(args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
