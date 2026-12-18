#!/usr/bin/env python3
"""Batch-generate Qwen4-Exp PLE ngram-hash triton kernel artifacts.

The Qwen4-Exp PLE hash geometry is fixed (NGRAM_SIZE=3, HEADS_PER_NGRAM=8,
NGRAM_HEADS=16, BLOCK_SIZE=256), so this driver has a single variant.

Usage:
    python ple_ngram_hash_creator.py <OUTPUT_DIR>
"""

import os
import sys

# Pin to the first visible GPU so compilation doesn't fan out across devices.
_cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
if _cuda_devices:
    os.environ["CUDA_VISIBLE_DEVICES"] = _cuda_devices.split(",")[0]

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from generate_ple_ngram_hash import generate_kernel_variant  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <OUTPUT_DIR>", file=sys.stderr)
        return 2

    output_dir = sys.argv[1]
    print("Generating Qwen4-Exp PLE ngram-hash kernel...")
    generate_kernel_variant(output_dir)
    print("Done. Generated qwen4_exp_ple_triton ngram-hash kernel.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
