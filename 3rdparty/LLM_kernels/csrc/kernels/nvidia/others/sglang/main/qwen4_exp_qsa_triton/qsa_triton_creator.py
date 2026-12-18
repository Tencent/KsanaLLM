#!/usr/bin/env python3
"""Batch-generate Qwen4-Exp QSA triton kernel artifacts.

Covers the six triton kernels (sparse GQA prefill / chunk prefill, fa2
valid counts / prefix sum, compact KV gather, block-index expansion) across
all TP geometries and H20 launch configs — see generate_qsa_triton.py for
the variant table.

Usage:
    python qsa_triton_creator.py <OUTPUT_DIR>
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

from generate_qsa_triton import generate_kernel_variants  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <OUTPUT_DIR>", file=sys.stderr)
        return 2

    output_dir = sys.argv[1]
    print("Generating Qwen4-Exp QSA triton kernels...")
    generate_kernel_variants(output_dir)
    print("Done. Generated qwen4_exp_qsa_triton kernels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
