#!/usr/bin/env python3
"""Emit a small synthetic engram embedding table for the C++ unit tests.

The real table is ~98GB per layer, far too large to load in a test, so the gather logic is
verified against a few thousand rows instead. Only the byte pattern matters: the tests check
that rows land at the right offsets and that out-of-shard rows are zeroed, not any numeric
property of fp8 values.

Layout (little-endian):
    magic "ENGRAMWT" | version u32 | rows u32 | head_dim u32 | block_size u32
    weight: rows * head_dim bytes        (fp8 e4m3, arbitrary bytes)
    scale:  rows * (head_dim / block_size) bytes  (fp8 e8m0)

Usage:
    python3 engram_test_weight.py --out /path/to/weight.bin [--rows 4096] [--head_dim 256]
"""

import argparse
import struct
import sys

import numpy as np

MAGIC = b"ENGRAMWT"
HEADER = struct.Struct("<8sIIII")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output binary path")
    parser.add_argument("--rows", type=int, default=4096, help="number of table rows")
    parser.add_argument("--head_dim", type=int, default=256, help="embedding dim per row")
    parser.add_argument("--block_size", type=int, default=32, help="fp8 scale block size")
    parser.add_argument("--seed", type=int, default=20260914)
    args = parser.parse_args()

    if args.head_dim % args.block_size != 0:
        print(f"head_dim {args.head_dim} must be a multiple of block_size {args.block_size}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(args.seed)
    rows = args.rows
    scale_dim = args.head_dim // args.block_size
    # Row 0 stays all-zero: a sentinel the tests can recognise, and it makes an accidental
    # "wrong row" failure visible as non-zero bytes where zeros were expected.
    weight = rng.integers(1, 256, size=(rows, args.head_dim), dtype=np.uint8)
    weight[0] = 0
    scale = rng.integers(1, 256, size=(rows, scale_dim), dtype=np.uint8)
    scale[0] = 0

    with open(args.out, "wb") as handle:
        handle.write(HEADER.pack(MAGIC, 1, rows, args.head_dim, args.block_size))
        handle.write(weight.tobytes())
        handle.write(scale.tobytes())
    print(f"wrote {args.out}: {rows} rows, head_dim {args.head_dim}, block_size {args.block_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
