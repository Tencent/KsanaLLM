#!/usr/bin/env python3
"""Batch-generate all humming FP8 quant Triton kernel variants.

Computes the unique N values needed across (model, tp, ep) configurations,
then iterates them in-process (single torch/triton import) and delegates each
N to both generators.

Usage:
    python triton_fp8_quant_creator.py <OUTPUT_DIR>
"""

import os
import sys

# Pin to the first visible GPU so compilation doesn't fan out across devices.
cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
if cuda_devices:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices.split(",")[0]

# Allow import of the sibling generator modules.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from generate_triton_fp8_quant import generate_kernel_variant as generate_quant  # noqa: E402
from generate_triton_silu_mul_quant import generate_kernel_variant as generate_silu_mul_quant  # noqa: E402


# Model configs: name, H (hidden_size), I (inter_size).
MODELS = (
    ("Flash", 4096, 2048),
    ("Pro",   7168, 3072),
    # DeepSeek-V4.1-Flash: H=5120 (config.json "dim"), I=2304 (moe_inter_dim).
    ("V41Flash", 5120, 2304),
)

# TP / EP combinations to enumerate.
TPS = (1, 2, 4, 8)
EPS = (1, 2, 4, 8)


def collect_n_values():
    """Collect unique N values across all (model, tp, ep) combinations.

    For each combination we need two kernels:
      N1 = H                 (GEMM1: full hidden_size)
      N2 = ceil(I / moe_tp)  (GEMM2: inter_size sharded by moe_tp = max(tp/ep, 1))

    Both generators require N to be a multiple of 64, so a combination whose sharded
    inter_size is not divisible by 64 (e.g. DeepSeek-V4.1-Flash's I=2304 with moe_tp=8 -> 288)
    cannot be built at all and is skipped instead of aborting the whole batch.
    """
    n_set = set()
    for name, h, i in MODELS:
        for tp in TPS:
            for ep in EPS:
                moe_tp = max(tp // ep, 1)
                for n in (h, -(-i // moe_tp)):  # ceil(I / moe_tp)
                    if n % 64 != 0:
                        print(f"skipping N={n} ({name}, moe_tp={moe_tp}): generators require a multiple of 64")
                        continue
                    n_set.add(n)
    return sorted(n_set)


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <OUTPUT_DIR>", file=sys.stderr)
        return 2

    output_dir = sys.argv[1]

    n_values = collect_n_values()
    total = len(n_values)
    print(f"Generating FP8 quant + SiluAndMul+FP8 quant kernels for {total} unique N values...")

    for idx, n in enumerate(n_values, start=1):
        print(f"[{idx}/{total}] N={n}: triton FP8 quant kernel")
        generate_quant(n=n, output_dir=output_dir)
        print(f"[{idx}/{total}] N={n}: fused SiluAndMul+FP8 quant kernel")
        generate_silu_mul_quant(n=n, output_dir=output_dir)

    print(f"Done. Generated kernels for {total} N values.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
