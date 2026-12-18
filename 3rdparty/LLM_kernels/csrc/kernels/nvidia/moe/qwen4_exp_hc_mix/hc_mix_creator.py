#!/usr/bin/env python3
"""Batch-generate Qwen4-Exp HyperConnection mix triton kernel variants.

Enumerates the (hc_count, hidden_size, lowrank) triples covering the
Qwen3.8-Flash-Next config space (and any close cousin in the qwen4_exp
family), then delegates each triple to `generate_hc_mix.generate_kernel_variant`.

Usage:
    python hc_mix_creator.py <OUTPUT_DIR>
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

from generate_hc_mix import generate_kernel_variant  # noqa: E402


# (hc_count, hidden_size, lowrank) triples.
#
# Qwen3.8-Flash-Next-FP8 (Qwen4-Exp preview) uses hc_count=4, hs=2560,
# lowrank=320 — the language-model residual stream.  MTP layer bumps
# hc_count to 5 (`mtp_hc=True` → hc_count + 1) but 5 * 2560 = 12800 does
# NOT satisfy `HC * H % 2048 == 0` (sglang's `_jit_mix_ok` predicate), so
# the fused kernel is unused for MTP; sglang falls back to the unfused
# `_mix_compute` (torch.compile) path there. We only compile the HC=4
# variant here.
# hyper_connection is not TP-sharded (weights are replicated per rank),
# so the shape is invariant across TP degrees.
VARIANTS = (
    (4, 2560, 320),   # language layers only; MTP layer uses unfused fallback
)


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <OUTPUT_DIR>", file=sys.stderr)
        return 2

    output_dir = sys.argv[1]
    total = len(VARIANTS)
    print(f"Generating Qwen4-Exp hc_mix kernels for {total} variants...")

    for idx, (hc, hs, lowrank) in enumerate(VARIANTS, start=1):
        print(f"[{idx}/{total}] HC={hc}, HS={hs}, LOWRANK={lowrank}")
        generate_kernel_variant(hc=hc, hs=hs, lowrank=lowrank, output_dir=output_dir)

    print(f"Done. Generated hc_mix kernels for {total} variants.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
