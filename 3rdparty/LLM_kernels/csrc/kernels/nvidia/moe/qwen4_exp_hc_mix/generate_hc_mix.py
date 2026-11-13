#!/usr/bin/env python3
"""Generate Triton cubin/json/ptx for Qwen4-Exp HyperConnection mix kernel.

Compiles `_hc_mix_persistent_kernel` for a specific (hc_count, hidden_size,
lowrank) triple and dumps artifacts to <output_dir>.

Usage:
    python generate_hc_mix.py --hc 4 --hs 2560 --lowrank 320 \
                              --output_dir /path/to/triton_kernels

Follows the same pattern as humming_triton_fp8_quant/generate_triton_fp8_quant.py:
wrap the JIT call in a fn() that returns (output, kernel_handle) so
`common.performance_kernel` can capture the compiled kernel.
"""

import argparse
import os
import sys

import torch

# Allow import of sibling ``hc_mix_triton`` and parent moe/common.
_here = os.path.dirname(os.path.abspath(__file__))
_moe_dir = os.path.dirname(_here)
sys.path.insert(0, _moe_dir)
sys.path.insert(0, _here)

from common import dump_kernel, performance_kernel  # noqa: E402
from hc_mix_triton import fused_hc_mix, hc_mix_shape_ok  # noqa: E402


def generate_kernel_variant(
    hc: int,
    hs: int,
    lowrank: int,
    output_dir: str,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Compile the HC mix kernel for one (hc, hs, lowrank) triple.

    HC / HS / LOWRANK are baked into the cubin as constexpr; other block
    dimensions (BLOCK_N/K/J/R) are hardcoded upstream to (32, 256, 32, 64)
    for the (hc=4, hs=2560, lowrank=320) shape family and don't participate
    in the AOT key.
    """
    assert hc_mix_shape_ok(hc, hs), (
        f"HC*HS ({hc * hs}) must be % 2048 and HS ({hs}) must be % 8"
    )
    assert lowrank > 0 and lowrank % 8 == 0, f"LOWRANK ({lowrank}) must be > 0 and % 8"
    os.makedirs(output_dir, exist_ok=True)

    # Small rows count (<= _FUSED_MIX_MAX_ROWS = 16) — this kernel targets
    # decode-size batches. Use 4 rows to exercise the row-masked path.
    max_rows = 4
    device = torch.device("cuda")

    # Inputs match `GatedResidual.mix` shapes.
    x = torch.randn(max_rows, hc * hs, dtype=dtype, device=device)
    w_down = torch.randn(lowrank, hc * hs, dtype=dtype, device=device)
    w_up = torch.randn(hc * hs, lowrank, dtype=dtype, device=device)

    def fn():
        out, k = fused_hc_mix(x, w_down, w_up, hc, hs)
        return (out, k)

    # performance_kernel triggers the JIT compile and captures the handle.
    compiled_kernel, kernel_time_us, _ = performance_kernel(fn)

    # Sanity check output shape.
    out_check, _ = fused_hc_mix(x, w_down, w_up, hc, hs)
    assert out_check.shape == (max_rows, hs), (
        f"Expected out shape ({max_rows}, {hs}), got {tuple(out_check.shape)}"
    )
    assert out_check.dtype == dtype

    kernel_name = f"_hc_mix_persistent_kernel_HC_{hc}_HS_{hs}_LOWRANK_{lowrank}"

    default_config = {
        "config": {
            # These match the launch above and are recorded in <name>.json so
            # the C++ wrapper knows how many warps/stages the cubin expects.
            "num_warps": 8,
            "num_stages": 1,
        }
    }

    dump_kernel(compiled_kernel, output_dir, kernel_name, default_config)
    print(
        f"Generated {kernel_name}.{{cubin,json,ptx}} in {output_dir} "
        f"(kernel_time={kernel_time_us:.1f} us)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate Qwen4-Exp HyperConnection mix triton kernel artifacts"
    )
    parser.add_argument("--hc", type=int, required=True, help="hc_count (branches)")
    parser.add_argument("--hs", type=int, required=True, help="hidden_size per branch")
    parser.add_argument("--lowrank", type=int, required=True, help="lowrank projection dim")
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for .cubin / .json / .ptx files",
    )
    args = parser.parse_args()

    generate_kernel_variant(
        hc=args.hc, hs=args.hs, lowrank=args.lowrank, output_dir=args.output_dir
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
