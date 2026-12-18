#!/usr/bin/env python3
"""Reproduce the hc-mix (fused HyperConnection mix) run-to-run determinism check.

`_hc_mix_persistent_kernel` accumulates `x @ w_down^T` into the fp32 scratch
`t_raw` with device-scope `tl.atomic_add` (phase A), so partial sums coming from
different k-chunks land in whatever order the CTAs finish.  fp32 addition is not
associative, so `t_raw` is not bitwise reproducible.  What matters downstream is
whether that jitter survives into the kernel's *observable* bf16 output.

One sample (H20, 78 SMs, triton 3.3.1, 2026-09-17, 50 launches per row count,
one fixed random input per row count).  The differing-run *counts* move with the
seed and the number of launches; the split described below is what reproduces:

    rows  t_raw differing   out differing   t_raw spread   out spread
       1         49/49           0/49        9.155e-05      0.000e+00
       2         49/49           0/49        9.155e-05      0.000e+00
       4         49/49           0/49        9.155e-05      0.000e+00
       8         49/49           1/49        1.221e-04      1.926e-34
      16         49/49          32/49        1.221e-04      7.812e-03

Read that as: the accumulator always jitters (a few fp32 ulps on |t_raw|~347),
but at decode-size row counts the bf16 rounding absorbs it, so the fused path's
output is bitwise stable for rows <= 4 -- which is what bs<=4 decode uses
(`HyperConnectionLayer::ForwardMix`, `fused_path_ok_ && rows <= 16`; the unfused
fallback covers prefill rows>16 and MTP hc=5).  At rows >= 8 a 1-bf16-ulp output
difference does appear, so the fused path is not reproducible for larger decode
batches.

Caveats on reading the table: row-level stability for rows <= 4 is an observed
property, not a proof (it depends on no element in that sample landing on a bf16
rounding boundary); the occasional rows<8 hit is a near-zero output element
(|out| ~ 1e-34), i.e. numerically irrelevant; and the rows=16 differences are at
the full 1-bf16-ulp level (7.812e-03 on |out| of order 1), which is real.

This is a measurement tool, not a gate: it only reports.  Pass `--strict` to
exit non-zero when any output-level difference is seen (which is the *current*
behaviour at rows >= 8, so do not wire that into CI without first making the
kernel deterministic).

Usage:
    CUDA_VISIBLE_DEVICES=<free gpu> \
        /data/miniconda3/envs/env-3.10/bin/python3 tools/hc_mix_determinism_probe.py
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

# Repository-relative import of the ported kernel source (JIT path, same
# constexprs and num_warps as the AOT cubin the C++ wrapper loads).
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HC_DIR = os.path.join(
    _REPO,
    "3rdparty/LLM_kernels/csrc/kernels/nvidia/moe/qwen4_exp_hc_mix",
)
sys.path.insert(0, os.path.dirname(_HC_DIR))
sys.path.insert(0, _HC_DIR)

from hc_mix_triton import _hc_mix_persistent_kernel, fused_hc_mix  # noqa: E402

HC, HS, LOWRANK = 4, 2560, 320
K = HC * HS
ROWS_PAD = 16  # `_FUSED_MIX_MAX_ROWS`; hardcoded rows_pad in fused_hc_mix


def _describe(tensors, label):
    """Return (n_differing_after_first, max per-element spread)."""
    first = tensors[0]
    n_diff = sum(1 for t in tensors[1:] if not torch.equal(t, first))
    stack = torch.stack([t.float() for t in tensors])
    spread = (stack.max(dim=0).values - stack.min(dim=0).values).max().item()
    del label
    return n_diff, spread


def probe_output(rows, iters, seed):
    """Determinism of the kernel's observable output (calls the public entry)."""
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    x_in = torch.randn(rows, K, dtype=torch.bfloat16, device=dev)
    w_down = torch.randn(LOWRANK, K, dtype=torch.bfloat16, device=dev)
    w_up = torch.randn(K, LOWRANK, dtype=torch.bfloat16, device=dev)

    outs = []
    for _ in range(iters):
        out, _kernel = fused_hc_mix(x_in, w_down, w_up, HC, HS)
        outs.append(out.clone())
    torch.cuda.synchronize()
    return _describe(outs, "out")


def probe_t_raw(rows, iters, seed):
    """Determinism of the phase-A fp32 accumulator (direct launch, owned buffer)."""
    dev = torch.device("cuda")
    num_ctas = torch.cuda.get_device_properties(dev).multi_processor_count
    torch.manual_seed(seed)
    x_in = torch.randn(rows, K, dtype=torch.bfloat16, device=dev)
    w_down = torch.randn(LOWRANK, K, dtype=torch.bfloat16, device=dev)
    w_up = torch.randn(K, LOWRANK, dtype=torch.bfloat16, device=dev)
    out = torch.empty(rows, HS, dtype=torch.bfloat16, device=dev)

    t_raws, scale = [], 0.0
    for _ in range(iters):
        t_raw = torch.empty(ROWS_PAD, LOWRANK, dtype=torch.float32, device=dev)
        counters = torch.zeros(3, dtype=torch.int32, device=dev)
        _hc_mix_persistent_kernel[(num_ctas,)](
            x_in, w_down, w_up, t_raw, out, counters,
            K, LOWRANK, HS, rows, num_ctas, 1.0 / HC,
            ROWS=ROWS_PAD, HC=HC, BLOCK_N=32, BLOCK_K=256, BLOCK_J=32, BLOCK_R=64,
            num_warps=8,
        )
        torch.cuda.synchronize()
        t_raws.append(t_raw.clone())
        scale = max(scale, t_raws[-1][:rows].abs().max().item())
    return (*_describe(t_raws, "t_raw"), scale)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iters", type=int, default=50,
                        help="launches per row count (default 50)")
    parser.add_argument("--seed", type=int, default=7, help="input seed (default 7)")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 16],
                        help="row counts to probe (default 1 2 4 8 16)")
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero if any output-level difference is seen")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device visible", file=sys.stderr)
        return 2

    props = torch.cuda.get_device_properties(0)
    print(f"device: {torch.cuda.get_device_name(0)} ({props.multi_processor_count} SMs), "
          f"iters={args.iters}, seed={args.seed}, hc={HC} hs={HS} lowrank={LOWRANK}")
    print(f"{'rows':>5} {'t_raw differ':>13} {'out differ':>11} "
          f"{'t_raw spread':>13} {'out spread':>12} {'|t_raw|max':>11}")
    any_out_diff = False
    for rows in args.rows:
        n_tr, s_tr, scale = probe_t_raw(rows, args.iters, args.seed)
        n_out, s_out = probe_output(rows, args.iters, args.seed)
        any_out_diff |= n_out > 0
        print(f"{rows:5d} {n_tr:>8}/{args.iters - 1:<4} {n_out:>6}/{args.iters - 1:<4} "
              f"{s_tr:>13.3e} {s_out:>12.3e} {scale:>11.4f}")

    if args.strict and any_out_diff:
        print("\nstrict: output-level run-to-run differences present", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
