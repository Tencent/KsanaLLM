#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
"""Generate unspecialized AOT kernels without launching a collective.

No pointer alignment or scalar-value specialization: arbitrary tail lengths,
N=1, and offset Tensor views use the same ABI as the C++ launcher.
"""
import argparse
import re
import sys
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from moe.common import dump_kernel

from lpar_kernels import lpar_amax, lpar_amax_finish, lpar_quantize, lpar_restore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    major, minor = torch.cuda.get_device_capability(0)
    target = GPUTarget("cuda", major * 10 + minor, 32)
    jobs = [
        (lpar_amax, {"X": "*bf16", "Partials": "*fp32", "N": "i32"}, {"BLOCK": 4096}, "lpar_amax"),
        (lpar_amax_finish, {"Partials": "*fp32", "A": "*fp32", "N": "i32"}, {"BLOCK": 1024}, "lpar_amax_finish"),
    ]
    for mode, dtype in (("fp8", "fp8e4nv"),):
        jobs.extend([
            (lpar_quantize, {"X": "*bf16", "Q": f"*{dtype}", "A": "*fp32", "N": "i32", "Cap": "fp32"},
             {"BLOCK": 1024}, f"lpar_quantize_MODE_{mode}"),
            (lpar_restore, {"Q": f"*{dtype}", "Y": "*bf16", "A": "*fp32", "N": "i32", "Cap": "fp32"},
             {"BLOCK": 1024}, f"lpar_restore_MODE_{mode}"),
        ])
    for fn, signature, constants, stem in jobs:
        constants = {**constants, "USE_PDL": True}
        compiled = triton.compile(ASTSource(fn, signature, constants), target=target,
                                  options={"num_warps": 4, "num_stages": 2, "enable_fp_fusion": False, "launch_pdl": True})
        # C++ uses TritonArgs (two implicit zero scratch pointers). Reject a
        # different compiler ABI or kernels requiring allocated scratch.
        parameters = re.findall(r"^\s*\.param\s", compiled.asm["ptx"], re.MULTILINE)
        if len(parameters) != len(signature) + 2:
            raise RuntimeError(f"{stem}: compiler ABI differs from TritonArgs")
        if compiled.metadata.global_scratch_size or compiled.metadata.profile_scratch_size:
            raise RuntimeError(f"{stem}: implicit scratch is required")
        dump_kernel(compiled, args.output_dir, stem,
                    {"config": {"num_warps": compiled.metadata.num_warps,
                                "num_stages": compiled.metadata.num_stages}})
        print(f"Generated {stem} for sm{major}{minor}", flush=True)


if __name__ == "__main__":
    main()
