# Adapted from
# https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/quantization/fp8_kernel.py
# (w8a8_block_fp8_matmul_triton / _w8a8_block_fp8_matmul).
#
# Copyright 2026 Tencent Inc. All rights reserved.
# Copyright 2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import argparse
import os
import sys

import torch
import triton
import triton.language as tl

current_dir = os.path.dirname(os.path.abspath(__file__))
common_dir = os.path.abspath(os.path.join(current_dir, '..', '..', 'moe'))
sys.path.insert(0, common_dir)

from common import dump_kernel, performance_kernel  # noqa: E402


@triton.jit
def w8a8_block_fp8_matmul(
    # Pointers to inputs and output
    A,
    B,
    C,
    As,
    Bs,
    # Shape for matmul
    M,
    N,
    K,
    # Block size for block-wise quantization
    group_n,
    group_k,
    # Stride for inputs and output
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_As_m,
    stride_As_k,
    stride_Bs_k,
    stride_Bs_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    needs_masking: tl.constexpr,
):
    """Triton-accelerated function used to perform linear operations (dot
    product) on input tensors `A` and `B` with block-wise quantization, and store the result in output
    tensor `C`.
    """

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    As_ptrs = As + offs_am * stride_As_m
    offs_bsn = offs_bn // group_n
    Bs_ptrs = Bs + offs_bsn * stride_Bs_n
    n_tiles_k_per_group_k = group_k // BLOCK_SIZE_K

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if needs_masking:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        else:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)

        a_s = tl.load(As_ptrs)
        b_s = tl.load(Bs_ptrs)

        scale_step_k = tl.where((k + 1) % n_tiles_k_per_group_k == 0, 1, 0)
        accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
        As_ptrs += scale_step_k * stride_As_k
        Bs_ptrs += scale_step_k * stride_Bs_k

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def generate_kernel_variant(output_dir, group_n, group_k, compute_type, needs_masking,
                            block_size_m, block_size_n, block_size_k, group_size_m,
                            num_warps, num_stages, tune=False):
    """Compile one cubin variant and dump {cubin,json,ptx}.

    The dummy shapes are chosen so that every runtime-variable integer (M, N, K
    and the non-unit strides) is compiled *unspecialized*: triton bakes
    divisibility-by-16 / equal-to-1 hints into the cubin, and the C++ launcher
    passes arbitrary M at runtime. M=33 and N=1793 are neither divisible by 16
    nor 1; K follows needs_masking (1280 for the unmasked variant, where the
    runtime guarantees K % group_k == 0; 1281 otherwise).

    With tune=True, num_warps x num_stages are searched over the same space as
    fused_moe / vllm benchmark_moe and the fastest combo is kept. Both only
    affect the launch config (recorded in the .json), never the kernel file
    name, so the C++ launcher needs no change. Tuning runs on the same
    unspecialized dummy shapes as the dumped cubin to keep the timing
    representative of the artifact that ships.
    """
    torch.manual_seed(0)
    m, n, k = 33, 1793, (1280 if not needs_masking else 1281)
    m_pad = triton.cdiv(m, 4) * 4  # rows the activation quant kernel actually writes

    a = torch.randn(m_pad, k, device='cuda').to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device='cuda').to(torch.float8_e4m3fn)
    c = torch.empty(m, n, device='cuda',
                    dtype=torch.bfloat16 if compute_type == "BF16" else torch.float16)
    # Column-major activation scales [k/group_k, m_pad], matching
    # InvokePerTokenGroupQuantFp8E4m3(is_column_major=true): scale(t, g) at [g*m_pad + t].
    a_scale = torch.rand(triton.cdiv(k, group_k), m_pad, device='cuda', dtype=torch.float32)
    b_scale = torch.rand(triton.cdiv(n, group_n), triton.cdiv(k, group_k), device='cuda', dtype=torch.float32)

    config = {
        "BLOCK_SIZE_M": block_size_m,
        "BLOCK_SIZE_N": block_size_n,
        "BLOCK_SIZE_K": block_size_k,
        "GROUP_SIZE_M": group_size_m,
    }
    grid = lambda META: (triton.cdiv(m, META['BLOCK_SIZE_M']) * triton.cdiv(n, META['BLOCK_SIZE_N']),)

    def make_fn(warps, stages):
        def fn():
            kernel = w8a8_block_fp8_matmul[grid](
                a, b, c, a_scale, b_scale, m, n, k, group_n, group_k,
                a.stride(0), a.stride(1),          # stride_am, stride_ak
                b.stride(1), b.stride(0),          # stride_bk, stride_bn
                c.stride(0), c.stride(1),          # stride_cm, stride_cn
                1, a_scale.stride(0),              # stride_As_m, stride_As_k (column-major)
                b_scale.stride(1), b_scale.stride(0),  # stride_Bs_k, stride_Bs_n
                **config, needs_masking=needs_masking,
                num_warps=warps, num_stages=stages,
            )
            return c, kernel
        return fn

    compiled_kernel, kernel_time_us, _ = performance_kernel(make_fn(num_warps, num_stages))
    best_config = {"num_warps": num_warps, "num_stages": num_stages}

    if tune:
        for warps in (4, 8):
            for stages in (2, 3, 4, 5):
                if (warps, stages) == (num_warps, num_stages):
                    continue  # already timed as the baseline
                try:
                    kernel, t_us, _ = performance_kernel(make_fn(warps, stages))
                except Exception as e:
                    print(f"Skipping num_warps={warps} num_stages={stages}: {e}")
                    continue
                if t_us < kernel_time_us:
                    compiled_kernel, kernel_time_us = kernel, t_us
                    best_config = {"num_warps": warps, "num_stages": stages}

    kernel_name = (f"w8a8_block_fp8_matmul_group_n_{group_n}_group_k_{group_k}"
                   f"_BLOCK_SIZE_M_{block_size_m}_BLOCK_SIZE_N_{block_size_n}"
                   f"_BLOCK_SIZE_K_{block_size_k}_GROUP_SIZE_M_{group_size_m}"
                   f"_needs_masking_{needs_masking}_compute_type_{compute_type}")
    dump_kernel(compiled_kernel, output_dir, kernel_name, {"config": best_config})
    print(f"Generated {kernel_name}.cubin (num_warps={best_config['num_warps']}, "
          f"num_stages={best_config['num_stages']}, kernel_time={kernel_time_us:.1f} us)")


def main():
    parser = argparse.ArgumentParser(description="Generate w8a8_block_fp8_matmul triton kernel artifacts")
    parser.add_argument('--output_dir', type=str, default="./")
    parser.add_argument('--group_n', type=int, default=32)
    parser.add_argument('--group_k', type=int, default=32)
    parser.add_argument('--compute_type', type=str, default=None, choices=["BF16", "FP16"],
                        help="default: both")
    parser.add_argument('--needs_masking', type=lambda s: s.lower() in ('1', 'true', 'yes'), default=None,
                        help="default: both")
    parser.add_argument('--BLOCK_SIZE_M', type=int, default=64)
    parser.add_argument('--BLOCK_SIZE_N', type=int, default=128)
    parser.add_argument('--BLOCK_SIZE_K', type=int, default=0, help="default: group_k")
    parser.add_argument('--GROUP_SIZE_M', type=int, default=32)
    parser.add_argument('--num_warps', type=int, default=4,
                        help="baseline launch config; ignored as a candidate "
                             "anchor when --tune searches the full space")
    parser.add_argument('--num_stages', type=int, default=3,
                        help="baseline launch config; see --num_warps")
    parser.add_argument('--tune', action='store_true',
                        help="search num_warps {4,8} x num_stages {2,3,4,5} and keep the "
                             "fastest; tile sizes stay fixed and the winner is dumped "
                             "under the same kernel name")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    block_size_k = args.BLOCK_SIZE_K or args.group_k

    compute_types = [args.compute_type] if args.compute_type else ["BF16", "FP16"]
    maskings = [args.needs_masking] if args.needs_masking is not None else [False, True]

    for compute_type in compute_types:
        for needs_masking in maskings:
            generate_kernel_variant(args.output_dir, args.group_n, args.group_k, compute_type,
                                     needs_masking, args.BLOCK_SIZE_M, args.BLOCK_SIZE_N, block_size_k,
                                     args.GROUP_SIZE_M, args.num_warps, args.num_stages, args.tune)


if __name__ == "__main__":
    main()
