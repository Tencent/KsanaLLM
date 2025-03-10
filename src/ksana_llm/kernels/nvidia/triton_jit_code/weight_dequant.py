# Copyright 2025 Tencent Inc. All rights reserved.
# Copyright (c) 2023 DeepSeek
#
# ==============================================================================
#
# Adapted from
# [DeepSeek-V3 Project] https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/kernel.py#L84
#
# ==============================================================================

import os
import torch

os.environ["PATH"] = "/usr/local/nvidia/lib64:" + os.environ["PATH"]

from typing import Any, Dict, List, Optional, Tuple, Union

import triton
import triton.language as tl

@triton.jit
def weight_dequant_kernel(x_ptr, s_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """
    Dequantizes weights using the provided scaling factors and stores the result.

    Args:
        x_ptr (tl.pointer): Pointer to the quantized weights.
        s_ptr (tl.pointer): Pointer to the scaling factors.
        y_ptr (tl.pointer): Pointer to the output buffer for dequantized weights.
        M (int): Number of rows in the weight matrix.
        N (int): Number of columns in the weight matrix.
        BLOCK_SIZE (tl.constexpr): Size of the block for tiling.

    Returns:
        None
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    n = tl.cdiv(N, BLOCK_SIZE)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    s = tl.load(s_ptr + pid_m * n + pid_n)
    y = x * s
    # TODO(winminkong): 潜在风险点,输出从 fp32 转为 fp16
    # y = y.to(tl.float16)
    tl.store(y_ptr + offs, y, mask=mask)

def weight_dequant(x: torch.Tensor, s: torch.Tensor, block_size: int = 128):
    M, N = x.size()
    y = torch.empty_like(x, dtype=torch.float16).cuda().fill_(2)
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE']), triton.cdiv(N, meta['BLOCK_SIZE']))
    print(M, N)
    kernel = weight_dequant_kernel[grid](
        x,
        s,
        y,
        M,
        N,
        BLOCK_SIZE=block_size
    )
    return y, kernel


if __name__ == "__main__":
    torch.manual_seed(0)
    #data = torch.empty([1280, 2560], device='cuda', dtype=torch.float8_e4m3fn)
    #scale = torch.rand([10, 20], device='cuda', dtype=torch.float)
    data = torch.load("/work/data/B.pt").cuda()
    print(data.reshape(-1)[:128])
    scale = torch.load("/work/data/ScaleB.pt").cuda()
    output_triton, kernel = weight_dequant(data, scale)

    print(output_triton.reshape(-1)[:128])
    kernel_name = "weight_dequant"

    with open(f"triton_{kernel_name}_kernel.cubin", "wb") as _f:
        _f.write(kernel.asm['cubin'])
    with open(f"triton_{kernel_name}_kernel.ptx", "w") as _f:
        SHM_SIZE = 0
        try:
            SHM_SIZE = kernel.metadata["shared"]
        except TypeError:
            SHM_SIZE = kernel.metadata.shared
        KERNEL_NAME = "default"
        try:
            KERNEL_NAME = kernel.metadata["name"]
        except TypeError:
            KERNEL_NAME = kernel.metadata.name
        print("//shared_memory:", SHM_SIZE, end=", ", file=_f)
        print("kernel_name:", KERNEL_NAME, file=_f)
        print(kernel.asm['ptx'], file=_f)
        print(kernel.metadata.shared)
    exit(0)
