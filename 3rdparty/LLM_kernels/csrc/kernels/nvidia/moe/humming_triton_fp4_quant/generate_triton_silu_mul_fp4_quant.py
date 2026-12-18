#!/usr/bin/env python3
"""
Generate Triton cubin/json/ptx for fused SiluAndMul + FP4 (MXFP4) quantization
kernels (GEMM2 input variant).

This kernel fuses three operations into one:
  1. SiluAndMul: y = silu(gate) * up   (input: [M, inter*2] BF16, gate+up
     concatenated; gate = x[:, :inter], up = x[:, inter:])
  2. FP4 Quant:   y_q = e2m1(y)        (output: [M, inter/2] uint8, packed
     2 values per byte, even element in the low nibble)
  3. E8M0 scale:  per-32-element power-of-two scales written in humming's
     m_major "mx-pack" layout: (ceil(inter/128), (M+3)//4*4) uint32 words,
     where word [gw, r] holds the 4 consecutive K-group scales of row r.

Saves one kernel launch and one HBM round-trip compared to separate kernels.

Based on the KsanaLLM-authored FP8 fused kernel
(humming_triton_fp8_quant/generate_triton_silu_mul_quant.py), which already
handles SWIGLU_LIMIT clamping and the EP row-skip layout; the FP4 port keeps
that structure and changes the quant core to the humming 0.1.13 MXFP4 math
(per-32 absmax/6 -> E8M0 ceil-to-pow2 scale -> cvt.rn.satfinite.e2m1x2.f32
value round, the same helpers as generate_triton_fp4_quant.py).

Interface ruling (Task 9): the EP variant keeps its topk_ids skip machinery at
the kernel level (`topk_ids_ptr` + `has_topk_ids` runtime args, rows with
topk_ids < 0 are skipped), but the C++ wrapper signature
(InvokeHummingFusedSiluAndMulFp4QuantEp) does not carry a topk_ids operand, so
the wrapper launches it with has_topk_ids=0 and a null pointer, which disables
the skip: EP garbage rows (GEMM1 skipped them) are still quantized, but
cvt.rn.satfinite clamps them to valid e2m1 codes and both their packed values
and their per-row scale words are dead downstream.  The runtime-arg slots stay
so a future wrapper overload can enable the skip without regenerating cubins.

Usage:
    python generate_triton_silu_mul_fp4_quant.py --n 512 --output_dir /path/to/triton_kernels
"""

import argparse
import os
import sys

import torch
import triton
import triton.language as tl

# Allow import from parent moe/ directory (for common.py)
_current_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _parent_dir)

from common import dump_kernel, performance_kernel  # noqa: E402


@triton.jit
def _calc_scale(tensor, dtype):
    # float4e2m1 branch of humming 0.1.13 ops/input.py calc_scale.
    if dtype == "float4e2m1":
        absmax = tl.maximum(tl.max(tl.abs(tensor)), 1e-30)
        scale_x = absmax / 6
    else:
        tl.static_assert(False, "unsupported dtype: " + dtype)
    return scale_x


@triton.jit
def _finalize_scale_e8m0(scale):
    # float8e8m0 branch of humming 0.1.13 ops/input.py finalize_scale with
    # gs == 1.0 (no global scale): round the fp32 scale UP to the next power
    # of two with the mantissa-carry bit trick (exact powers of two stay), and
    # keep the exponent byte as the E8M0 payload to store.
    s_uint = scale.to(tl.uint32, bitcast=True)
    s_uint = (s_uint + 0x007FFFFF) & 0x7F800000
    scale = s_uint.to(tl.float32, bitcast=True)
    s_store = (s_uint >> 23).to(tl.uint8)
    return scale, s_store


@triton.jit
def _quant_tensor_x2(tensor1, tensor2, dtype):
    # float4e2m1 branch of humming 0.1.13 ops/input.py quant_tensor_x2: pack
    # two fp32 values into one E2M1 byte.  PTX places the first conversion
    # operand in the high nibble, so tensor1 (element 2j) ends up in the low
    # nibble and tensor2 (element 2j+1) in the high nibble.  Round-to-nearest
    # even, saturate to +-6.
    if dtype == "float4e2m1":
        tensor = tl.inline_asm_elementwise(
            asm="""{
            .reg .b8 t;
            cvt.rn.satfinite.e2m1x2.f32 t, $2, $1;
            cvt.u16.u8 $0, t;
            }""",
            constraints="=h,f,f",
            args=[tensor1, tensor2],
            dtype=tl.int16,
            is_pure=True,
            pack=1,
        )
        tensor = tensor.to(tl.uint8)
    else:
        tl.static_assert(False, "unsupported dtype: " + dtype)
    return tensor


@triton.jit
def _silu_and_mul_fp4_quant_kernel(
    x_ptr,
    xq_ptr,
    scale_ptr,
    stride_x,
    num_blocks,
    is_dynamic: tl.constexpr,
    N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
    dtype: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    block_id = tl.program_id(0).to(tl.int64)

    row_num_blocks = N // GROUP_SIZE
    # m_major scale row stride: pad M up to a multiple of 4 (0.1.13
    # quant_input: m_rows_stride = (m_rows + 3) // 4 * 4).
    m_rows = num_blocks // row_num_blocks
    m_rows_stride = (m_rows + 3) // 4 * 4

    for g in tl.static_range(GROUPS_PER_BLOCK):
        group_id = block_id * GROUPS_PER_BLOCK + g
        in_range = group_id < num_blocks
        row_id = group_id // row_num_blocks
        col_block_id = group_id % row_num_blocks

        # Input offset: each row has stride_x = inter*2 elements (gate+up
        # concatenated).  The up half of the row starts at N (= inter_size).
        offset = row_id * stride_x + col_block_id * GROUP_SIZE
        # mx_pack byte offset into the (ceil(num_groups/4), m_rows_stride)
        # uint32 buffer: 4 K-groups share a word, M is contiguous within a
        # word-row (0.1.13 _quant_tensor_kernel MX_PACK branch).
        scale_off = (col_block_id // 4) * (m_rows_stride * 4) + row_id * 4 + (col_block_id % 4)

        # 4-bit packed path: one lane per byte pair.
        cols = tl.arange(0, BLOCK // 2)
        mask = (cols < GROUP_SIZE // 2) & in_range
        cols1 = cols * 2
        cols2 = cols * 2 + 1

        # Load gate and up halves (element pairs).
        a1 = tl.load(x_ptr + offset + cols1, mask=mask, other=0.0).to(tl.float32)
        a2 = tl.load(x_ptr + offset + cols2, mask=mask, other=0.0).to(tl.float32)
        b1 = tl.load(x_ptr + offset + N + cols1, mask=mask, other=0.0).to(tl.float32)
        b2 = tl.load(x_ptr + offset + N + cols2, mask=mask, other=0.0).to(tl.float32)

        # Apply swiglu limit (same policy as the FP8 fused kernel).
        a1 = tl.minimum(a1, SWIGLU_LIMIT)
        a2 = tl.minimum(a2, SWIGLU_LIMIT)
        b1 = tl.minimum(tl.maximum(b1, -SWIGLU_LIMIT), SWIGLU_LIMIT)
        b2 = tl.minimum(tl.maximum(b2, -SWIGLU_LIMIT), SWIGLU_LIMIT)

        # SiLU(a) * b per element pair.
        y1 = a1 / (1.0 + tl.exp(-a1)) * b1
        y2 = a2 / (1.0 + tl.exp(-a2)) * b2

        # Per-32-group dynamic quantization to FP4 E2M1 + E8M0 scale.
        if is_dynamic:
            scale_x = tl.maximum(_calc_scale(y1, dtype), _calc_scale(y2, dtype))
            scale, s_store = _finalize_scale_e8m0(scale_x)
        else:
            scale = tl.load(scale_ptr + col_block_id, mask=in_range)
        inv_scale = 1 / scale
        y_q = _quant_tensor_x2(y1 * inv_scale, y2 * inv_scale, dtype)
        tl.store(xq_ptr + group_id * GROUP_SIZE // 2 + cols, y_q, mask=mask)

        if is_dynamic:
            tl.store(scale_ptr + scale_off, s_store, mask=in_range)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _silu_and_mul_fp4_quant_ep_kernel(
    topk_ids_ptr,
    x_ptr,
    xq_ptr,
    scale_ptr,
    stride_x,
    num_blocks,
    has_topk_ids,
    is_dynamic: tl.constexpr,
    N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
    dtype: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    # EP variant: same math as _silu_and_mul_fp4_quant_kernel with an optional
    # per-row skip driven by topk_ids (< 0 marks a non-local / invalid row).
    # has_topk_ids == 0 disables the skip entirely (the topk load is masked
    # off, so a null topk_ids_ptr is never dereferenced); this is how the C++
    # wrapper launches it under the frozen no-topk_ids interface.
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    block_id = tl.program_id(0).to(tl.int64)

    row_num_blocks = N // GROUP_SIZE
    m_rows = num_blocks // row_num_blocks
    m_rows_stride = (m_rows + 3) // 4 * 4

    for g in tl.static_range(GROUPS_PER_BLOCK):
        group_id = block_id * GROUPS_PER_BLOCK + g
        in_range = group_id < num_blocks
        row_id = group_id // row_num_blocks
        col_block_id = group_id % row_num_blocks

        # Scalar load of the row's expert id; masked off when the skip is
        # disabled (other=0 keeps the row treated as valid).
        topk_id = tl.load(topk_ids_ptr + row_id, mask=in_range & (has_topk_ids != 0), other=0)
        row_valid = topk_id >= 0

        offset = row_id * stride_x + col_block_id * GROUP_SIZE
        scale_off = (col_block_id // 4) * (m_rows_stride * 4) + row_id * 4 + (col_block_id % 4)

        cols = tl.arange(0, BLOCK // 2)
        mask = (cols < GROUP_SIZE // 2) & in_range & row_valid
        cols1 = cols * 2
        cols2 = cols * 2 + 1

        a1 = tl.load(x_ptr + offset + cols1, mask=mask, other=0.0).to(tl.float32)
        a2 = tl.load(x_ptr + offset + cols2, mask=mask, other=0.0).to(tl.float32)
        b1 = tl.load(x_ptr + offset + N + cols1, mask=mask, other=0.0).to(tl.float32)
        b2 = tl.load(x_ptr + offset + N + cols2, mask=mask, other=0.0).to(tl.float32)

        a1 = tl.minimum(a1, SWIGLU_LIMIT)
        a2 = tl.minimum(a2, SWIGLU_LIMIT)
        b1 = tl.minimum(tl.maximum(b1, -SWIGLU_LIMIT), SWIGLU_LIMIT)
        b2 = tl.minimum(tl.maximum(b2, -SWIGLU_LIMIT), SWIGLU_LIMIT)

        y1 = a1 / (1.0 + tl.exp(-a1)) * b1
        y2 = a2 / (1.0 + tl.exp(-a2)) * b2

        if is_dynamic:
            scale_x = tl.maximum(_calc_scale(y1, dtype), _calc_scale(y2, dtype))
            scale, s_store = _finalize_scale_e8m0(scale_x)
        else:
            scale = tl.load(scale_ptr + col_block_id, mask=in_range)
        inv_scale = 1 / scale
        y_q = _quant_tensor_x2(y1 * inv_scale, y2 * inv_scale, dtype)
        tl.store(xq_ptr + group_id * GROUP_SIZE // 2 + cols, y_q, mask=mask)

        if is_dynamic:
            tl.store(scale_ptr + scale_off, s_store, mask=in_range & row_valid)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _alloc_fp4_outputs(x: torch.Tensor, num_tokens: int, inter_size: int, group_size: int):
    m_rows_stride = (num_tokens + 3) // 4 * 4
    num_groups = inter_size // group_size
    outputs = torch.empty((num_tokens, inter_size // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty(((num_groups + 3) // 4, m_rows_stride), dtype=torch.int32, device=x.device)
    return outputs, scales


def generate_silu_mul_fp4_quant_kernel(
    x: torch.Tensor,
    inter_size: int,
    swiglu_limit: float = 10.0,
) -> tuple:
    """Wrapper that calls _silu_and_mul_fp4_quant_kernel and returns (output, scales, kernel)."""
    assert x.is_cuda
    assert x.size(-1) == inter_size * 2, f"Input last dim {x.size(-1)} != inter_size*2 {inter_size*2}"

    inputs = x.view(-1, x.size(-1))
    num_tokens = inputs.size(0)
    group_size = 32
    assert inter_size % group_size == 0

    num_blocks = num_tokens * (inter_size // group_size)
    outputs, scales = _alloc_fp4_outputs(inputs, num_tokens, inter_size, group_size)

    BLOCK = triton.next_power_of_2(group_size)
    groups_per_block = 1
    if group_size <= 256 and num_blocks >= 131072:
        groups_per_block = min(1024 // group_size, num_blocks)
    grid_blocks = (num_blocks + groups_per_block - 1) // groups_per_block

    effective_block = BLOCK // 2
    num_warps = min(max(effective_block // 256, 1), 8)
    num_stages = 1

    kernel = _silu_and_mul_fp4_quant_kernel[(grid_blocks,)](
        inputs,
        outputs,
        scales.view(torch.uint8),  # mx_pack: the kernel indexes the packed buffer by BYTE offsets
        inputs.stride(0),
        num_blocks,
        True,
        inter_size,
        group_size,
        BLOCK,
        groups_per_block,
        "float4e2m1",
        swiglu_limit,
        USE_PDL=True,
        launch_pdl=True,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return outputs, scales, kernel


def generate_silu_mul_fp4_quant_ep_kernel(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    inter_size: int,
    swiglu_limit: float = 10.0,
    has_topk_ids: int = 1,
) -> tuple:
    """Wrapper that calls _silu_and_mul_fp4_quant_ep_kernel and returns (output, scales, kernel)."""
    assert x.is_cuda
    assert x.size(-1) == inter_size * 2, f"Input last dim {x.size(-1)} != inter_size*2 {inter_size*2}"
    assert topk_ids.dtype == torch.int32 and topk_ids.is_cuda

    inputs = x.view(-1, x.size(-1))
    num_tokens = inputs.size(0)
    group_size = 32
    assert inter_size % group_size == 0

    num_blocks = num_tokens * (inter_size // group_size)
    outputs, scales = _alloc_fp4_outputs(inputs, num_tokens, inter_size, group_size)

    BLOCK = triton.next_power_of_2(group_size)
    groups_per_block = 1
    if group_size <= 256 and num_blocks >= 131072:
        groups_per_block = min(1024 // group_size, num_blocks)
    grid_blocks = (num_blocks + groups_per_block - 1) // groups_per_block

    effective_block = BLOCK // 2
    num_warps = min(max(effective_block // 256, 1), 8)
    num_stages = 1

    kernel = _silu_and_mul_fp4_quant_ep_kernel[(grid_blocks,)](
        topk_ids,
        inputs,
        outputs,
        scales.view(torch.uint8),  # mx_pack: the kernel indexes the packed buffer by BYTE offsets
        inputs.stride(0),
        num_blocks,
        has_topk_ids,
        True,
        inter_size,
        group_size,
        BLOCK,
        groups_per_block,
        "float4e2m1",
        swiglu_limit,
        USE_PDL=True,
        launch_pdl=True,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return outputs, scales, kernel


def generate_kernel_variant(n: int, output_dir: str) -> None:
    """Compile fused SiluAndMul+FP4 quant kernels (base + EP) for one N and dump artifacts.

    Shared by the CLI entry point (main) and the batch creator script so the
    Triton/torch runtime is imported only once per process.
    """
    assert n % 128 == 0, f"N must be divisible by 128, got {n}"
    os.makedirs(output_dir, exist_ok=True)

    # Compile with a large token count so Triton does not bake num_blocks == 1
    # (it would constant-fold `in_range = group_id < num_blocks`).  4096 rows
    # matches the entry generator and covers realistic expanded token counts.
    max_tokens = 4096
    x = torch.randn(max_tokens, n * 2, dtype=torch.bfloat16, device="cuda")

    def fn():
        out, scale, k = generate_silu_mul_fp4_quant_kernel(x, n, swiglu_limit=10.0)
        return (out, k)

    compiled_kernel, kernel_time_us, _ = performance_kernel(fn)

    out, scale, _ = generate_silu_mul_fp4_quant_kernel(x, n, swiglu_limit=10.0)

    num_groups = n // 32
    m_rows_stride = (max_tokens + 3) // 4 * 4
    assert out.shape == (max_tokens, n // 2), f"Output shape {out.shape} != {(max_tokens, n // 2)}"
    assert out.dtype == torch.uint8
    assert scale.shape == ((num_groups + 3) // 4, m_rows_stride)
    assert scale.numel() * 4 == max_tokens * num_groups

    kernel_name = f"_silu_and_mul_fp4_quant_kernel_N_{n}"

    BLOCK = triton.next_power_of_2(32)
    num_warps = min(max((BLOCK // 2) // 256, 1), 8)
    num_stages = 1

    default_config = {
        "config": {
            "num_warps": num_warps,
            "num_stages": num_stages, "launch_pdl": True,
        }
    }

    dump_kernel(compiled_kernel, output_dir, kernel_name, default_config)
    print(f"Generated {kernel_name}.{{cubin,json,ptx}} in {output_dir} (kernel_time={kernel_time_us:.1f} us)")

    # EP variant: compiled with the topk_ids skip DISABLED (has_topk_ids=0).
    # has_topk_ids must not be 1 at compile time or Triton would specialize it
    # to a constexpr true and fold the null-pointer guard away, breaking the
    # C++ launcher (which always passes has_topk_ids=0 / nullptr today).
    topk_ids = torch.zeros(max_tokens, dtype=torch.int32, device="cuda")

    def fn_ep():
        out, scale, k = generate_silu_mul_fp4_quant_ep_kernel(x, topk_ids, n, swiglu_limit=10.0,
                                                              has_topk_ids=0)
        return (out, k)

    compiled_kernel_ep, kernel_time_ep, _ = performance_kernel(fn_ep)

    out_ep, scale_ep, _ = generate_silu_mul_fp4_quant_ep_kernel(x, topk_ids, n, swiglu_limit=10.0,
                                                                has_topk_ids=0)

    assert out_ep.shape == (max_tokens, n // 2), f"EP output shape {out_ep.shape} != {(max_tokens, n // 2)}"
    assert out_ep.dtype == torch.uint8
    assert scale_ep.shape == ((num_groups + 3) // 4, m_rows_stride)

    kernel_name_ep = f"_silu_and_mul_fp4_quant_ep_kernel_N_{n}"

    dump_kernel(compiled_kernel_ep, output_dir, kernel_name_ep, default_config)
    print(f"Generated {kernel_name_ep}.{{cubin,json,ptx}} in {output_dir} (kernel_time={kernel_time_ep:.1f} us)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate fused SiluAndMul+FP4 quant Triton kernel artifacts")
    parser.add_argument("--n", type=int, required=True,
                        help="Inter size (output dimension after SiluAndMul)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for .cubin, .json, .ptx files")
    args = parser.parse_args()

    generate_kernel_variant(n=args.n, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
