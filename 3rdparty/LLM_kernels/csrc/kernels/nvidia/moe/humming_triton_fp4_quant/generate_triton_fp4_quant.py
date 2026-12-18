#!/usr/bin/env python3
"""
Generate Triton cubin/json/ptx for humming's FP4 (MXFP4) activation quantization
kernel (entry variant, GEMM1 input).

Usage:
    python generate_triton_fp4_quant.py --n 7168 --output_dir /path/to/triton_kernels

Quantizes BF16 activations to packed FP4 E2M1 (2 values per uint8 byte, even
element in the low nibble) with E8M0 per-32-element power-of-two scales stored
in humming's m_major "mx-pack" layout -- the scale-factor layout consumed by
the humming MXMMA GEMM on sm120a:

  * packed values:  [M, K/2] uint8
  * scale factors:  (ceil(K/128), (M+3)//4*4) uint32 words, where word [gw, r]
    holds the 4 consecutive K-group (32 elements each) scales of row r as
    exponent-only E8M0 bytes (byte b = group 4*gw+b).

Self-contained activation ABI:
  * Both architecture builds use the repository-required Triton 3.7.1.
    These SM120 kernels compile in the GDC protocol for PDL.
  * its `_quant_tensor_kernel` also gained new runtime args (M_ROWS,
    global_scale_ptr) and constexprs (M_MAJOR, SCALE_DTYPE, HAS_GLOBAL_SCALE,
    MX_PACK, USE_PDL) that the C++ launcher ABI has to fix at generation time
    anyway.  Instead of freezing the 0.1.5 signature (as the FP8 generator
    did), this kernel keeps the 0.1.13 runtime-arg shape reduced to our launch
    config and derives M in-kernel, so only 5 positional runtime args remain:
    (x_ptr, xq_ptr, scale_ptr, stride_x, num_blocks).
  * The kernel below is the 0.1.13 `_quant_tensor_kernel` reduced to our
    launch config (dtype=float4e2m1, dynamic per-32 quant, E8M0 scales,
    m_major + mx_pack scale packing, no global scale, PDL enabled):
      - calc_scale e2m1 branch: absmax/6 (absmax floored at 1e-30)
      - finalize_scale float8e8m0 branch: bit-trick ceil to power of two
      - quant_tensor_x2 e2m1 branch: cvt.rn.satfinite.e2m1x2.f32 (the value
        grid 0,+-0.5,+-1,+-1.5,+-2,+-3,+-4,+-6 with round-to-nearest-even)
    Numerically bit-identical to 0.1.13 quant_input(dtype="float4e2m1",
    scale_dtype="float8e8m0", group_size=32, m_major_scale=True); verified
    against a torch software reference across M in {1,3,5,7,33,64,129,4096}
    and K in {256,384,512,1024,4096,7168}.
  * M_ROWS (the m_major row stride) is not a runtime arg here: it is derived
    in-kernel as (num_blocks // (N // GROUP_SIZE) + 3) // 4 * 4, which both
    avoids extending the launcher ABI and sidesteps Triton's divisibility
    specialization of an explicit M_ROWS argument.

Kernel artifact name: `_fp4_quant_tensor_kernel_N_{n}` (distinct from the FP8
`_quant_tensor_kernel` so the two artifact sets never collide in the shared
triton_kernel_files job directories).
"""

import argparse
import os
import sys

import torch
import triton
import triton.language as tl

# Allow import from parent moe/ directory (for common.py).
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
def _fp4_quant_tensor_kernel(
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
    USE_PDL: tl.constexpr = False,
):
    # humming 0.1.13 _quant_tensor_kernel reduced to the KsanaLLM launch
    # config: dynamic e2m1 quant, per-32 groups, E8M0 scales, m_major +
    # mx-pack scale layout, no global scale, with the GDC protocol.
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    block_id = tl.program_id(0).to(tl.int64)
    tl.static_assert(N % GROUP_SIZE == 0)

    row_num_blocks = N // GROUP_SIZE
    # m_major scale row stride: pad M up to a multiple of 4 (0.1.13
    # quant_input: m_rows_stride = (m_rows + 3) // 4 * 4).  M is derived from
    # the flat group count instead of being a runtime argument.
    m_rows = num_blocks // row_num_blocks
    m_rows_stride = (m_rows + 3) // 4 * 4

    for g in tl.static_range(GROUPS_PER_BLOCK):
        group_id = block_id * GROUPS_PER_BLOCK + g
        in_range = group_id < num_blocks
        row_id = group_id // row_num_blocks
        col_block_id = group_id % row_num_blocks
        offset = row_id * stride_x + col_block_id * GROUP_SIZE
        # mx_pack byte offset into the (ceil(num_groups/4), m_rows_stride)
        # uint32 buffer: 4 K-groups share a word, M is contiguous within a
        # word-row (0.1.13 _quant_tensor_kernel MX_PACK branch).
        scale_off = (col_block_id // 4) * (m_rows_stride * 4) + row_id * 4 + (col_block_id % 4)

        # 4-bit packed branch of the 0.1.13 kernel: one lane per byte pair.
        cols = tl.arange(0, BLOCK // 2)
        mask = (cols < GROUP_SIZE // 2) & in_range
        cols1 = cols * 2
        cols2 = cols * 2 + 1

        x1 = tl.load(x_ptr + (offset + cols1), mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + (offset + cols2), mask=mask, other=0.0).to(tl.float32)
        if is_dynamic:
            # calc_scale applies the 1e-30 floor to each half; the max of the
            # two floored maxima equals the floored max of both halves.
            scale_x = tl.maximum(_calc_scale(x1, dtype), _calc_scale(x2, dtype))
            scale, s_store = _finalize_scale_e8m0(scale_x)
        else:
            scale = tl.load(scale_ptr + col_block_id, mask=in_range)
        inv_scale = 1 / scale
        x_q = _quant_tensor_x2(x1 * inv_scale, x2 * inv_scale, dtype)
        tl.store(xq_ptr + group_id * GROUP_SIZE // 2 + cols, x_q, mask=mask)

        if is_dynamic:
            tl.store(scale_ptr + scale_off, s_store, mask=in_range)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def generate_quant_kernel(
    x: torch.Tensor,
    group_size: int = 32,
) -> tuple:
    """Wrapper that calls _fp4_quant_tensor_kernel directly and returns (output, scales, kernel).

    Mirrors humming.ops.input.quant_input() (0.1.13, dtype="float4e2m1",
    scale_dtype="float8e8m0", group_size=32, m_major_scale=True, dynamic
    scales) but also captures the compiled kernel handle returned by the
    JITFunction[grid](...) call, which carries .asm / .metadata.
    """
    if group_size is None or group_size == 0:
        group_size = x.size(1)

    assert x.is_cuda
    assert x.size(1) % group_size == 0
    inputs = x.view(-1, x.size(-1))

    m_rows = inputs.size(0)
    num_groups = inputs.size(1) // group_size
    num_blocks = inputs.nelement() // group_size
    m_rows_stride = (m_rows + 3) // 4 * 4
    num_groups_packed = (num_groups + 3) // 4

    # Packed E2M1 output: [M, K/2] uint8.
    outputs = torch.empty((m_rows, inputs.size(1) // 2), dtype=torch.uint8, device=x.device)
    # mx-pack m_major scales: (ceil(num_groups/4), m_rows_stride) int32 words.
    scales = torch.empty((num_groups_packed, m_rows_stride), dtype=torch.int32, device=x.device)

    BLOCK = triton.next_power_of_2(group_size)
    groups_per_block = 1
    if group_size <= 256 and num_blocks >= 131072:
        # Merge groups per program to reduce scheduling overhead (0.1.13 rule).
        groups_per_block = min(1024 // group_size, num_blocks)
    grid_blocks = (num_blocks + groups_per_block - 1) // groups_per_block

    effective_block = BLOCK // 2  # 4-bit packed path halves the vector width.
    num_warps = min(max(effective_block // 256, 1), 8)
    num_stages = 1

    kernel = _fp4_quant_tensor_kernel[(grid_blocks,)](
        inputs,
        outputs,
        scales.view(torch.uint8),  # mx_pack: the kernel indexes the packed buffer by BYTE offsets
        inputs.stride(0),
        num_blocks,
        True,                     # is_dynamic
        inputs.size(1),           # N
        group_size,               # GROUP_SIZE
        BLOCK,
        groups_per_block,
        "float4e2m1",
        USE_PDL=True,
        launch_pdl=True,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return outputs, scales, kernel


def generate_kernel_variant(n: int, output_dir: str) -> None:
    """Compile the FP4 quant kernel for one N and dump .cubin/.json/.ptx.

    Shared by the CLI entry point (main) and the batch creator script so the
    Triton/torch runtime is imported only once per process.
    """
    assert n % 128 == 0, f"N must be divisible by 128, got {n}"
    os.makedirs(output_dir, exist_ok=True)

    # Compile with a large token count so Triton does not bake num_blocks == 1
    # (it would constant-fold `in_range = group_id < num_blocks` and only block
    # 0 would do work at runtime).  4096 tokens covers realistic batch sizes.
    max_tokens = 4096
    x = torch.randn(max_tokens, n, dtype=torch.bfloat16, device="cuda")

    def fn():
        out, scale, k = generate_quant_kernel(x, group_size=32)
        return (out, k)  # performance_kernel expects (output, kernel)

    # performance_kernel triggers the JIT compile and returns the handle.
    compiled_kernel, kernel_time_us, _ = performance_kernel(fn)
    out, scale, _ = generate_quant_kernel(x, group_size=32)

    # Sanity checks (0.1.13 quant_input shapes for this config).
    assert out.shape == (max_tokens, n // 2), f"Output shape {out.shape} != {(max_tokens, n // 2)}"
    assert out.dtype == torch.uint8, f"Output dtype {out.dtype} != uint8"
    num_groups = n // 32
    m_rows_stride = (max_tokens + 3) // 4 * 4
    assert scale.shape == ((num_groups + 3) // 4, m_rows_stride), \
        f"Scale shape {scale.shape} != {((num_groups + 3) // 4, m_rows_stride)}"
    assert scale.numel() * 4 == max_tokens * num_groups, "packed scale bytes must equal M * K/32"

    kernel_name = f"_fp4_quant_tensor_kernel_N_{n}"

    # num_warps / num_stages mirror quant_input's auto-selection (packed path
    # halves the effective block, capped at 8 warps).
    BLOCK = triton.next_power_of_2(32)
    num_warps = min(max((BLOCK // 2) // 256, 1), 8)
    num_stages = 1

    default_config = {
        "config": {
            "num_warps": num_warps,
            "num_stages": num_stages,
        }
    }

    dump_kernel(compiled_kernel, output_dir, kernel_name, default_config)
    print(f"Generated {kernel_name}.{{cubin,json,ptx}} in {output_dir} (kernel_time={kernel_time_us:.1f} us)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate humming FP4 (MXFP4) quant Triton kernel artifacts")
    parser.add_argument("--n", type=int, required=True,
                        help="Hidden size (N dimension, quantized in per-32 groups)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for .cubin, .json, .ptx files")
    args = parser.parse_args()

    generate_kernel_variant(n=args.n, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
