# Copyright 2026 Tencent Inc.  All rights reserved.
# pylint: disable=invalid-name
# Tensor symbols and constexpr dimensions follow Triton kernel notation.
#
# Decode-only AOT specialization adapted from AITER's
# fused_sigmoid_gating_delta_rule_update_kernel. The layout extension is
# state_slot_stride: KsanaLLM stores all local GDN layers in one request block,
# so adjacent request slots are not separated by a dense [HV, V, K] tensor.

import argparse
import json
import os

import torch
import triton
import triton.language as tl


KERNEL_SYMBOL = "qwen_gdn_decode_kernel"
DEFAULT_SPECS = ((8, 16), (16, 32))


def artifact_stem(h: int, hv: int) -> str:
    return (
        f"qwen_gdn_decode_bf16_H_{h}_HV_{hv}_K_128_V_128_"
        "BK_128_BV_32_SSM_FP32"
    )


# Avoid 32-bit state addressing inferred from the small AOT example.
@triton.jit(do_not_specialize=["state"])
def qwen_gdn_decode_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    state,
    state_indices,
    scale,
    stride_q,
    stride_k,
    stride_v,
    stride_b,
    state_slot_stride,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """One-token sigmoid-gated delta-rule update with in-place FP32 state."""
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_state = mask_k[:, None] & mask_v[None, :]

    p_q = q + i_n * stride_q + i_h * K + o_k
    p_k = k + i_n * stride_k + i_h * K + o_k
    p_v = v + i_n * stride_v + i_hv * V + o_v
    p_a = a + i_n * stride_b + i_hv
    p_b = b + i_n * stride_b + i_hv

    state_idx = tl.load(state_indices + i_n).to(tl.int64)
    p_state = (
        state
        + state_idx * state_slot_stride
        + i_hv * K * V
        + o_v[None, :] * K
        + o_k[:, None]
    )
    hidden = tl.load(p_state, mask=mask_state, other=0.0).to(tl.float32)

    decay = tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    gate_input = tl.load(p_a).to(tl.float32) + tl.load(dt_bias + i_hv).to(tl.float32)
    scaled_gate = softplus_beta * gate_input
    softplus_gate = tl.where(
        scaled_gate <= softplus_threshold,
        tl.log(1.0 + tl.exp(scaled_gate)) / softplus_beta,
        gate_input,
    )
    hidden *= tl.exp(-decay * softplus_gate)

    key = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
    key *= tl.rsqrt(tl.sum(key * key) + 1.0e-6)
    value = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
    value -= tl.sum(hidden * key[:, None], axis=0)
    value *= tl.sigmoid(tl.load(p_b).to(tl.float32))
    hidden += key[:, None] * value[None, :]
    tl.store(p_state, hidden, mask=mask_state)

    query = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
    query *= tl.rsqrt(tl.sum(query * query) + 1.0e-6)
    result = tl.sum(hidden * (query * scale)[:, None], axis=0)
    p_o = o + (i_n * HV + i_hv) * V + o_v
    tl.store(p_o, result, mask=mask_v)


def compile_kernel(output_dir: str, expected_arch: str, h: int, hv: int) -> None:
    if h <= 0 or hv <= 0 or hv % h != 0:
        raise ValueError(f"invalid GDN head geometry H={h}, HV={hv}")
    key_dim, value_dim = 128, 128
    block_k, block_v = 128, 32
    device = "cuda"

    a_log = torch.zeros(hv, dtype=torch.float32, device=device)
    dt_bias = torch.zeros(hv, dtype=torch.float32, device=device)
    a = torch.zeros(1, hv, dtype=torch.bfloat16, device=device)
    b = torch.zeros_like(a)
    q = torch.zeros(1, h, key_dim, dtype=torch.bfloat16, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros(1, hv, value_dim, dtype=torch.bfloat16, device=device)
    output = torch.empty_like(v)
    state = torch.zeros(1, hv, value_dim, key_dim, dtype=torch.float32, device=device)
    state_indices = torch.zeros(1, dtype=torch.int32, device=device)

    grid = (1, triton.cdiv(value_dim, block_v), hv)
    compiled = qwen_gdn_decode_kernel[grid](
        a_log,
        a,
        dt_bias,
        1.0,
        20.0,
        q,
        k,
        v,
        b,
        output,
        state,
        state_indices,
        key_dim**-0.5,
        h * key_dim,
        h * key_dim,
        hv * value_dim,
        hv,
        hv * value_dim * key_dim,
        H=h,
        HV=hv,
        K=key_dim,
        V=value_dim,
        BK=block_k,
        BV=block_v,
        num_warps=1,
        num_stages=1,
    )
    torch.cuda.synchronize()

    target = triton.runtime.driver.active.get_current_target()
    actual_arch = str(target.arch)
    if expected_arch and actual_arch != expected_arch:
        raise RuntimeError(
            f"Triton compiled Qwen GDN decode for {actual_arch}, expected {expected_arch}"
        )

    hsaco = compiled.asm.get("hsaco")
    if hsaco is None:
        raise RuntimeError("Triton HIP backend did not produce an HSACO artifact")

    os.makedirs(output_dir, exist_ok=True)
    stem = artifact_stem(h, hv)
    with open(os.path.join(output_dir, stem + ".hsaco"), "wb") as handle:
        handle.write(hsaco)
    metadata = {
        "abi_version": 1,
        "arch": actual_arch,
        "symbol": KERNEL_SYMBOL,
        "shared_memory": int(compiled.metadata.shared),
        "num_warps": int(compiled.metadata.num_warps),
        "warp_size": int(target.warp_size),
        "triton_version": triton.__version__,
        "implicit_scratch_args": 2,
    }
    with open(os.path.join(output_dir, stem + ".json"), "w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--arch", default="gfx936")
    parser.add_argument("--h", type=int)
    parser.add_argument("--hv", type=int)
    args = parser.parse_args()
    if (args.h is None) != (args.hv is None):
        parser.error("--h and --hv must be provided together")
    specs = DEFAULT_SPECS if args.h is None else ((args.h, args.hv),)
    for h, hv in specs:
        compile_kernel(args.output_dir, args.arch, h, hv)


if __name__ == "__main__":
    main()
