# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Copyright 2026 Tencent Inc. All rights reserved.
# pylint: disable=invalid-name
# Tensor symbols and constexpr dimensions follow Triton kernel notation.
#
# Adapted from AITER's fused_sigmoid_gating_delta_rule_update_kernel.
# See LICENSE.MIT in this directory and the repository's Apache-2.0 LICENSE.
# Keep the recurrence unchanged; state strides remain runtime arguments for
# Ksana's per-request state pool and speculative state versions.

import argparse
import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl


KERNEL_SYMBOL = "qwen_gdn_verify_kernel"
DEFAULT_SPECS = ((8, 16), (16, 32))
COMPILER_OPTIONS = dict(num_warps=1, num_stages=1)
RUNTIME_ARGUMENTS = {
    "A_log": "*fp32", "a": "*bf16", "b": "*bf16", "dt_bias": "*fp32",
    "beta": "fp32", "threshold": "fp32",
    "q": "*bf16", "k": "*bf16", "v": "*bf16", "o": "*bf16",
    "h0": "*fp32", "ht": "*fp32", "cu_seqlens": "*i32",
    "ssm_state_indices": "*i32", "num_accepted_tokens": "*i32",
    "scale": "fp32", "N": "i64", "T": "i64",
    "stride_init_state_token": "i32", "stride_final_state_token": "i32",
    "stride_indices_seq": "i32",
}


def artifact_stem(h: int, hv: int) -> str:
    return f"qwen_gdn_verify_bf16_H_{h}_HV_{hv}_K_128_V_128_BK_128_BV_32_SSM_FP32"


# Only Q/K/V/output/state and state strides have the alignment guaranteed by
# the C++ launch contract. Request counts and state-version counts stay dynamic.
@triton.jit(
    do_not_specialize=["N", "T", "stride_indices_seq"],
    do_not_specialize_on_alignment=[
        "A_log", "a", "b", "dt_bias", "cu_seqlens", "ssm_state_indices", "num_accepted_tokens",
    ],
)
def qwen_gdn_verify_kernel(
    A_log,
    a,
    b,
    dt_bias,
    beta,
    threshold,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,
    T: tl.int64,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.int32,
    stride_final_state_token: tl.int32,
    stride_indices_seq: tl.int32,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v

    p_A_log = A_log + i_hv
    if not IS_KDA:
        p_a = a + bos * HV + i_hv
        p_dt_bias = dt_bias + i_hv
    else:
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k

    p_b = b + bos * HV + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_A_log = tl.exp(tl.load(p_A_log).to(tl.float32))
    if not IS_KDA:
        b_dt_bias = tl.load(p_dt_bias).to(tl.float32)

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
                if accepted <= 0:
                    return
                i_t = accepted - 1
            else:
                i_t = 0
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(
                tl.int64
            )
            if state_idx < 0:
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * V * K
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        if not IS_KDA:
            x = tl.load(p_a).to(tl.float32) + b_dt_bias
        else:
            x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
        softplus_x = tl.where(
            beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
        )
        b_g = -b_A_log * softplus_x
        b_beta = tl.sigmoid(b_b)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale
        if not IS_KDA:
            b_h *= tl.exp(b_g)
        else:
            b_h *= tl.exp(b_g[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            final_state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            if final_state_idx >= 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        p_b += HV
        p_a += HV


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_compiled_kernel(compiled) -> dict:
    runtime = {name: dtype for name, dtype in compiled.src.signature.items() if dtype != "constexpr"}
    if list(runtime.items()) != list(RUNTIME_ARGUMENTS.items()):
        raise RuntimeError(f"GDN verify arguments do not match the C++ launch ABI: {runtime}")
    if any(name == "tt.pointer_range" for attrs in compiled.src.attrs.values() for name, _ in attrs):
        raise RuntimeError("GDN verify must not specialize pointer ranges to the generation tensors")
    if compiled.metadata.name != KERNEL_SYMBOL:
        raise RuntimeError("Unexpected GDN verify entry-point symbol")
    if (getattr(compiled.metadata, "global_scratch_size", 0) or
            getattr(compiled.metadata, "profile_scratch_size", 0)):
        raise RuntimeError("GDN verify C++ ABI does not allocate Triton scratch buffers")
    return runtime


def compile_kernel(output_dir: Path, expected_arch: str, h: int, hv: int) -> None:
    if (h, hv) not in DEFAULT_SPECS:
        raise ValueError(f"Unsupported GDN verify geometry H={h}, HV={hv}")
    if expected_arch != "gfx936":
        raise ValueError(f"Unsupported GDN verify architecture: {expected_arch}")
    target = triton.runtime.driver.active.get_current_target()
    if str(target.arch) != expected_arch:
        raise RuntimeError(f"Triton GDN verify target {target.arch}, expected {expected_arch}")

    # Packed requests with multiple state versions exercise the serving ABI.
    requests, query_length, versions = 2, 2, 4
    tokens = requests * query_length
    key_dim, value_dim = 128, 128
    a_log = torch.zeros(hv, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros_like(a_log)
    a = torch.zeros(tokens, hv, dtype=torch.bfloat16, device="cuda")
    b = torch.zeros_like(a)
    q = torch.zeros(tokens, h, key_dim, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros_like(q)
    v = torch.zeros(tokens, hv, value_dim, dtype=torch.bfloat16, device="cuda")
    output = torch.empty_like(v)
    state = torch.zeros(requests * versions, hv, value_dim, key_dim, dtype=torch.float32, device="cuda")
    offsets = torch.arange(requests + 1, dtype=torch.int32, device="cuda") * query_length
    indices = torch.arange(requests * versions, dtype=torch.int32, device="cuda").reshape(requests, versions)
    accepted = torch.ones(requests, dtype=torch.int32, device="cuda")
    constants = dict(B=1, H=h, HV=hv, K=key_dim, V=value_dim, BK=128, BV=32,
                     stride_indices_tok=1, USE_INITIAL_STATE=True, INPLACE_FINAL_STATE=True,
                     USE_QK_L2NORM_IN_KERNEL=True, IS_VARLEN=True,
                     IS_CONTINUOUS_BATCHING=True, IS_SPEC_DECODING=True, IS_KDA=False)
    # Tensor wrappers retain the dtype/address without inferring a 32-bit pointer
    # range from these small examples. Serving state pools can exceed that range.
    pointers = [triton.reinterpret(tensor, tensor.dtype) for tensor in
                (a_log, a, b, dt_bias, q, k, v, output, state, state, offsets, indices, accepted)]
    compiled = qwen_gdn_verify_kernel[(1, 4, requests * hv)](
        *pointers[:4], 1.0, 20.0, *pointers[4:],
        key_dim**-0.5, requests, tokens,
        stride_init_state_token=state.stride(0), stride_final_state_token=state.stride(0),
        stride_indices_seq=versions, **constants, **COMPILER_OPTIONS,
    )
    torch.cuda.synchronize()
    runtime = validate_compiled_kernel(compiled)
    binary = compiled.asm.get("hsaco")
    if binary is None:
        raise RuntimeError("Triton HIP backend did not produce a GDN verify HSACO artifact")
    metadata = {
        "abi_version": 1, "arch": str(target.arch), "symbol": KERNEL_SYMBOL,
        "shared_memory": int(compiled.metadata.shared),
        "num_warps": int(compiled.metadata.num_warps), "warp_size": int(target.warp_size),
        "triton_version": triton.__version__, "implicit_scratch_args": 2,
        "source_sha256": file_digest(Path(__file__)),
        "hsaco_sha256": hashlib.sha256(binary).hexdigest(),
        "runtime_arguments": runtime, "constants": constants,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_stem(h, hv)
    (output_dir / f"{stem}.hsaco").write_bytes(binary)
    (output_dir / f"{stem}.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--arch", default="gfx936")
    args = parser.parse_args()
    for h, hv in DEFAULT_SPECS:
        compile_kernel(args.output_dir, args.arch, h, hv)


if __name__ == "__main__":
    main()
