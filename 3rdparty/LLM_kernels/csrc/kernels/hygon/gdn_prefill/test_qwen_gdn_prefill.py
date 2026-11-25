# Copyright 2026 Tencent Inc.  All rights reserved.

import pytest
import torch
from aiter.ops.fla import chunk_gated_delta_rule_fwd_sglang

from qwen_gdn_prefill import (
    BT,
    K,
    qwen_gdn_prefill_cumsum_kernel,
    qwen_gdn_prefill_kkt_kernel,
    qwen_gdn_prefill_output_kernel,
    qwen_gdn_prefill_prepare_kernel,
    qwen_gdn_prefill_wu_kernel,
)


def _chunks(lengths):
    rows = []
    for sequence, length in enumerate(lengths):
        rows.extend((sequence, chunk) for chunk in range((length + BT - 1) // BT))
    return rows


@pytest.mark.parametrize("h,hv", [(8, 16), (16, 32)])
@pytest.mark.parametrize("lengths", [(63,), (65,), (1, 64, 67), (15, 17, 33, 49)])
def test_qwen_gdn_prefill_pipeline(h, hv, lengths):
    torch.manual_seed(1234)
    device = "cuda"
    tokens = sum(lengths)
    rows = _chunks(lengths)
    chunks = len(rows)
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()),
                      dtype=torch.int32, device=device)
    chunk_indices = torch.tensor(rows, dtype=torch.int64, device=device)
    x = torch.randn(tokens, 2 * h * K + hv * K, device=device,
                    dtype=torch.bfloat16) * 0.1
    ba = torch.randn(tokens, 2 * hv, device=device,
                     dtype=torch.bfloat16) * 0.1
    a_log = torch.randn(hv, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn_like(a_log) * 0.1
    q = torch.empty(tokens, hv, K, device=device, dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    gate = torch.empty(tokens, hv, device=device, dtype=torch.float32)
    beta = torch.empty_like(gate)
    qwen_gdn_prefill_prepare_kernel[(tokens, hv)](
        x, ba, a_log, dt_bias, q, k, v, gate, beta,
        T=tokens, H=h, HV=hv, D=K, num_warps=1, num_stages=1)

    conv = 2 * h * K + hv * K
    q_ref = x[:, : h * K].reshape(tokens, h, K).float()
    k_ref = x[:, h * K : 2 * h * K].reshape(tokens, h, K).float()
    q_ref = (q_ref * torch.rsqrt(q_ref.square().sum(-1, keepdim=True) + 1e-6))
    k_ref = (k_ref * torch.rsqrt(k_ref.square().sum(-1, keepdim=True) + 1e-6))
    q_ref = q_ref.to(torch.bfloat16).repeat_interleave(hv // h, 1)
    k_ref = k_ref.to(torch.bfloat16).repeat_interleave(hv // h, 1)
    v_ref = x[:, 2 * h * K : conv].reshape(tokens, hv, K)
    gate_ref = -a_log.exp()[None] * torch.nn.functional.softplus(
        ba[:, hv:].float() + dt_bias[None])
    beta_ref = ba[:, :hv].float().sigmoid()
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(k, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v, v_ref, rtol=0, atol=0)
    torch.testing.assert_close(gate, gate_ref, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(beta, beta_ref, rtol=2e-5, atol=2e-6)

    gate_cumsum = torch.empty_like(gate)
    qwen_gdn_prefill_cumsum_kernel[(chunks, hv)](
        gate, gate_cumsum, cu, chunk_indices, tokens,
        H=hv, CHUNK=BT, num_warps=1, num_stages=1)
    inverse = torch.empty(tokens, hv, BT, device=device, dtype=torch.bfloat16)
    qwen_gdn_prefill_kkt_kernel[(chunks, hv)](
        k, gate_cumsum, beta, inverse, cu, chunk_indices, tokens,
        H=hv, D=K, CHUNK=BT, num_warps=1, num_stages=1)
    w = torch.empty_like(k)
    u = torch.empty_like(v)
    qwen_gdn_prefill_wu_kernel[(chunks, hv)](
        k, v, beta, inverse, gate_cumsum, w, u, cu, chunk_indices, tokens,
        H=hv, D=K, CHUNK=BT, num_warps=4, num_stages=2)

    gate_cs_ref = torch.empty_like(gate)
    inverse_ref = torch.zeros_like(inverse)
    inverse_mask = torch.zeros_like(inverse, dtype=torch.bool)
    w_ref = torch.empty_like(w)
    u_ref = torch.empty_like(u)
    for sequence, local_chunk in rows:
        bos = int(cu[sequence])
        eos = int(cu[sequence + 1])
        start = bos + local_chunk * BT
        end = min(start + BT, eos)
        gc = gate[start:end].cumsum(0)
        gate_cs_ref[start:end] = gc
        for head in range(hv):
            kc = k[start:end, head].float()
            vc = v[start:end, head].float()
            bc = beta[start:end, head]
            gh = gc[:, head]
            gram = kc @ kc.T
            lower = torch.tril(
                gram * torch.exp(gh[:, None] - gh[None, :]) * bc[:, None],
                diagonal=-1)
            identity = torch.eye(end - start, device=device)
            solved = torch.linalg.solve_triangular(identity + lower, identity,
                                                   upper=False)
            inverse_ref[start:end, head, : end - start] = solved.to(torch.bfloat16)
            inverse_mask[start:end, head, : end - start] = True
            w_ref[start:end, head] = (
                solved @ (kc * bc[:, None] * gh.exp()[:, None])).to(torch.bfloat16)
            u_ref[start:end, head] = (
                solved @ (vc * bc[:, None])).to(torch.bfloat16)
    torch.testing.assert_close(gate_cumsum, gate_cs_ref, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(inverse[inverse_mask], inverse_ref[inverse_mask],
                               rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w, w_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(u, u_ref, rtol=2e-2, atol=2e-2)

    state = torch.randn(chunks, hv, K, K, device=device,
                        dtype=torch.bfloat16) * 0.01
    output = torch.empty_like(v)
    qwen_gdn_prefill_output_kernel[(2, chunks, hv)](
        q, k, u, state, gate_cumsum, output, cu, chunk_indices,
        K ** -0.5, tokens, H=hv, D=K, CHUNK=BT, BLOCK_V=64,
        num_warps=4, num_stages=2)
    output_ref = torch.empty_like(output)
    for global_chunk, (sequence, local_chunk) in enumerate(rows):
        bos = int(cu[sequence])
        eos = int(cu[sequence + 1])
        start = bos + local_chunk * BT
        end = min(start + BT, eos)
        for head in range(hv):
            qc = q[start:end, head].float()
            kc = k[start:end, head].float()
            uc = u[start:end, head].float()
            gc = gate_cumsum[start:end, head]
            state_term = qc @ state[global_chunk, head].float().T
            scores = torch.tril((qc @ kc.T) *
                                torch.exp(gc[:, None] - gc[None, :]))
            output_ref[start:end, head] = (
                (state_term * gc.exp()[:, None] + scores @ uc) *
                (K ** -0.5)).to(torch.bfloat16)
    torch.testing.assert_close(output, output_ref, rtol=2e-2, atol=2e-2)


def test_aiter_varlen_keeps_singleton_physical_batch():
    """Multiple packed sequences must not multiply AITER's global NT axis."""
    device = "cuda"
    h = 16
    lengths = (65, 67)
    tokens = sum(lengths)
    rows = _chunks(lengths)
    chunks = len(rows)
    cu = torch.tensor([0, lengths[0], tokens], dtype=torch.int32, device=device)
    chunk_indices = torch.tensor(rows, dtype=torch.int64, device=device)
    chunk_offsets = torch.tensor([0, 2, 4], dtype=torch.int64, device=device)
    k = torch.zeros(1, tokens, h, K, dtype=torch.bfloat16, device=device)
    w = torch.zeros_like(k)
    u = torch.zeros_like(k)
    gate = torch.zeros(1, tokens, h, dtype=torch.float32, device=device)
    state = torch.zeros(len(lengths), h, K, K, dtype=torch.float32, device=device)
    state_indices = torch.arange(len(lengths), dtype=torch.int32, device=device)

    chunk_state, corrected_value = chunk_gated_delta_rule_fwd_sglang(
        k, w, u, gate, None, state, state_indices, True, BT, True,
        cu, chunk_indices, chunk_offsets, False, True)

    assert tuple(chunk_state.shape) == (1, chunks, h, K, K)
    assert tuple(corrected_value.shape) == (1, tokens, h, K)
