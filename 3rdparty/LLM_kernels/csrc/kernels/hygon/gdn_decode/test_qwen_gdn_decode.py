"""Numerical checks for the Qwen3.6 TP1 and TP2 decode specializations."""

import pytest
import torch

from qwen_gdn_decode import qwen_gdn_decode_kernel


K, V = 128, 128
BK, BV = 128, 32


def reference(a_log, a, dt_bias, q, k, v, b, state, scale, h, hv):
    qf = q.float()
    kf = k.float()
    qf *= torch.rsqrt(qf.square().sum(-1, keepdim=True) + 1.0e-6)
    kf *= torch.rsqrt(kf.square().sum(-1, keepdim=True) + 1.0e-6)
    qf = qf.repeat_interleave(hv // h, dim=1)
    kf = kf.repeat_interleave(hv // h, dim=1)
    gate = -torch.exp(a_log)[None] * torch.nn.functional.softplus(
        a.float() + dt_bias[None]
    )
    state *= torch.exp(gate)[..., None, None]
    predicted = torch.einsum("nhvk,nhk->nhv", state, kf)
    delta = (v.float() - predicted) * torch.sigmoid(b.float())[..., None]
    state += delta[..., None] * kf[..., None, :]
    return torch.einsum("nhvk,nhk->nhv", state, qf) * scale


@pytest.mark.parametrize("h,hv", [(8, 16), (16, 32)])
@pytest.mark.parametrize("batch", [1, 16])
def test_noncompact_state_stride_and_repeated_decode(h, hv, batch):
    torch.manual_seed(1234 + h + batch)
    device = "cuda"
    dense_state_size = hv * V * K
    slot_padding = 193
    slot_stride = dense_state_size + slot_padding
    slot_count = batch + 5
    state_indices = torch.randperm(slot_count, device=device, dtype=torch.int32)[:batch]
    state_storage = torch.randn(
        slot_count * slot_stride, device=device, dtype=torch.float32
    ) * 0.01
    reference_storage = state_storage.clone()
    a_log = torch.randn(hv, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(hv, device=device, dtype=torch.float32) * 0.1
    scale = K**-0.5

    for _ in range(3):
        q = torch.randn(batch, h, K, device=device, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn(batch, hv, V, device=device, dtype=torch.bfloat16)
        a = torch.randn(batch, hv, device=device, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        output = torch.empty_like(v)

        expected = torch.empty(batch, hv, V, device=device, dtype=torch.float32)
        for n, slot in enumerate(state_indices.cpu().tolist()):
            begin = slot * slot_stride
            ref_state = reference_storage[begin : begin + dense_state_size].view(
                1, hv, V, K
            )
            expected[n] = reference(
                a_log, a[n : n + 1], dt_bias, q[n : n + 1], k[n : n + 1],
                v[n : n + 1], b[n : n + 1], ref_state, scale, h, hv
            )[0]

        grid = (1, 4, batch * hv)
        compiled = qwen_gdn_decode_kernel[grid](
            a_log, a, dt_bias, 1.0, 20.0, q, k, v, b, output,
            state_storage, state_indices, scale, h * K, h * K, hv * V, hv,
            slot_stride, H=h, HV=hv, K=K, V=V, BK=BK, BV=BV,
            num_warps=1, num_stages=1,
        )
        state_arg = qwen_gdn_decode_kernel.arg_names.index("state")
        assert all(name != "tt.pointer_range" for name, _ in compiled.src.attrs.get((state_arg,), ()))
        torch.cuda.synchronize()
        torch.testing.assert_close(output.float(), expected, atol=1.6e-2, rtol=1.6e-2)

    for slot in state_indices.cpu().tolist():
        begin = slot * slot_stride
        torch.testing.assert_close(
            state_storage[begin : begin + dense_state_size],
            reference_storage[begin : begin + dense_state_size],
            atol=5.0e-6,
            rtol=5.0e-5,
        )
