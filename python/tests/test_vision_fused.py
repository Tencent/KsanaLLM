# Copyright 2026 Tencent Inc. All rights reserved.
"""检查昆仑视觉融合归一化、门控顺序和 CPU 路径。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ksana_encoder.model import load_model_module  # noqa: E402


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_vision_fused_norm_and_swiglu(device):
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('需要设备')
    module = load_model_module(Path(__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41', 'modeling')
    torch.manual_seed(17)
    norm = module.RMSNorm(1024).to(device=device)
    norm.weight.data.uniform_(.5, 1.5)
    if device == 'cuda':
        norm = norm.bfloat16()
    hidden = torch.randn(13, 1024, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        before = hidden.clone()
        actual = norm(hidden)
        reference = (hidden.float() * torch.rsqrt(hidden.float().square().mean(-1, keepdim=True) + norm.eps)
                     * norm.weight.float()).bfloat16()
        torch.testing.assert_close(actual, reference, atol=.03, rtol=.03)
        assert torch.equal(hidden, before)
        mlp = module.MLP(1024, 2816).to(device=device, dtype=torch.bfloat16)
        gate, projected = mlp.w1(hidden).chunk(2, -1)
        expected = mlp.w2(torch.nn.functional.silu(gate) * projected)
        output = mlp(hidden)
        assert torch.isfinite(output).all()
        relative_l2 = (output.float() - expected.float()).norm() / expected.float().norm()
        assert relative_l2 < .015
