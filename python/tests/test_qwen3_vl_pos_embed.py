# Copyright 2026 Tencent Inc. All rights reserved.
#
# ==============================================================================
"""Numeric parity test for the Qwen3-VL fused Triton position-embedding kernel.

The kernel behind KSANA_VIT_OPT_POS_EMBED_FUSED=1 replaces the torch bilinear
interpolation, so it must return the same tensor in the same spatial-merge
order.  This test loads `modeling.py` in isolation (a private module name) so
the env switch and the Triton availability flag do not leak into other test
modules, and skips when torch/CUDA/triton are not available.
"""

import importlib.util
import os
import sys
import unittest

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

torch = pytest.importorskip("torch")

_MODELING_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), os.pardir, "ksana_plugin", "qwen3_vl", "modeling.py"
    )
)


def _load_modeling_with_triton():
    """Import modeling.py with the fused switch on, without touching global state."""
    key = "KSANA_VIT_OPT_POS_EMBED_FUSED"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        spec = importlib.util.spec_from_file_location(
            "qwen3_vl_modeling_pos_embed_under_test", _MODELING_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


try:
    _MODELING = _load_modeling_with_triton()
    _SKIP_REASON = None
except Exception as exc:  # pylint: disable=broad-except  # pragma: no cover - depends on local deps
    _MODELING = None
    _SKIP_REASON = f"qwen3_vl modeling.py is not importable here: {exc}"


def _torch_pos_embed_interpolate(weight, t, h, w, side, merge_size):
    """Same algorithm as the torch branch of fast_pos_embed_interpolate."""
    device = weight.device
    dtype = weight.dtype
    hidden_dim = weight.shape[1]

    h_idxs = torch.linspace(0, side - 1, h, dtype=torch.float32, device=device)
    w_idxs = torch.linspace(0, side - 1, w, dtype=torch.float32, device=device)
    h_floor = h_idxs.to(torch.long)
    w_floor = w_idxs.to(torch.long)
    h_ceil = torch.clamp(h_floor + 1, max=side - 1)
    w_ceil = torch.clamp(w_floor + 1, max=side - 1)
    dh = h_idxs - h_floor
    dw = w_idxs - w_floor

    dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
    h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
    h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

    w11 = dh_grid * dw_grid
    w10 = dh_grid - w11
    w01 = dw_grid - w11
    w00 = 1 - dh_grid - w01

    h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
    w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
    indices = (h_grid * side + w_grid).reshape(4, -1)
    weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1).to(dtype)

    combined = (weight[indices] * weights).sum(dim=0)
    combined = combined.reshape(
        h // merge_size, merge_size, w // merge_size, merge_size, hidden_dim
    )
    combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
    return combined.expand(t, -1, -1).reshape(-1, hidden_dim)


@unittest.skipUnless(
    torch.cuda.is_available() and _MODELING is not None and _MODELING._HAS_TRITON,
    _SKIP_REASON or "needs CUDA + triton",
)
class Qwen3VLTritonPosEmbedTest(unittest.TestCase):
    def _check(self, dtype):
        device = torch.device("cuda:0")
        torch.manual_seed(0)
        side = 4
        merge_size = 2
        hidden_dim = 16
        weight = torch.randn(side * side, hidden_dim, device=device, dtype=dtype)

        # Includes t > 1 and non-square spatial shapes.
        for t, h, w in ((1, 4, 4), (2, 4, 8), (1, 8, 4)):
            got = _MODELING._triton_pos_embed_interpolate(
                weight, t, h, w, side, merge_size, dtype
            )
            expected = _torch_pos_embed_interpolate(weight, t, h, w, side, merge_size)
            self.assertEqual(got.shape, expected.shape)
            # The kernel multiplies in the output dtype exactly like the torch
            # branch, so only summation order may differ.
            self.assertTrue(
                torch.allclose(got.float(), expected.float(), atol=2e-2, rtol=2e-2),
                f"max abs diff {(got.float() - expected.float()).abs().max().item()}",
            )

    def test_fp16_matches_torch(self):
        self._check(torch.float16)

    def test_bf16_matches_torch(self):
        self._check(torch.bfloat16)
