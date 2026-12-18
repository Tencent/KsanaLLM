# coding=utf-8
# Copyright 2025-2026 The Moonshot AI Team, DeepSeek-AI, and HuggingFace Inc. team.
# All rights reserved.
# Copyright 2026 Tencent Inc.  All rights reserved.
#
# The MoonViT3d vision tower below is derived from the reference implementation
# shipped with the Kimi-K2.5 checkpoint (``modeling_kimi_k25.py``). Those parts
# are licensed under the MIT License, reproduced here as required:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# pylint: disable=broad-except,invalid-name
"""Self-contained MoonViT3d vision tower for Kimi-K2.5.

Derived from the checkpoint's ``modeling_kimi_k25.py``, with three deliberate
differences:

* No ``transformers``: the config comes from ``config.json`` and the modules are
  plain ``torch.nn.Module``. The checkpoint file imports the whole DeepSeek-V3
  implementation at module scope (1808 lines) only for its language model, so
  importing it for the vision tower is both wasteful and fragile.
* No ``torch.compile`` on the 2D position-embedding interpolation: Inductor
  cannot build it with the Triton release this deployment ships.
* Attention backends are dispatched locally, so ``flash_attention_2`` and
  ``flash_attention_3`` are selected here instead of through a table owned by
  the checkpoint module.

权重和 buffer 名称保持与参考实现一致，生产 FlashAttention 路径在数值容差内对拍。
eager 路径修正了参考实现的布尔 mask 加法，保证合批图片之间相互隔离；
对应测试比较合批与各图片独立计算的结果。
"""

import math
import os
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Attention backends
# ---------------------------------------------------------------------------
# ``flash_attention_3`` is the multimodal kernel used by SGLang for this model.
# It is provided by ``sgl_kernel`` (or the standalone ``flash_attn_3`` package)
# when the platform ships one; otherwise the tower runs on ``flash_attention_2``.
# Set KLLM_DISABLE_SGL_ATTN=1 to force FA2 (A/B testing or kernel regression).
_vit_fa3_varlen = None
_VIT_FA3_PROVIDER = None


def _discover_fa3():
    """Return ``(varlen_func, provider_name)`` for the FA3 kernel, or ``(None, None)``."""
    if os.environ.get("KLLM_DISABLE_SGL_ATTN", "0") == "1":
        print("[I] MoonViT FA3 disabled via KLLM_DISABLE_SGL_ATTN=1.")
        return None, None
    try:
        from sgl_kernel.flash_attn import flash_attn_varlen_func as varlen
        from sgl_kernel.flash_attn import is_fa3_supported
    except ImportError:
        varlen = None
    if varlen is not None:
        try:
            # is_fa3_supported() queries the device and raises without a visible GPU.
            if torch.cuda.is_available() and is_fa3_supported():
                return varlen, "sgl_kernel"
        except Exception as exc:  # pragma: no cover - platform dependent
            print(f"[W] sgl_kernel FA3 probe failed: {exc!r}")
    try:
        from flash_attn_interface import flash_attn_varlen_func as varlen
        return varlen, "flash_attn_3"
    except ImportError:
        return None, None


_vit_fa3_varlen, _VIT_FA3_PROVIDER = _discover_fa3()

try:
    from flash_attn import flash_attn_varlen_func as _fa2_varlen
except ImportError:  # pragma: no cover - flash_attn is a hard requirement in production
    _fa2_varlen = None


def has_fa3() -> bool:
    """Whether a FlashAttention-3 varlen kernel was found."""
    return _vit_fa3_varlen is not None


def fa3_provider():
    """Name of the package that supplied the FA3 kernel ("sgl_kernel" / "flash_attn_3")."""
    return _VIT_FA3_PROVIDER


def flash_attention(q, k, v, q_cu_seqlens=None, k_cu_seqlens=None,
                    max_seqlen_q=None, max_seqlen_k=None, deterministic=False):
    """Multi-head attention through the platform's FlashAttention-2 varlen kernel."""
    if _fa2_varlen is None:
        raise RuntimeError(
            "MoonViT flash_attention_2 requested but the flash_attn package is missing.")
    attn_out = _fa2_varlen(
        q,
        k,
        v,
        q_cu_seqlens,
        k_cu_seqlens,
        max_seqlen_q,
        max_seqlen_k,
        causal=False,
        deterministic=deterministic,
    )
    if isinstance(attn_out, tuple):
        attn_out = attn_out[0]
    return attn_out.flatten(start_dim=-2)


def fa3_multihead_attention(q, k, v, q_cu_seqlens=None, k_cu_seqlens=None,
                            max_seqlen_q=None, max_seqlen_k=None, deterministic=False):
    """Drop-in FA3 replacement for :func:`flash_attention`.

    Same contract: q/k/v are packed ``(tot_seqlens, num_heads, head_dim)`` and the
    result is ``(tot_seqlens, num_heads * head_dim)``. ``deterministic`` only
    affects the backward pass, so it is ignored for inference.
    """
    attn_out = _vit_fa3_varlen(
        q,
        k,
        v,
        cu_seqlens_q=q_cu_seqlens,
        cu_seqlens_k=k_cu_seqlens,
        # The kernel requires Python ints; the encoder passes a 0-dim tensor to
        # avoid a per-layer device sync, so convert once per forward.
        max_seqlen_q=int(max_seqlen_q),
        max_seqlen_k=int(max_seqlen_k),
        causal=False,
    )
    if isinstance(attn_out, tuple):
        attn_out = attn_out[0]
    return attn_out.flatten(start_dim=-2)


def eager_attention(q, k, v, q_cu_seqlens=None, k_cu_seqlens=None, **kwargs):
    """用于测试和 CPU 调试；累计长度定义的各序列只关注其对应的 key 序列。"""
    seq_length = q.shape[0]
    attention_mask = torch.zeros([1, seq_length, k.shape[0]],
                                 device=q.device,
                                 dtype=torch.bool)
    if len(q_cu_seqlens) != len(k_cu_seqlens):
        raise ValueError("Query and key cumulative lengths must describe the same number of sequences.")
    for i in range(1, len(q_cu_seqlens)):
        attention_mask[
            ...,
            q_cu_seqlens[i - 1]:q_cu_seqlens[i],
            k_cu_seqlens[i - 1]:k_cu_seqlens[i],
        ] = True
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)

    attn_weight = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    attn_weight.masked_fill_(~attention_mask, float("-inf"))
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32).to(q.dtype)

    attn_output = attn_weight @ v
    attn_output = attn_output.transpose(0, 1)
    return attn_output.reshape(seq_length, -1)


ATTENTION_FUNCTIONS = {
    "flash_attention_2": flash_attention,
    "flash_attention_3": fa3_multihead_attention,
    "eager": eager_attention,
}


# ---------------------------------------------------------------------------
# RoPE / position embedding helpers
# ---------------------------------------------------------------------------
def get_rope_shape(org, interpolation_mode, shape):
    """Interpolate a 2D position-embedding table to ``shape``.

    The reference implementation wraps this in ``torch.compile(dynamic=True)``;
    Inductor cannot build that single ``interpolate`` with the Triton release
    this deployment ships, and eager produces the same values.
    """
    return (F.interpolate(
        org.permute((2, 0, 1)).unsqueeze(0),
        size=shape,
        mode=interpolation_mode,
    ).squeeze(0).permute((1, 2, 0)).flatten(end_dim=1))


def _apply_rope_input_validation(x, freqs_cis):
    assert x.ndim == freqs_cis.ndim + 1, (x.shape, freqs_cis.shape)
    assert x.shape[:-2] == freqs_cis.shape[:-1], (x.shape, freqs_cis.shape)
    assert x.shape[-1] == 2 * freqs_cis.shape[-1], (x.shape, freqs_cis.shape)
    assert freqs_cis.dtype == torch.complex64, freqs_cis.dtype


def apply_rope(xq: torch.Tensor, xk: torch.Tensor,
               freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate q/k by the precomputed 2D RoPE frequencies.

    Args:
        xq, xk: ``(..., num_heads, head_dim)``.
        freqs_cis: ``(..., head_dim/2)`` complex64 cis(freqs) per grid position.
    """
    _apply_rope_input_validation(xq, freqs_cis)
    _apply_rope_input_validation(xk, freqs_cis)

    freqs_cis = freqs_cis.unsqueeze(-2)  # ..., 1, head_dim/2
    xq_ = torch.view_as_complex(xq.float().view(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().view(*xq.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """Sinusoidal embedding for ``pos`` (``(M,)``) -> ``(M, embed_dim)``."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)
    return np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)


def get_1d_sincos_pos_embed(embed_dim, t_size, cls_token=False):
    """``(t_size, embed_dim)`` (or ``1 + t_size`` with a zero cls token)."""
    grid_t = np.arange(t_size, dtype=np.float32)
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid_t)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


# ---------------------------------------------------------------------------
# Vision tower
# ---------------------------------------------------------------------------
class Learnable2DInterpPosEmbDivided_fixed(nn.Module):
    """Learnable 2D table (bicubically interpolated per image) + sincos time emb."""

    def __init__(self, height: int, width: int, num_frames: int, dim: int,
                 interpolation_mode: str = 'bicubic') -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.dim = dim
        self.interpolation_mode = interpolation_mode
        self.weight = nn.Parameter(torch.empty(height, width, dim))
        self.register_buffer('time_weight',
                             torch.from_numpy(
                                 get_1d_sincos_pos_embed(self.dim, self.num_frames)
                             ).float().unsqueeze(1),
                             persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight)

    def forward(self, x: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        pos_embs = []
        for t, h, w in grid_thws.tolist():
            assert t <= self.num_frames, f't:{t} > self.num_frames:{self.num_frames}'
            if (h, w) == self.weight.shape[:-1]:
                pos_emb_2d = self.weight.flatten(end_dim=1)
            else:
                pos_emb_2d = get_rope_shape(
                    self.weight,
                    interpolation_mode=self.interpolation_mode,
                    shape=(h, w),
                )

            if t == 1:
                pos_emb_3d = pos_emb_2d
            else:
                pos_emb_3d = pos_emb_2d.unsqueeze(0).repeat(t, 1, 1) + self.time_weight[0:t]

            pos_embs.append(pos_emb_3d.reshape(-1, pos_emb_3d.shape[-1]))

        return x + torch.cat(pos_embs)


class MoonVision3dPatchEmbed(nn.Module):
    """Conv2d patch projection followed by the 3D position embedding."""

    def __init__(self,
                 out_dim: int,
                 in_dim: int = 3,
                 patch_size: int | tuple[int, int] = (14, 14),
                 pos_emb_height: int = 14,
                 pos_emb_width: int = 14,
                 pos_emb_time: int = 4,
                 pos_emb_type: str = 'divided_fixed'):
        super().__init__()
        assert isinstance(patch_size, int | Sequence), f'Invalid patch_size type: {type(patch_size)}'
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        assert len(patch_size) == 2, f'Expected patch_size to be a tuple of 2, got {patch_size}'
        self.patch_size = patch_size

        self.proj = nn.Conv2d(in_dim, out_dim, kernel_size=patch_size, stride=patch_size)

        if pos_emb_type == 'divided_fixed':
            self.pos_emb = Learnable2DInterpPosEmbDivided_fixed(
                height=pos_emb_height,
                width=pos_emb_width,
                num_frames=pos_emb_time,
                dim=out_dim)
        else:
            raise NotImplementedError(f'Not support pos_emb_type: {pos_emb_type}')

    def forward(self, x: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        """x: ``(L, Channels)`` pixel patches; grid_thws: ``(N, 3)`` (t, h, w)."""
        x = self.proj(x).view(x.size(0), -1)
        return self.pos_emb(x, grid_thws)


class Rope2DPosEmbRepeated(nn.Module):
    """2D rotary position embedding with multi-resolution support.

    Precomputes ``cis`` on the ``max_height x max_width`` grid once, then gathers
    the per-media slices before every forward.
    """

    def __init__(self, dim: int, max_height: int, max_width: int, theta_base=10000):
        super().__init__()
        self.dim = dim
        assert self.dim % 4 == 0, 'dim must be divisible by 4'
        self.max_height = max_height
        self.max_width = max_width
        self.theta_base = theta_base

    def extra_repr(self):
        return (f'dim={self.dim}, max_height={self.max_height}, '
                f'max_width={self.max_width}, theta_base={self.theta_base}')

    def _precompute_freqs_cis(self, device: torch.device) -> torch.Tensor:
        """``(max_height, max_width, dim//2)`` complex64 cis table.

        height axis: ``ret[h, w, 2*i]   = cis(h * theta_base**(-4*i/dim))``
        width axis:  ``ret[h, w, 2*i+1] = cis(w * theta_base**(-4*i/dim))``
        with ``i in [0, dim//4)``.
        """
        N = self.max_height * self.max_width
        flat_pos = torch.arange(0, N).float().to(device)
        x_pos = flat_pos % self.max_width
        y_pos = flat_pos // self.max_width
        dim_range = torch.arange(0, self.dim, 4)[:(self.dim // 4)].float().to(device)
        freqs = 1.0 / (self.theta_base**(dim_range / self.dim))
        x_freqs = torch.outer(x_pos, freqs).float()  # N, C/4
        y_freqs = torch.outer(y_pos, freqs).float()  # N, C/4
        x_cis = torch.polar(torch.ones_like(x_freqs), x_freqs)  # N, C/4
        y_cis = torch.polar(torch.ones_like(y_freqs), y_freqs)  # N, C/4
        freqs_cis = torch.cat([x_cis.unsqueeze(dim=-1), y_cis.unsqueeze(dim=-1)], dim=-1)
        return freqs_cis.reshape(self.max_height, self.max_width, -1)

    def get_freqs_cis(self, grid_thws: torch.Tensor, device: torch.device) -> torch.Tensor:
        """``(sum(t * h * w), dim//2)`` freqs for the packed batch."""
        if not hasattr(self, 'freqs_cis'):
            self.register_buffer('freqs_cis',
                                 self._precompute_freqs_cis(device),
                                 persistent=False)

        shapes = grid_thws.tolist()
        assert all(1 <= h <= self.max_height and 1 <= w <= self.max_width
                   for t, h, w in shapes), (shapes, self.max_height, self.max_width)
        return torch.cat(
            [
                self.freqs_cis[:h, :w].reshape(-1, self.dim // 2).repeat(t, 1)
                for t, h, w in shapes
            ],
            dim=0,
        )


class MLP2(nn.Module):
    """Two-layer MLP with a configurable activation: ``dims = [in, hidden, out]``."""

    def __init__(self, dims: list[int], activation, bias=True):
        super().__init__()
        assert len(dims) == 3
        self.fc0 = nn.Linear(dims[0], dims[1], bias=bias)
        self.fc1 = nn.Linear(dims[1], dims[2], bias=bias)
        self.activation = activation
        for m in [self.fc0, self.fc1]:
            nn.init.trunc_normal_(m.weight, std=math.sqrt(2 / m.in_features))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(self.activation(self.fc0(x)))


class MoonViTEncoderLayer(nn.Module):
    """Pre-norm transformer block with packed varlen attention."""

    def __init__(self,
                 num_heads: int,
                 hidden_dim: int,
                 mlp_dim: int,
                 *,
                 attn_implementation: str = 'flash_attention_2',
                 activation=F.gelu,
                 attn_bias: bool = False,
                 use_deterministic_attn: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.hidden_size_per_attention_head = self.hidden_dim // self.num_heads
        self.attn_implementation = attn_implementation
        self.use_deterministic_attn = use_deterministic_attn

        self.norm0 = nn.LayerNorm(hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP2([hidden_dim, mlp_dim, hidden_dim], activation)
        self.wqkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=attn_bias)
        self.wo = nn.Linear(hidden_dim, hidden_dim, bias=attn_bias)

    def attention_qkvpacked(self, x: torch.Tensor, cu_seqlens: torch.Tensor,
                            max_seqlen, rope_freqs_cis: torch.Tensor | None = None):
        xqkv = self.wqkv(x)
        qkv_shape = xqkv.size()[:-1] + (
            3,
            self.num_heads,
            self.hidden_size_per_attention_head,
        )
        # xqkv: (tot_seqlens, 3, nheads, headdim)
        xqkv = xqkv.view(*qkv_shape)
        xq, xk, xv = torch.unbind(xqkv, dim=-3)

        xq, xk = apply_rope(xq, xk, rope_freqs_cis)

        attn_func = ATTENTION_FUNCTIONS[self.attn_implementation]
        attn_out = attn_func(xq,
                             xk,
                             xv,
                             q_cu_seqlens=cu_seqlens,
                             k_cu_seqlens=cu_seqlens,
                             max_seqlen_k=max_seqlen,
                             max_seqlen_q=max_seqlen,
                             deterministic=self.use_deterministic_attn)
        return self.wo(attn_out)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
                max_seqlen, rope_freqs_cis: torch.Tensor | None = None):
        residual = hidden_states
        hidden_states = self.norm0(hidden_states)
        hidden_states = self.attention_qkvpacked(hidden_states, cu_seqlens,
                                                 max_seqlen, rope_freqs_cis)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class MoonViT3dEncoder(nn.Module):
    """Stack of :class:`MoonViTEncoderLayer` sharing one 2D RoPE table."""

    def __init__(self,
                 hidden_dim: int,
                 num_layers: int,
                 block_cfg: dict,
                 video_attn_type: str = 'spatial_temporal',
                 use_deterministic_attn: bool = False) -> None:
        super().__init__()
        assert video_attn_type == 'spatial_temporal', (
            f'video_attn_type must be "spatial_temporal", got {video_attn_type}')
        self.video_attn_type = video_attn_type
        self.use_deterministic_attn = use_deterministic_attn
        self.rope_2d = Rope2DPosEmbRepeated(
            block_cfg['hidden_dim'] // block_cfg['num_heads'], 512, 512)
        self.blocks = nn.ModuleList([
            MoonViTEncoderLayer(
                **block_cfg,
                use_deterministic_attn=use_deterministic_attn)
            for _ in range(num_layers)
        ])
        self.final_layernorm = nn.LayerNorm(hidden_dim)

    def forward(self, hidden_states: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        rope_freqs_cis = self.rope_2d.get_freqs_cis(
            grid_thws=grid_thws, device=hidden_states.device)

        lengths = torch.cat((
            torch.zeros(1, dtype=grid_thws.dtype, device=grid_thws.device),
            grid_thws[:, 0] * grid_thws[:, 1] * grid_thws[:, 2],
        ))
        # One device sync per forward instead of one per layer.
        max_seqlen = int(lengths.max())
        cu_seqlens = lengths.to(hidden_states.device).cumsum(dim=0, dtype=torch.int32)

        for block in self.blocks:
            hidden_states = block(hidden_states, cu_seqlens, max_seqlen,
                                  rope_freqs_cis=rope_freqs_cis)

        return self.final_layernorm(hidden_states)


def tpool_patch_merger(x: torch.Tensor, grid_thws: torch.Tensor,
                       merge_kernel_size: tuple[int, int] = (2, 2)) -> list[torch.Tensor]:
    """2x2 spatial merge with temporal mean pooling (``merge_type=sd2_tpool``)."""
    d_model = x.size(-1)

    outputs = []
    pre_sum = 0
    for t, h, w in grid_thws.tolist():
        seq = x[pre_sum:pre_sum + t * h * w]
        kernel_height, kernel_width = merge_kernel_size
        new_height, new_width = h // kernel_height, w // kernel_width
        reshaped_seq = seq.view(t, new_height, kernel_height, new_width,
                                kernel_width, d_model)
        reshaped_seq = reshaped_seq.permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
        outputs.append(reshaped_seq.view(new_height * new_width,
                                         kernel_height * kernel_width, -1))
        pre_sum += t * h * w

    return outputs


class MoonViT3dModel(nn.Module):
    """MoonViT3d patch embedding + encoder + temporal/spatial merge.

    Replaces the checkpoint's ``MoonViT3dPretrainedModel``: plain ``nn.Module``,
    no ``PreTrainedModel`` plumbing, config taken from the ``vision_config``
    block of ``config.json``. Weight names are unchanged.
    """

    def __init__(self, config: "VisionTowerConfig",
                 attn_implementation: str = 'flash_attention_2'):
        super().__init__()
        if attn_implementation not in ATTENTION_FUNCTIONS:
            raise ValueError(
                f"Unsupported MoonViT attention backend {attn_implementation!r}; "
                f"expected one of {sorted(ATTENTION_FUNCTIONS)}")
        if attn_implementation == 'flash_attention_3' and _vit_fa3_varlen is None:
            raise RuntimeError(
                "MoonViT flash_attention_3 requested but no FA3 kernel is available "
                "(install sgl_kernel or flash_attn_3, and unset KLLM_DISABLE_SGL_ATTN).")

        self.merge_kernel_size = config.merge_kernel_size
        self.patch_size = config.patch_size
        self.merge_type = config.merge_type

        self.patch_embed = MoonVision3dPatchEmbed(
            out_dim=config.hidden_size,
            patch_size=config.patch_size,
            pos_emb_height=config.init_pos_emb_height,
            pos_emb_width=config.init_pos_emb_width,
            pos_emb_time=config.init_pos_emb_time,
            pos_emb_type=config.pos_emb_type,
        )

        self.encoder = MoonViT3dEncoder(
            hidden_dim=config.hidden_size,
            num_layers=config.num_hidden_layers,
            block_cfg={
                'num_heads': config.num_attention_heads,
                'hidden_dim': config.hidden_size,
                'mlp_dim': config.intermediate_size,
                'activation': nn.GELU(approximate='tanh'),
                'attn_bias': True,
                'attn_implementation': attn_implementation,
            },
            video_attn_type=config.video_attn_type,
        )

    def forward(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        """pixel_values: ``(L, C)`` patches; grid_thws: ``(N, 3)`` (t, h, w).

        Returns per-media ``(new_h * new_w, kernel_h * kernel_w, hidden)`` tensors
        after the sd2_tpool merge, in ``grid_thws`` order.
        """
        assert grid_thws.ndim == 2, f'grid_thws should be 2D, got {grid_thws.ndim}'
        assert grid_thws.size(1) == 3, f'No support for thw: {grid_thws}'
        hidden_states = self.patch_embed(pixel_values, grid_thws)
        hidden_states = self.encoder(hidden_states, grid_thws)
        if self.merge_type == 'sd2_tpool':
            return tpool_patch_merger(hidden_states, grid_thws,
                                      merge_kernel_size=self.merge_kernel_size)
        raise NotImplementedError(f'Not support {self.merge_type}')


class PatchMergerMLP(nn.Module):
    """Projector: LayerNorm + Linear(4C -> 4C) + GELU + Linear(4C -> text_hidden)."""

    def __init__(self, config: "ProjectorConfig"):
        super().__init__()
        eps = config.projector_ln_eps
        self.hidden_size = config.mm_hidden_size * (
            config.merge_kernel_size[0] * config.merge_kernel_size[1])
        self.pre_norm = nn.LayerNorm(config.mm_hidden_size, eps=eps)
        self.proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, config.hidden_size),
        )

    def forward(self, x, *args, **kwargs):
        if isinstance(x, (list, tuple)):
            return [self.proj(self.pre_norm(item).view(item.shape[0], -1)) for item in x]
        # B, N, N_k, C = x.shape
        B = x.shape[0]
        return self.proj(self.pre_norm(x).view(B, -1, self.hidden_size))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
class VisionTowerConfig:
    """Vision fields of ``config.json["vision_config"]``, under MoonViT's names."""

    def __init__(self, raw: dict):
        missing = [k for k in _REQUIRED_VISION_KEYS if k not in raw]
        if missing:
            raise KeyError(f"vision_config is missing {missing}")
        self.patch_size = raw['patch_size']
        self.init_pos_emb_height = raw['init_pos_emb_height']
        self.init_pos_emb_width = raw['init_pos_emb_width']
        self.init_pos_emb_time = raw['init_pos_emb_time']
        self.pos_emb_type = raw['pos_emb_type']
        self.num_attention_heads = raw['vt_num_attention_heads']
        self.num_hidden_layers = raw['vt_num_hidden_layers']
        self.hidden_size = raw['vt_hidden_size']
        self.intermediate_size = raw['vt_intermediate_size']
        self.merge_kernel_size = raw['merge_kernel_size']
        self.video_attn_type = raw['video_attn_type']
        self.merge_type = raw['merge_type']


class ProjectorConfig:
    """Projector fields, under the names ``PatchMergerMLP`` reads."""

    def __init__(self, raw: dict):
        self.mm_projector_type = raw.get('mm_projector_type')
        self.mm_hidden_size = raw['mm_hidden_size']
        self.hidden_size = raw['text_hidden_size']
        self.merge_kernel_size = raw['merge_kernel_size']
        self.projector_hidden_act = raw.get('projector_hidden_act')
        self.projector_ln_eps = raw['projector_ln_eps']


_REQUIRED_VISION_KEYS = (
    'patch_size', 'init_pos_emb_height', 'init_pos_emb_width', 'init_pos_emb_time',
    'pos_emb_type', 'vt_num_attention_heads', 'vt_num_hidden_layers', 'vt_hidden_size',
    'vt_intermediate_size', 'merge_kernel_size', 'video_attn_type', 'merge_type',
)
