# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Torch vision tower for DeepSeek-V4.1."""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn


@lru_cache(maxsize=1)
def _is_kunlun() -> bool:
    """Mirrors the platform detection in utilize/env_setup:
    XPU_VISIBLE_DEVICES set, or torch_xmlir importable -> Kunlun;
    otherwise NVIDIA.
    """
    if os.environ.get("XPU_VISIBLE_DEVICES") is not None:
        return True
    try:
        from importlib.util import find_spec

        if find_spec("torch_xmlir") is not None:
            return True
    except (ImportError, ValueError):
        pass
    return False


@lru_cache(maxsize=1)
def _unfold_enabled() -> bool:
    """Whether Aligner may use F.unfold (im2col).

    F.unfold is not implemented on KLX/XPU, where the equivalent
    reshape+permute block gather must be used instead (the only option
    there).
    """
    return not _is_kunlun()


@lru_cache(maxsize=1)
def _flash_attn_func():
    """Non-materializing attention for the ViT on Kunlun, or None on NVIDIA.

    On XPU, F.scaled_dot_product_attention falls back to the math path, which
    builds the full [heads, N, N] score matrix plus softmax/where copies of it.
    For a 1512x1134 image (N = 8748 patches, 16 heads) that is ~21 GiB of
    transient memory per layer. flash_attn_func (provided by xpu_flash_attn on
    Kunlun) computes the same attention without the N x N buffer (~18 MiB peak).
    No fallback on Kunlun: a missing kernel must fail loudly, not silently drop
    the image.
    """
    if not _is_kunlun():
        return None
    from flash_attn import flash_attn_func

    return flash_attn_func


@lru_cache(maxsize=16)
def _vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float):
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    h_pos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    w_pos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = (
        torch.stack([h_pos, w_pos], dim=-1).reshape(-1, 2, 1).float()
        * inv_freq
    ).flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def _apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(
        dtype
    )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        normalized = x.float()
        normalized *= torch.rsqrt(
            normalized.square().mean(-1, keepdim=True) + self.eps
        )
        return (self.weight * normalized).to(dtype)


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, vision_dim: int):
        super().__init__()
        self.proj = nn.Linear(
            3 * patch_size**2, vision_dim, dtype=torch.bfloat16
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.proj(patches.flatten(1))


class Attention(nn.Module):
    def __init__(self, vision_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = vision_dim // num_heads
        self.wqkv = nn.Linear(
            vision_dim, 3 * vision_dim, dtype=torch.bfloat16
        )
        self.wo = nn.Linear(vision_dim, vision_dim, dtype=torch.bfloat16)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = x.shape[0]
        q, k, v = (
            item.view(num_tokens, self.num_heads, self.head_dim)
            for item in self.wqkv(x).chunk(3, dim=-1)
        )
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)
        flash_attn_func = _flash_attn_func()
        if flash_attn_func is not None:
            # [N, H, D] -> [1, N, H, D]; full (non-causal) attention, same scale as SDPA.
            output = flash_attn_func(
                q.unsqueeze(0).contiguous(),
                k.unsqueeze(0).contiguous(),
                v.unsqueeze(0).contiguous(),
            )[0]
            return self.wo(output.reshape(num_tokens, -1))
        output = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        )
        return self.wo(output.transpose(0, 1).reshape(num_tokens, -1))


class MLP(nn.Module):
    def __init__(self, vision_dim: int, intermediate_size: int):
        super().__init__()
        self.w1 = nn.Linear(
            vision_dim, 2 * intermediate_size, bias=False, dtype=torch.bfloat16
        )
        self.w2 = nn.Linear(
            intermediate_size, vision_dim, bias=False, dtype=torch.bfloat16
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, vision_dim: int, num_heads: int, intermediate_size: int):
        super().__init__()
        self.norm1 = RMSNorm(vision_dim)
        self.attn = Attention(vision_dim, num_heads)
        self.norm2 = RMSNorm(vision_dim)
        self.mlp = MLP(vision_dim, intermediate_size)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rope_dim = config.hidden_size // config.num_attention_heads // 2
        self.rope_theta = config.rope_theta
        self.patch_embed = PatchEmbed(config.patch_size, config.hidden_size)
        self.blocks = nn.ModuleList(
            [
                Block(
                    config.hidden_size,
                    config.num_attention_heads,
                    config.intermediate_size,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size)

    def forward(
        self, patches: torch.Tensor, n_h: int, n_w: int
    ) -> torch.Tensor:
        if patches.shape[0] != n_h * n_w:
            raise ValueError(
                f"Patch count {patches.shape[0]} does not match grid {n_h}x{n_w}"
            )
        x = self.patch_embed(patches)
        cos, sin = _vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta)
        cos = cos.to(device=x.device)
        sin = sin.to(device=x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class Aligner(nn.Module):
    def __init__(self, vision_dim: int, text_dim: int, downsample_ratio: int):
        super().__init__()
        self.downsample_ratio = downsample_ratio
        self.w1 = nn.Linear(
            vision_dim * downsample_ratio**2, text_dim, dtype=torch.bfloat16
        )
        self.w2 = nn.Linear(text_dim, text_dim, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        ratio = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % ratio, 0, -n_h % ratio))
        if _unfold_enabled():
            x = F.unfold(x.unsqueeze(0), ratio, stride=ratio)
            x = x.squeeze(0).transpose(0, 1)
        else:
            # r x r non-overlapping block gather. Equivalent to
            #   F.unfold(x[None], r, stride=r)[0].T
            # but F.unfold (im2col) is not implemented on KLX/XPU, so express
            # the same (C, kh, kw)-major, row-major-block layout with
            # reshape+permute.
            c, hp, wp = x.shape
            bh, bw = hp // ratio, wp // ratio
            x = (
                x.reshape(c, bh, ratio, bw, ratio)
                .permute(1, 3, 0, 2, 4)
                .reshape(bh * bw, c * ratio * ratio)
            )
        return self.w2(F.gelu(self.w1(x)))


class DeepSeekV41VisionEncoder(nn.Module):
    """Vision-only checkpoint view with names matching the official model."""

    def __init__(self, vision_config, text_hidden_size: int):
        super().__init__()
        self.vision = ViT(vision_config)
        self.aligner = Aligner(
            vision_config.hidden_size,
            text_hidden_size,
            vision_config.downsample_ratio,
        )
        self.image_start = nn.Parameter(
            torch.empty(text_hidden_size, dtype=torch.bfloat16)
        )
        self.image_end = nn.Parameter(
            torch.empty(text_hidden_size, dtype=torch.bfloat16)
        )
        self.image_newline = nn.Parameter(
            torch.empty(text_hidden_size, dtype=torch.bfloat16)
        )

    def forward(
        self, patches: torch.Tensor, n_h: int, n_w: int
    ) -> torch.Tensor:
        return self.aligner(self.vision(patches, n_h, n_w), n_h, n_w)
