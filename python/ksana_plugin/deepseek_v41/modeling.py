# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Torch vision tower for DeepSeek-V4.1."""

import json
import os
from functools import lru_cache
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open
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
    hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    dtype = hidden.dtype
    first_half, second_half = hidden.float().chunk(2, dim=-1)
    return torch.cat([first_half * cos - second_half * sin, second_half * cos + first_half * sin], dim=-1).to(
        dtype
    )


def _apply_rotary_pair(query, key, cos, sin, rotary=None):
    """旋转 Q/K；昆仑缓存使用二维位置表及 NeoX 半维旋转。"""
    if rotary is None:
        return _apply_rotary(query, cos, sin), _apply_rotary(key, cos, sin)
    from xflashinfer_ops._xflashinfer_rope import rotary_embedding

    # QKV 分块视图不连续，SDK 原地写入前需要独立的连续 Q/K。
    query, key = query.contiguous(), key.contiguous()
    positions, table = rotary
    rotary_embedding(positions, query, key, query.shape[-1], table, True)
    return query, key


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if _is_kunlun() and hidden.is_cuda and self.weight.dtype == hidden.dtype:
            from xflashinfer_ops._xflashinfer_norm import rmsnorm

            # 昆仑融合算子减少逐层归约和类型转换，权重保持与激活相同的 BF16 类型。
            output = torch.empty_like(hidden)
            rmsnorm(hidden, self.weight, output, self.eps)
            return output
        dtype = hidden.dtype
        normalized = hidden.float()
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


# wo、w1、w2 对应 checkpoint 权重路径，必须保持原名。
class Attention(nn.Module):
    def __init__(self, vision_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = vision_dim // num_heads
        self.wqkv = nn.Linear(
            vision_dim, 3 * vision_dim, dtype=torch.bfloat16
        )
        self.wo = nn.Linear(vision_dim, vision_dim, dtype=torch.bfloat16)  # pylint: disable=invalid-name

    def forward(
        self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary=None
    ) -> torch.Tensor:
        num_tokens = hidden.shape[0]
        query, k, value = (
            item.view(num_tokens, self.num_heads, self.head_dim)
            for item in self.wqkv(hidden).chunk(3, dim=-1)
        )
        query, k = _apply_rotary_pair(query, k, cos, sin, rotary)
        flash_attn_func = _flash_attn_func()
        if flash_attn_func is not None:
            # [N, H, D] -> [1, N, H, D]; full (non-causal) attention, same scale as SDPA.
            output = flash_attn_func(
                query.unsqueeze(0).contiguous(),
                k.unsqueeze(0).contiguous(),
                value.unsqueeze(0).contiguous(),
            )[0]
            return self.wo(output.reshape(num_tokens, -1))
        output = F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), value.transpose(0, 1).unsqueeze(0)
        ).squeeze(0)
        return self.wo(output.transpose(0, 1).reshape(num_tokens, -1))


class MLP(nn.Module):
    def __init__(self, vision_dim: int, intermediate_size: int):
        super().__init__()
        self.w1 = nn.Linear(  # pylint: disable=invalid-name
            vision_dim, 2 * intermediate_size, bias=False, dtype=torch.bfloat16
        )
        self.w2 = nn.Linear(  # pylint: disable=invalid-name
            intermediate_size, vision_dim, bias=False, dtype=torch.bfloat16
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate_up = self.w1(hidden)
        if _is_kunlun() and hidden.is_cuda:
            from xflashinfer_ops._xflashinfer_activation import swiglu

            output = torch.empty((*gate_up.shape[:-1], gate_up.shape[-1] // 2),
                                 dtype=gate_up.dtype, device=gate_up.device)
            swiglu(gate_up, output, turn=True)
            return self.w2(output)
        gate, projected = gate_up.chunk(2, dim=-1)
        return self.w2(F.silu(gate) * projected)


class Block(nn.Module):
    def __init__(self, vision_dim: int, num_heads: int, intermediate_size: int):
        super().__init__()
        self.norm1 = RMSNorm(vision_dim)
        self.attn = Attention(vision_dim, num_heads)
        self.norm2 = RMSNorm(vision_dim)
        self.mlp = MLP(vision_dim, intermediate_size)

    def forward(
        self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary=None
    ) -> torch.Tensor:
        hidden = hidden + self.attn(self.norm1(hidden), cos, sin, rotary)
        return hidden + self.mlp(self.norm2(hidden))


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
        hidden = self.patch_embed(patches)
        cos, sin = _vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta)
        cos = cos.to(device=hidden.device)
        sin = sin.to(device=hidden.device)
        for block in self.blocks:
            hidden = block(hidden, cos, sin)
        return self.norm(hidden)


class Aligner(nn.Module):
    def __init__(self, vision_dim: int, text_dim: int, downsample_ratio: int):
        super().__init__()
        self.downsample_ratio = downsample_ratio
        self.w1 = nn.Linear(  # pylint: disable=invalid-name
            vision_dim * downsample_ratio**2, text_dim, dtype=torch.bfloat16
        )
        self.w2 = nn.Linear(text_dim, text_dim, dtype=torch.bfloat16)  # pylint: disable=invalid-name

    def forward(self, hidden: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        ratio = self.downsample_ratio
        hidden = hidden.view(n_h, n_w, -1).permute(2, 0, 1)
        hidden = F.pad(hidden, (0, -n_w % ratio, 0, -n_h % ratio))
        if _unfold_enabled():
            hidden = F.unfold(hidden.unsqueeze(0), ratio, stride=ratio)
            hidden = hidden.squeeze(0).transpose(0, 1)
        else:
            # r x r non-overlapping block gather. Equivalent to
            #   F.unfold(x[None], r, stride=r)[0].T
            # but F.unfold (im2col) is not implemented on KLX/XPU, so express
            # the same (C, kh, kw)-major, row-major-block layout with
            # reshape+permute.
            channels, padded_height, padded_width = hidden.shape
            block_height, block_width = padded_height // ratio, padded_width // ratio
            hidden = (
                hidden.reshape(channels, block_height, ratio, block_width, ratio)
                .permute(1, 3, 0, 2, 4)
                .reshape(block_height * block_width, channels * ratio * ratio)
            )
        return self.w2(F.gelu(self.w1(hidden)))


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


def _checkpoint_files(model_path: str, suffix: str) -> List[str]:
    """Checkpoint files with `suffix`, skipping hidden entries.

    HuggingFace downloads leave hidden md5 sidecars next to every real shard
    (`.etag.model-00001-of-00048.safetensors`, ~38 bytes of quoted hex). They share the
    `.safetensors` suffix, so opening one as a safetensors blob makes the loader read the text
    as a header length and fail with "Error while deserializing header: header too large".
    """
    return sorted(
        name
        for name in os.listdir(model_path)
        if name.endswith(suffix) and not name.startswith(".")
    )


def _load_vision_state_dict(
    model_path: str, include_encoder: bool = True
) -> Dict[str, torch.Tensor]:
    wanted_prefixes = ("vision.", "aligner.") if include_encoder else ()
    wanted_names = {"image_start", "image_end", "image_newline"}
    state_dict = {}

    index_files = _checkpoint_files(model_path, ".index.json")
    if index_files:
        # Merge every index so sharded or split checkpoints resolve the same way.
        selected: Optional[Dict[str, str]] = {}
        for index_name in index_files:
            with open(
                os.path.join(model_path, index_name), "r", encoding="utf-8"
            ) as index_file:
                weight_map = json.load(index_file).get("weight_map", {})
            for name, filename in weight_map.items():
                if name.startswith(wanted_prefixes) or name in wanted_names:
                    selected[name] = filename
        files = sorted(set(selected.values()))
    else:
        selected = None
        files = _checkpoint_files(model_path, ".safetensors")

    if not files:
        raise RuntimeError(
            f"No checkpoint shards found in {model_path} for the DeepSeek-V4.1 vision weights"
        )

    for filename in files:
        with safe_open(
            os.path.join(model_path, filename), framework="pt", device="cpu"
        ) as checkpoint:
            for name in checkpoint.keys():
                if selected is not None and selected.get(name) != filename:
                    continue
                if name.startswith(wanted_prefixes) or name in wanted_names:
                    state_dict[name] = checkpoint.get_tensor(name)

    if not state_dict:
        raise RuntimeError(f"No DeepSeek-V4.1 vision weights found in {model_path}")

    required = set(wanted_names)
    if include_encoder:
        required.update(
            {
                "aligner.w1.weight",
                "aligner.w2.weight",
                "vision.patch_embed.proj.weight",
                "vision.norm.weight",
            }
        )
    missing = sorted(required - set(state_dict))
    if missing:
        raise RuntimeError(
            f"DeepSeek-V4.1 vision checkpoint in {model_path} is missing weights: {missing}"
        )
    return state_dict


def load_vision_encoder(config, text_hidden_size, device, state_dict):
    """构造视觉模型并加载已筛选权重，供本地插件与 Native 后端共用。"""
    import time

    from ksana_encoder.utils import describe_selected_device, emit_startup_clue

    emit_startup_clue(f'Loading vision encoder pid={os.getpid()} device={device} '
                      f'cuda_visible={os.environ.get("CUDA_VISIBLE_DEVICES", "")!r} '
                      f'xpu_visible={os.environ.get("XPU_VISIBLE_DEVICES", "")!r} '
                      f'cuda_device_order={os.environ.get("CUDA_DEVICE_ORDER", "")!r}')
    if not torch.cuda.is_available():
        raise RuntimeError('DeepSeek-V4.1 vision encoder requires CUDA')
    torch.cuda.set_device(device)
    model = DeepSeekV41VisionEncoder(config, text_hidden_size)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'DeepSeek-V4.1 vision weight mismatch: missing={missing}, unexpected={unexpected}')
    # model.to 是这次把权重拷上设备的调用。bus id 要打在它之前，卡住之后不会再有 Python 栈。
    device_text = describe_selected_device(torch)
    emit_startup_clue(f'Vision encoder copying weights pid={os.getpid()} device={device} {device_text}')
    started = time.perf_counter()
    try:
        ready = model.to(device=device).eval()
    except Exception as error:  # pylint: disable=broad-except
        reason = ' '.join(f'{type(error).__name__}: {error}'.split())
        emit_startup_clue(f'Failed to initialize vision encoder pid={os.getpid()} device={device} '
                          f'{device_text}: {reason}', error=True)
        raise
    emit_startup_clue(f'Vision encoder initialized successfully pid={os.getpid()} device={device} '
                      f'elapsed_s={time.perf_counter() - started:.3f}')
    return ready
