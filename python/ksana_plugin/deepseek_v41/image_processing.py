# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""DeepSeek-V4.1 image preprocessing compatible with the release reference."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Tuple

import numpy as np
from ksana_encoder.model import load_image_bytes
from PIL import Image, ImageOps

if TYPE_CHECKING:
    import torch

TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass
class ImageInput:
    start: int
    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    n_llm_h: int
    n_llm_w: int
    types: torch.Tensor


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(
    height: int, width: int, patch_size: int, downsample_ratio: int
) -> Tuple[int, int]:
    return math.ceil((height // patch_size) / downsample_ratio), math.ceil(
        (width // patch_size) / downsample_ratio
    )


def solve_resize_ratio(
    height: int,
    width: int,
    patch_size: int,
    downsample_ratio: int,
    max_tokens: int,
) -> Tuple[int, int]:
    aspect_ratio = height / width
    max_width = math.sqrt((max_tokens - 2) / aspect_ratio + 0.25) - 0.5
    max_height = max_width * aspect_ratio
    cell = patch_size * downsample_ratio
    if max_width < 1.0:
        return (max_tokens - 2) // 2 * cell, cell
    if max_height < 1.0:
        return cell, (max_tokens - 3) * cell
    scale = min(
        math.floor(max_width) * cell / width,
        math.floor(max_height) * cell / height,
    )
    return (
        math.floor(height * scale / patch_size) * patch_size,
        math.floor(width * scale / patch_size) * patch_size,
    )


def safe_resize(
    height: int,
    width: int,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_tokens: int,
):
    n_llm_h, n_llm_w = llm_grid(
        best_height, best_width, patch_size, downsample_ratio
    )
    if num_image_tokens(n_llm_h, n_llm_w) > max_tokens:
        best_height, best_width = solve_resize_ratio(
            height, width, patch_size, downsample_ratio, max_tokens
        )
        n_llm_h, n_llm_w = llm_grid(
            best_height, best_width, patch_size, downsample_ratio
        )
        if num_image_tokens(n_llm_h, n_llm_w) > max_tokens:
            raise ValueError("Unable to fit image into the configured token budget")
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, config):
    patch_size = config.patch_size
    max_wh_ratio = getattr(config, "max_wh_ratio", None)
    if max_wh_ratio is not None and width > height * max_wh_ratio:
        width = int(height * max_wh_ratio)
    min_pixels = getattr(config, "min_pixels", 0)
    if 0 < width * height < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
        width = int(width * scale)
        height = int(height * scale)
    best_width = math.ceil(width / patch_size) * patch_size
    best_height = math.ceil(height / patch_size) * patch_size
    return safe_resize(
        height,
        width,
        best_height,
        best_width,
        patch_size,
        config.downsample_ratio,
        config.max_image_tokens,
    )


def resize_rgb(image: Image.Image, config) -> Image.Image:
    """按视觉模型网格缩放或补边已解码的 RGB 图片。

    config 提供网格、token 上限及可选宽高比配置。达到宽高比上限时直接
    缩放，否则使用 Pillow 补边，填充值为 RGB (127, 127, 127)。
    返回新图片，不修改输入图片。
    """
    _, _, height, width = plan_image_grid(image.width, image.height, config)
    ratio = getattr(config, "max_wh_ratio", None)
    if ratio is not None and image.width >= ratio * image.height:
        return image.resize((width, height))
    return ImageOps.pad(image, (width, height), color=(127, 127, 127))


def load_image(record: Dict[str, Any], config):
    import torch
    patch_size = config.patch_size
    with Image.open(io.BytesIO(load_image_bytes(record))) as source:
        image = source.convert("RGB")

    image = resize_rgb(image, config)
    n_vit_h = image.height // patch_size
    n_vit_w = image.width // patch_size
    n_llm_h, n_llm_w = llm_grid(image.height, image.width, patch_size, config.downsample_ratio)

    pixels = (
        torch.from_numpy(np.asarray(image, dtype=np.float32).copy())
        .permute(2, 0, 1)
        / 255
    )
    pixels = ((pixels - 0.5) / 0.5).to(torch.bfloat16)
    patches = (
        pixels.reshape(3, n_vit_h, patch_size, n_vit_w, patch_size)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3, patch_size, patch_size)
        .contiguous()
    )
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
    import torch
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)
