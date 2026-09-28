# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""DeepSeek-V4.1 image preprocessing compatible with the release reference."""

import base64
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image, ImageOps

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


def load_image_bytes(record: Dict[str, Any]) -> bytes:
    data = record.get("data")
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return base64.b64decode(data)

    source = record.get("source")
    if isinstance(source, dict):
        if source.get("data") is not None:
            return base64.b64decode(source["data"])
        if source.get("url"):
            return load_image_bytes({"url": source["url"]})

    url = record.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    if isinstance(url, str) and url:
        if url.startswith("data:"):
            header, _, payload = url.partition(",")
            if ";base64" not in header:
                raise ValueError(f"Unsupported data URL encoding: {header}")
            return base64.b64decode(payload)
        if url.startswith(("http://", "https://")):
            with urlopen(url, timeout=30) as response:
                return response.read()
        if url.startswith("file://"):
            url = url[7:]
        return Path(url).read_bytes()

    raise ValueError(f"Cannot load image from record keys: {list(record.keys())}")


def load_image(record: Dict[str, Any], config):
    patch_size = config.patch_size
    with Image.open(io.BytesIO(load_image_bytes(record))) as source:
        image = source.convert("RGB")

    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(
        image.width, image.height, config
    )
    n_vit_h = best_height // patch_size
    n_vit_w = best_width // patch_size
    max_wh_ratio = getattr(config, "max_wh_ratio", None)
    if (
        max_wh_ratio is not None
        and image.width >= max_wh_ratio * image.height
    ):
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(
            image, (best_width, best_height), color=(127, 127, 127)
        )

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
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)
