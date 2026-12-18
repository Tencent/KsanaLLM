# Copyright 2026 Tencent Inc. All rights reserved.
"""Native 编码使用的 V4.1 图片规划、像素准备及占位 token 规则。"""
from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace

from ksana_encoder.model import EncoderError, ImagePlan
from ksana_encoder.status import RET_INVALID_ARGUMENT

# mm_prefix_cache 由多个模型共用，旧插件通过同一搜索路径导入。
PLUGIN_ROOT = str(Path(__file__).resolve().parent.parent)
if PLUGIN_ROOT not in sys.path:
    sys.path.append(PLUGIN_ROOT)
# 源码与 wheel 的共享插件搜索路径先配置再加载。
import mm_prefix_cache  # noqa: E402

from . import image_processing  # noqa: E402


def vision_config(config):
    values = config.get('vision_config', config) if isinstance(config, dict) else config
    return SimpleNamespace(**values) if isinstance(values, dict) else values


def load_raw(record: dict, *, max_bytes=None) -> bytes:
    raw = image_processing.load_image_bytes(record, max_bytes=max_bytes)
    if not raw:
        raise EncoderError('Image content is empty', 2000)
    return raw


def plan_image(raw: bytes, config, *, content_digest=None) -> ImagePlan:
    from PIL import Image
    config = vision_config(config)
    try:
        image = Image.open(io.BytesIO(raw))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise EncoderError('Could not decode image header', RET_INVALID_ARGUMENT) from error
    with image:
        llm_height, llm_width, height, width = image_processing.plan_image_grid(image.width, image.height, config)
    content_hash = (mm_prefix_cache.content_hash_from_bytes(raw) if content_digest is None
                    else int.from_bytes(content_digest[:8], 'big'))
    return ImagePlan(image_processing.num_image_tokens(llm_height, llm_width),
                     height * width // (config.patch_size ** 2), content_hash,
                     dict(height=height, width=width, patch=config.patch_size,
                          llm_height=llm_height, llm_width=llm_width))


def prepare_uint8(raw: bytes, config):
    """解码并按模型网格生成 uint8 RGB；归一化由编码器完成。"""
    import numpy as np
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as source:
        image = source.convert('RGB')
    return np.array(image_processing.resize_rgb(image, vision_config(config)), dtype=np.uint8, copy=True)


def expand_tokens(input_tokens, plans: list[ImagePlan], image_token: int, *, prefix_cache=False):
    """展开图片占位 token 并返回图片起始位置，校验占位符与计划数量一致。"""
    if sum(token == image_token for token in input_tokens) != len(plans):
        raise EncoderError('Image placeholder count does not match images', 2000)
    tokens, positions = [], []
    iterator = iter(plans)
    for token in input_tokens:
        if token != image_token:
            tokens.append(token)
            continue
        plan = next(iterator)
        positions.append(len(tokens))
        values = (mm_prefix_cache.pad_values(plan.content_hash, plan.tokens)
                  if prefix_cache else [image_token] * plan.tokens)
        tokens.extend(values)
    return tokens, positions


def validate_dimensions(vision, parallel):
    """校验本视觉后端的 head 切分和 SwiGLU 局部维度对齐要求。"""
    if parallel.tensor_size > 1 and parallel.context_size > 1:
        raise ValueError('Encoder tensor and context parallelism cannot be combined')
    if vision['num_attention_heads'] % parallel.group_size:
        raise ValueError('Vision attention heads must be divisible by the Encoder group size')
    if parallel.tensor_size > 1:
        if vision['hidden_size'] % parallel.tensor_size or vision['intermediate_size'] % parallel.tensor_size \
                or (vision['intermediate_size'] // parallel.tensor_size) % 8:
            raise ValueError('Vision hidden/MLP dimensions must support the Encoder tensor shards')


class EncoderAdapter:
    """DeepSeek V4.1 的 CPU 图片规则与延迟 GPU 后端工厂。"""

    def __init__(self, model_dir):
        import json
        self.model_dir = str(Path(model_dir).resolve())
        self.config = json.loads((Path(model_dir) / 'config.json').read_bytes())
        self.hidden_size = self.config['text_config']['hidden_size']
        self.image_token_id = self.config['image_token_id']

    def plan(self, raw, *, digest=None):
        return plan_image(raw, self.config, content_digest=digest)

    def expand(self, tokens, plans, *, prefix_cache=False):
        return expand_tokens(tokens, plans, self.image_token_id, prefix_cache=prefix_cache)

    def prepare(self, raw, plan, decode):
        import numpy as np
        return np.array(image_processing.resize_rgb(decode(raw), vision_config(self.config)), dtype=np.uint8, copy=True)

    def validate_parallel(self, parallel):
        validate_dimensions(self.config['vision_config'], parallel)
        vision = self.config['vision_config']
        dimensions = (vision['hidden_size'], vision['intermediate_size'], vision['num_attention_heads'],
                      vision['patch_size'], vision['downsample_ratio'], self.hidden_size)
        if dimensions != (1024, 2816, 16, 14, 3, 5120):
            raise ValueError('Native Encoder kernels require DeepSeek V4.1 vision dimensions')
        from ksana_encoder.utils import _is_xpu_platform
        if _is_xpu_platform() and parallel.group_size != 1:
            raise ValueError('Kunlun Encoder currently requires tensor/context parallel size 1')

    def create_backend(self, *, local_rank=0, tensor_size=1, context_size=1):
        from ksana_encoder.utils import _is_xpu_platform
        if _is_xpu_platform():
            from .vision_backend_kunlun import VisionBackend
        else:
            from .vision_backend import VisionBackend
        return VisionBackend(self.model_dir, local_rank=local_rank,
                             tensor_size=tensor_size, context_size=context_size)
