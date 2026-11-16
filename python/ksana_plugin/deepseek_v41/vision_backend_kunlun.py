# Copyright 2026 Tencent Inc. All rights reserved.
"""昆仑独立视觉 Worker，复用图片规划和 BF16 模型权重。"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

from .vision_backend import VisionBackend as NvidiaVisionBackend


class VisionBackend(NvidiaVisionBackend):
    """单卡持有一个 ViT 副本，按输入图序返回设备上的 BF16 span。"""

    def __init__(self, model_path, *, local_rank=0, tensor_size=1, context_size=1):
        if tensor_size != 1 or context_size != 1 or local_rank != 0:
            raise ValueError('Kunlun Encoder currently requires tensor/context parallel size 1')
        # 与服务进程保持相同的运行库加载，避免独立 Worker 使用不同的 XPU 算子绑定。
        import ksana_llm  # pylint: disable=unused-import
        import torch
        from flash_attn import flash_attn_varlen_func

        from .modeling import _load_vision_state_dict, _vision_cos_sin, load_vision_encoder

        self.local_rank = local_rank
        self.device = torch.device('cuda', 0)
        self.config = json.loads((Path(model_path) / 'config.json').read_bytes())
        self.model = load_vision_encoder(SimpleNamespace(**self.config['vision_config']),
                                         self.config['text_config']['hidden_size'], self.device,
                                         _load_vision_state_dict(str(model_path)))
        # 昆仑融合 RMSNorm 与激活共享 BF16 类型；其余模型权重已经是 BF16。
        self.model.to(dtype=torch.bfloat16)
        self.image_start, self.image_end = self.model.image_start, self.model.image_end
        self.image_newline = self.model.image_newline
        self._attention = flash_attn_varlen_func
        self._cos_sin = _vision_cos_sin
        self._rope_cache = OrderedDict()
        self.last_events, self.last_timing = {}, {}
        # 保留参考实现逐步 FP32 运算后的 BF16 舍入，避免融合归一化改变像素值。
        values = torch.arange(256, dtype=torch.float32) / 255
        self._pixels = (((values - 0.5) / 0.5).to(torch.bfloat16)).to(self.device)

    def encode_rgb(self, images):
        """上传 uint8 RGB，在设备上归一化并按图片边界执行变长 ViT。"""
        import numpy as np
        import torch

        started = time.perf_counter_ns()
        grids, lengths = [], []
        for image in images:
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError('Vision pixels require uint8 RGB images [height, width, 3]')
            height, width = image.shape[:2]
            if min(height, width) < 14 or height % 14 or width % 14:
                raise ValueError('Vision image dimensions must be positive multiples of 14')
            grids.append((height // 14, width // 14))
            lengths.append(image.size)
        if not images:
            self.last_events, self.last_timing = {}, {}
            return []
        host = torch.empty(sum(lengths), dtype=torch.uint8, pin_memory=True)
        target = host.numpy()
        offset = 0
        for image, length in zip(images, lengths):
            np.copyto(target[offset:offset + length], image.reshape(-1))
            offset += length
        self.last_timing = {'pack_cpu_ms': (time.perf_counter_ns() - started) / 1e6}
        self.last_events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                            for name in ('h2d', 'pixels', 'vit')}
        stream = torch.cuda.current_stream(self.device)
        self.last_events['h2d'][0].record(stream)
        pixels = host.to(self.device, non_blocking=True)
        self.last_events['h2d'][1].record(stream)
        self.last_events['pixels'][0].record(stream)
        # 像素值仅有 0–255；int32 查表索引减少临时内存并保持 BF16 舍入。
        normalized = torch.index_select(self._pixels, 0, pixels.int())
        patches = []
        for values, (height, width) in zip(normalized.split(lengths), grids):
            patches.append(values.view(height, 14, width, 14, 3).permute(0, 2, 4, 1, 3)
                           .reshape(height * width, 3, 14, 14).contiguous())
        self.last_events['pixels'][1].record(stream)
        self.last_events['vit'][0].record(stream)
        result = self._encode_patches(patches, grids, stream)
        self.last_events['vit'][1].record(stream)
        return result

    def _rotary(self, height, width):
        """按 patch 网格缓存设备上的 FP32 旋转位置向量，最多保留 16 组。"""
        key = height, width
        if key not in self._rope_cache:
            pair = self._cos_sin(height, width, self.model.vision.rope_dim, self.model.vision.rope_theta)
            cos, sin = (value.to(self.device) for value in pair)
            self._rope_cache[key] = (cos, sin, *self._pack_rotary(cos, sin))
            if len(self._rope_cache) > 16:
                self._rope_cache.popitem(last=False)
        self._rope_cache.move_to_end(key)
        return self._rope_cache[key][:2]

    def _pack_rotary(self, cos, sin):
        """以 patch 序号索引二维 h/w 表，保留 FP32 cos/sin。"""
        import torch

        return (torch.arange(cos.shape[0], dtype=torch.int64, device=self.device),
                torch.cat((cos.squeeze(1), sin.squeeze(1)), dim=-1).contiguous())

    def _fused_rotary(self, grids):
        """缓存单图或多图的位置表，层间复用，最多保留 16 组。"""
        import torch

        if len(grids) == 1:
            self._rotary(*grids[0])
            return self._rope_cache[grids[0]][2:]
        key = tuple(grids)
        if key not in self._rope_cache:
            pairs = [self._rotary(*grid) for grid in grids]
            cos = torch.cat([pair[0] for pair in pairs])
            sin = torch.cat([pair[1] for pair in pairs])
            self._rope_cache[key] = (cos, sin, *self._pack_rotary(cos, sin))
            if len(self._rope_cache) > 16:
                self._rope_cache.popitem(last=False)
        self._rope_cache.move_to_end(key)
        return self._rope_cache[key][2:]

    def _encode_patches(self, patches, grids, stream):
        """复用公共后端的调用约定，在当前设备流上执行单图或变长多图编码。"""
        import torch

        from .modeling import _apply_rotary_pair

        rotary = self._fused_rotary(grids)

        if len(patches) == 1:
            height, width = grids[0]
            vision = self.model.vision
            hidden = vision.patch_embed(patches[0])
            cos, sin = self._rotary(height, width)
            for block in vision.blocks:
                hidden = block(hidden, cos, sin, rotary)
            return [self.model.aligner(vision.norm(hidden), height, width)]
        lengths = [height * width for height, width in grids]
        total = sum(lengths)
        cos, sin = self._rope_cache[tuple(grids)][:2]
        cumulative = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=self.device)
        # patch_embed 保留逐图 GEMM 形状，其余线性层将多图合并以减少设备调用。
        hidden = torch.cat([self.model.vision.patch_embed(part) for part in patches])
        heads = self.config['vision_config']['num_attention_heads']
        width = self.config['vision_config']['hidden_size'] // heads
        for block in self.model.vision.blocks:
            query, key, value = (part.view(total, heads, width)
                                 for part in block.attn.wqkv(block.norm1(hidden)).chunk(3, -1))
            query, key = _apply_rotary_pair(query, key, cos, sin, rotary)
            attention = self._attention(query.contiguous(), key.contiguous(), value.contiguous(),
                                        cumulative, cumulative, max(lengths), max(lengths), causal=False)
            hidden = hidden + block.attn.wo(attention.reshape(total, -1))
            hidden = hidden + block.mlp(block.norm2(hidden))
        hidden = self.model.vision.norm(hidden)
        # 复用昆仑 reshape/permute 下采样，保留 (channel, kh, kw) 排列。
        return [self.model.aligner(part, height, width)
                for part, (height, width) in zip(hidden.split(lengths), grids)]

    def close(self):
        super().close()
        self._pixels = None
