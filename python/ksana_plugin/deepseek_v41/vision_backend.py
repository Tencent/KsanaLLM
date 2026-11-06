# Copyright 2026 Tencent Inc. All rights reserved.
"""Fixed packed V4.1 GPU actor; the public eager plugin owns the model loader."""
from __future__ import annotations

import importlib
import importlib.util
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path


def _load_fa3():
    import torch
    try:
        module = importlib.util.find_spec('flash_attn_3._C')
    except ModuleNotFoundError:
        module = None
    if module is None or module.origin is None:
        raise RuntimeError('Native Encoder requires the pinned flash_attn_3 dependency')
    torch.ops.load_library(module.origin)


class VisionBackend:
    """One actor owns this model/current stream. Results remain CUDA BF16 in image order."""

    def __init__(self, model_path, *, local_rank=0, tensor_size=1, context_size=1):
        self.local_rank, self.tensor_size, self.context_size = local_rank, tensor_size, context_size
        self.config = json.loads((Path(model_path) / 'config.json').read_bytes())
        vision = self.config['vision_config']
        dimensions = (vision['hidden_size'], vision['intermediate_size'], vision['num_attention_heads'],
                      vision['patch_size'], vision['downsample_ratio'], self.config['text_config']['hidden_size'])
        if dimensions != (1024, 2816, 16, 14, 3, 5120):
            raise ValueError('Native Encoder kernels require DeepSeek V4.1 vision dimensions')
        self.local_heads = vision['num_attention_heads'] // tensor_size
        import libtorch_serving
        import torch
        self._kernels = libtorch_serving.vision_kernels
        _load_fa3()
        from types import SimpleNamespace

        from .modeling import _load_vision_state_dict, load_vision_encoder
        self.device = torch.device('cuda', local_rank)
        state = _load_vision_state_dict(str(model_path))
        self.model = load_vision_encoder(SimpleNamespace(**vision), self.config['text_config']['hidden_size'],
                                         self.device, state)
        if tensor_size > 1:
            # 模型切分函数与后端在同一模块。
            shard_vision(self.model, local_rank, tensor_size)
        if local_rank:
            self.model.aligner = None
        self.image_start = self.model.image_start
        self.image_end = self.model.image_end
        self.image_newline = self.model.image_newline
        self._cos_sin = importlib.import_module(type(self.model).__module__)._vision_cos_sin
        self._rope_cache = OrderedDict()
        self.last_events = {}
        self.last_timing = {}

    def encode(self, inputs, plans):
        """按图序返回包含首尾与行分隔向量的最终 BF16 span。"""
        import torch

        from .image_processing import num_image_tokens
        stream = torch.cuda.current_stream()
        features = self.encode_rgb(inputs)
        assembled = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        assembled[0].record(stream)
        self.last_events['assemble_gpu'] = assembled
        if self.local_rank:
            return []
        spans = []
        for item, feature in zip(plans, features):
            height, width = item['llm_height'], item['llm_width']
            if tuple(feature.shape) != (height * width, self.config['text_config']['hidden_size']):
                raise ValueError('Projected features differ from the admitted image grid')
            span = torch.empty((num_image_tokens(height, width), feature.shape[1]), device=feature.device,
                               dtype=torch.bfloat16)
            span[0].copy_(self.image_start.reshape(-1))
            span[-1].copy_(self.image_end.reshape(-1))
            rows = span[1:-1].view(height, width + 1, -1)
            rows[:, :width].copy_(feature.view(height, width, -1))
            rows[:, width].copy_(self.image_newline.reshape(-1))
            spans.append(span)
        assembled[1].record(stream)
        return spans

    def encode_rgb(self, images):
        import numpy as np
        import torch
        started = time.perf_counter_ns()
        grids, descriptors, total = [], [], 0
        for image in images:
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError('Vision pixels require uint8 RGB images [height, width, 3]')
            height, width = image.shape[:2]
            if height < 14 or width < 14 or height % 14 or width % 14:
                raise ValueError('Vision image height/width must be positive multiples of 14')
            grids.append((height // 14, width // 14))
            descriptors.append((total, total, height, width))
            total += 3 * height * width
        if not images:
            return []
        with torch.cuda.nvtx.range('encoder_vision.pack'):
            host = torch.empty(total, dtype=torch.uint8, pin_memory=True)
            target = host.numpy()
            for image, (offset, _, height, width) in zip(images, descriptors):
                np.copyto(target[offset:offset + 3 * height * width].reshape(height, width, 3), image)
            host_desc = torch.tensor(descriptors, dtype=torch.int64, pin_memory=True)
        self.last_timing = {'pack_cpu_ms': (time.perf_counter_ns() - started) / 1e6}
        self.last_events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                            for name in ('h2d', 'pixels', 'vit')}
        stream = torch.cuda.current_stream(self.device)
        self.last_events['h2d'][0].record(stream)
        with torch.cuda.nvtx.range('encoder_vision.h2d'):
            pixels = host.to(self.device, non_blocking=True)
        self.last_events['h2d'][1].record(stream)
        self.last_events['pixels'][0].record(stream)
        packed = torch.empty((total // 588, 3, 14, 14), device=self.device, dtype=torch.bfloat16)
        with torch.cuda.nvtx.range('encoder_vision.pixels'):
            self._kernels.pixels(pixels, host_desc, packed, max(
                3 * height * width for _, _, height, width in descriptors))
        self.last_events['pixels'][1].record(stream)
        self.last_events['vit'][0].record(stream)
        with torch.cuda.nvtx.range('encoder_vision.blocks'):
            result = self._encode_patches(packed, grids, stream)
        self.last_events['vit'][1].record(stream)
        return result

    def _row_projection(self, linear, hidden):
        if self.tensor_size == 1:
            return linear(hidden)
        import torch
        output = self._kernels.linear_fp32(hidden, linear.weight)
        if linear.bias is not None:
            output.add_(linear.bias)
        torch.distributed.all_reduce(output)
        return output.to(dtype=hidden.dtype)

    def _encode_patches(self, patches, grids, stream):
        import torch
        import torch.nn.functional as F
        lengths = [height * width for height, width in grids]
        total, maximum = sum(lengths), max(lengths)
        cos, sin = [], []
        for height, width in grids:
            if (height, width) not in self._rope_cache:
                cached_cos, cached_sin = self._cos_sin(
                    height, width, self.model.vision.rope_dim, self.model.vision.rope_theta)
                self._rope_cache[height, width] = (
                    cached_cos.squeeze(1).pin_memory().to(self.device, non_blocking=True),
                    cached_sin.squeeze(1).pin_memory().to(self.device, non_blocking=True))
                if len(self._rope_cache) > 16:
                    self._rope_cache.popitem(last=False)
            cached_cos, cached_sin = self._rope_cache[height, width]
            self._rope_cache.move_to_end((height, width))
            cos.append(cached_cos)
            sin.append(cached_sin)
        cos, sin = torch.cat(cos), torch.cat(sin)
        cumulative = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32,
                                  pin_memory=True).to(self.device, non_blocking=True)
        # Preserve the original projection GEMM shape and its BF16 rounding.
        hidden = torch.cat([self.model.vision.patch_embed(part) for part in patches.split(lengths)])
        sequence = None
        if self.context_size > 1:
            # CP 序列交换与后端在同一模块。
            sequence = UlyssesSequence(total, self.local_rank, self.context_size)
            hidden, cos, sin = (sequence.shard(value) for value in (hidden, cos, sin))
        local_rows = hidden.shape[0]
        for block in self.model.vision.blocks:
            norm = self._kernels.rms(hidden, block.norm1.weight)
            query, k, value = self._kernels.rope(block.attn.wqkv(norm), cos, sin, self.local_heads)
            if sequence is not None:
                query, k, value = sequence.to_attention(query, k, value)
            attention = torch.ops.flash_attn_3.fwd(query, k, value, cu_seqlens_q=cumulative, cu_seqlens_k=cumulative,
                                                   max_seqlen_q=maximum, max_seqlen_k=maximum)[0]
            if sequence is not None:
                attention = sequence.from_attention(attention)
            residual = hidden + self._row_projection(block.attn.wo, attention.reshape(local_rows, -1))
            norm = self._kernels.rms(residual, block.norm2.weight)
            hidden = residual + self._row_projection(block.mlp.w2, self._kernels.swiglu(block.mlp.w1(norm)))
        hidden = self._kernels.rms(hidden, self.model.vision.norm.weight)
        if sequence is not None:
            hidden = sequence.gather(hidden)
        if self.local_rank:
            return []
        merged, output_lengths, start = [], [], 0
        for length, (height, width) in zip(lengths, grids):
            image = hidden[start:start + length].view(height, width, -1).permute(2, 0, 1)
            image = F.pad(image, (0, -width % 3, 0, -height % 3))
            unfolded = F.unfold(image.unsqueeze(0), 3, stride=3).squeeze(0).transpose(0, 1)
            merged.append(unfolded)
            output_lengths.append(unfolded.shape[0])
            start += length
        output = self.model.aligner.w2(F.gelu(self.model.aligner.w1(torch.cat(merged))))
        return list(output.split(output_lengths))

    def close(self):
        import torch
        torch.cuda.synchronize(self.device)
        self._rope_cache.clear()
        self.model = None
        self.image_start = self.image_end = self.image_newline = None


def _column(linear, rank, size, segments):
    import torch
    from torch import nn
    weight = linear.weight.detach()
    width = weight.shape[0] // segments // size
    linear.weight = nn.Parameter(torch.cat([part.narrow(0, rank * width, width)
                                           for part in weight.chunk(segments)], 0).contiguous(),
                                 requires_grad=False)
    if linear.bias is not None:
        linear.bias = nn.Parameter(torch.cat([part.narrow(0, rank * width, width)
                                             for part in linear.bias.detach().chunk(segments)], 0).contiguous(),
                                   requires_grad=False)
    linear.out_features = linear.weight.shape[0]


def _row(linear, rank, size):
    from torch import nn
    weight = linear.weight.detach()
    width = weight.shape[1] // size
    linear.weight = nn.Parameter(weight.narrow(1, rank * width, width).contiguous(), requires_grad=False)
    linear.in_features = width
    # Row partials are summed, so only rank zero contributes the bias.
    if rank:
        linear.register_parameter('bias', None)
    elif linear.bias is not None:
        linear.bias.requires_grad_(False)


def shard_vision(model, rank, size):
    for block in model.vision.blocks:
        _column(block.attn.wqkv, rank, size, 3)
        _row(block.attn.wo, rank, size)
        _column(block.mlp.w1, rank, size, 2)
        _row(block.mlp.w2, rank, size)


@dataclass(frozen=True)
class UlyssesSequence:
    rows: int
    rank: int
    size: int

    @property
    def local_rows(self):
        return (self.rows + self.size - 1) // self.size

    @property
    def padded_rows(self):
        return self.local_rows * self.size

    def shard(self, value):
        import torch
        start = self.rank * self.local_rows
        local = value[start:min(start + self.local_rows, self.rows)]
        if local.shape[0] < self.local_rows:
            padding = value.new_zeros((self.local_rows - local.shape[0], *value.shape[1:]))
            local = torch.cat((local, padding))
        return local.contiguous()

    def _exchange(self, value):
        import torch
        import torch.distributed as distributed
        output = torch.empty_like(value)
        distributed.all_to_all_single(output, value)
        return output

    def to_attention(self, query, k, value):
        import torch
        with torch.cuda.nvtx.range('encoder_context.input'):
            heads, width = query.shape[1:]
            packed = torch.stack((query, k, value), dim=1)
            # Destination-major [C, S, 3, H/C, D]; receive source-major rows.
            packed = packed.reshape(self.local_rows, 3, self.size, heads // self.size, width)
            received = self._exchange(packed.permute(2, 0, 1, 3, 4).contiguous())
            real = received.reshape(self.padded_rows, 3, heads // self.size, width)[:self.rows]
            return real.unbind(1)  # Dummy tail rows never enter attention.

    def from_attention(self, output):
        import torch
        with torch.cuda.nvtx.range('encoder_context.output'):
            heads, width = output.shape[1:]
            if self.padded_rows != self.rows:
                padding = output.new_zeros((self.padded_rows - self.rows, heads, width))
                output = torch.cat((output, padding))
            received = self._exchange(output.reshape(self.size, self.local_rows, heads, width).contiguous())
            return received.permute(1, 0, 2, 3).reshape(self.local_rows, self.size * heads, width)

    def gather(self, value):
        import torch
        import torch.distributed as distributed
        with torch.cuda.nvtx.range('encoder_context.gather'):
            output = torch.empty((self.padded_rows, *value.shape[1:]), device=value.device, dtype=value.dtype)
            distributed.all_gather_into_tensor(output, value.contiguous())
            return output[:self.rows]
