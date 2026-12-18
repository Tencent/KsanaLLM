# Copyright 2026 Tencent Inc. All rights reserved.
"""昆仑 Encoder 的进程隔离和真实设备数值检查。"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ksana_encoder import utils  # noqa: E402
from ksana_encoder.model import load_model_module  # noqa: E402


def test_worker_and_coordinator_device_masks(monkeypatch):
    monkeypatch.setattr(utils, '_is_xpu_platform', lambda: True)
    environment = {'XPU_VISIBLE_DEVICES': '4,5,6,7', 'CUDA_VISIBLE_DEVICES': '4,5,6,7'}
    utils._configure_visible_devices('', environment)
    assert environment['CUDA_VISIBLE_DEVICES'] == environment['XPU_VISIBLE_DEVICES'] == ''
    utils._configure_visible_devices('5', environment)
    assert environment['CUDA_VISIBLE_DEVICES'] == environment['XPU_VISIBLE_DEVICES'] == '5'


def test_kunlun_rejects_unsupported_parallelism():
    backend = load_model_module(Path(__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41',
                                'vision_backend_kunlun')
    with pytest.raises(ValueError, match='parallel size 1'):
        backend.VisionBackend('/unused', tensor_size=2)


@pytest.mark.skipif(not os.environ.get('KSANA_KUNLUN_TEST_MODEL'), reason='需要指定昆仑视觉模型')
def test_rgb_pixels_packed_spans_and_shm():
    import torch
    from multiprocessing import shared_memory
    from ksana_encoder.worker import OutputWriters

    plugin = Path(__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41'
    adapter_module = load_model_module(plugin, 'encoder_adapter')
    processing = load_model_module(plugin, 'image_processing')
    adapter = adapter_module.EncoderAdapter(os.environ['KSANA_KUNLUN_TEST_MODEL'])
    backend = adapter.create_backend()
    assert type(backend).__module__.endswith('vision_backend_kunlun')
    try:
        # 覆盖全部像素值、非方形图片和下采样 padding，保持真实模型缩放规则。
        raws = []
        for height, width in [(311, 521), (743, 1131)]:
            values = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
            buffer = io.BytesIO()
            Image.fromarray(values).save(buffer, format='PNG')
            raws.append(buffer.getvalue())
        plans = [adapter.plan(raw) for raw in raws]
        images = [adapter_module.prepare_uint8(raw, adapter.config) for raw in raws]
        with torch.inference_mode():
            actual = backend.encode(images, [dict(plan.wire) for plan in plans])
            modeling = load_model_module(plugin, 'modeling')
            pair = modeling._apply_rotary_pair
            try:
                modeling._apply_rotary_pair = lambda query, key, cos, sin, rotary=None: pair(query, key, cos, sin)
                unfused = backend.encode(images, [dict(plan.wire) for plan in plans])
            finally:
                modeling._apply_rotary_pair = pair
            assert all(torch.equal(a, b) for a, b in zip(actual, unfused))
            expected = []
            for raw, plan in zip(raws, plans):
                patches, height, width, grid_height, grid_width = processing.load_image({'data': raw},
                                                                       adapter_module.vision_config(adapter.config))
                feature = backend.model(patches.to(backend.device), height, width)
                span = torch.empty((plan.tokens, adapter.hidden_size), dtype=torch.bfloat16, device=backend.device)
                span[0].copy_(backend.image_start.reshape(-1))
                span[-1].copy_(backend.image_end.reshape(-1))
                rows = span[1:-1].view(grid_height, grid_width + 1, -1)
                rows[:, :grid_width].copy_(feature.view(grid_height, grid_width, -1))
                rows[:, grid_width].copy_(backend.image_newline.reshape(-1))
                expected.append(span)
        torch.cuda.synchronize()
        for span, reference, plan in zip(actual, expected, plans):
            assert span.shape == (plan.tokens, 5120)
            assert span.dtype == torch.bfloat16 and torch.isfinite(span).all()
            delta = (span.float() - reference.float()).abs()
            cosine = torch.nn.functional.cosine_similarity(span.float().reshape(1, -1),
                                                           reference.float().reshape(1, -1)).item()
            assert cosine > 0.999
            assert delta.mean().item() < 0.002
        with torch.inference_mode():
            single = backend.encode(images[:1], [dict(plans[0].wire)])[0]
        assert torch.equal(single, expected[0])
        grid = images[0].shape[0] // 14, images[0].shape[1] // 14
        cached = backend._rope_cache[grid]
        with torch.inference_mode():
            repeated = backend.encode(images[:1], [dict(plans[0].wire)])[0]
        assert torch.equal(repeated, expected[0])
        assert backend._rope_cache[grid] is cached
        # 非连续 QKV 分块、非方形和不同 patch 数保留二维位置语义，V 不被原地写入。
        with torch.inference_mode():
            for height, width in [(3, 5), (39, 39), (54, 80)]:
                cos, sin = backend._rotary(height, width)
                rotary = backend._fused_rotary([(height, width)])
                qkv = torch.randn(height*width, 3072, device=backend.device, dtype=torch.bfloat16)
                query, key, value = [part.view(height*width, 16, 64) for part in qkv.chunk(3, -1)]
                saved_value = value.clone()
                reference = pair(query, key, cos, sin)
                output = pair(query, key, cos, sin, rotary)
                assert all(torch.equal(a, b) for a, b in zip(output, reference))
                assert torch.equal(value, saved_value)
        values = torch.arange(256, dtype=torch.float32) / 255
        assert torch.equal(backend._pixels.cpu(), ((values - 0.5) / 0.5).to(torch.bfloat16))

        shared = shared_memory.SharedMemory(create=True, size=actual[0].numel() * 2)
        writer = OutputWriters()
        try:
            writer.register(dict(id='probe', transport='shmem', name=shared.name, bytes=shared.size))
            writer.write([actual[0]], [dict(target=dict(arena='probe', offset=0, length=shared.size,
                         shape=list(actual[0].shape), dtype='bf16'))], 'probe', torch.cuda.current_stream())
            host = torch.frombuffer(shared.buf, dtype=torch.bfloat16).view(actual[0].shape)
            assert torch.equal(host, actual[0].cpu())
            del host
        finally:
            writer.close()
            shared.close()
            shared.unlink()
    finally:
        backend.close()
