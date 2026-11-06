# Copyright 2026 Tencent Inc. All rights reserved.
"""Packaging boundaries and small exact CUDA primitive checks; no weights/service."""
import io
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ksana_encoder  # noqa: E402
# 测试先设置源码搜索路径或导入隔离，再加载被测模块。
from ksana_encoder.model import load_model_module  # noqa: E402

load_vision_module = partial(load_model_module,
                             Path(ksana_encoder.__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41')
backend = load_vision_module('vision_backend')
prepare_uint8 = load_vision_module('encoder_adapter').prepare_uint8


@pytest.mark.parametrize('layout', ['source', 'wheel'])
def test_import_does_not_require_torch_or_fa3(tmp_path, layout):
    root = Path(__file__).resolve().parents[1]
    if layout == 'wheel':
        root = tmp_path / 'site' / 'ksana_llm'
        source = Path(__file__).resolve().parents[1]
        for name in ('ksana_encoder', 'ksana_plugin', 'utilize'):
            shutil.copytree(source / name, root / name, ignore=shutil.ignore_patterns('__pycache__'))
        # wheel 内同时存在同名文件和目录；模型加载不能导入引擎插件文件。
        (root / 'ksana_plugin.py').write_text("raise AssertionError('Engine plugin was imported')")
    subprocess.run([sys.executable, '-c',
                    "import sys; from functools import partial; from pathlib import Path; import ksana_encoder; "
                    "from ksana_encoder.model import load_model_module; "
                    "load_vision_module = partial(load_model_module, "
                    "Path(ksana_encoder.__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41'); "
                    "load_vision_module('vision_backend'); "
                    "from ksana_encoder import service, caller; "
                    "import io; from PIL import Image; "
                    "b = io.BytesIO(); Image.new('RGB', (14, 14)).save(b, format='PNG'); "
                    "p = load_vision_module('encoder_adapter'); "
                    "p.prepare_uint8(b.getvalue(), {'patch_size':14, 'downsample_ratio':1, 'max_image_tokens':16}); "
                    "assert 'torch' not in sys.modules; assert 'flash_attn_3._C' not in sys.modules; "
                    "assert 'libtorch_serving' not in sys.modules"],
                   cwd=root, check=True)


def test_fa3_uses_extension_origin_including_a_namespace_package(monkeypatch):
    import torch
    asked, loaded = [], []

    def spec(name):
        asked.append(name)
        return SimpleNamespace(origin='/installed/flash_attn_3/_C.custom-python-abi.so')
    monkeypatch.setattr(backend.importlib.util, 'find_spec', spec)
    monkeypatch.setattr(torch.ops, 'load_library', loaded.append)
    backend._load_fa3()
    assert asked == ['flash_attn_3._C'] and loaded == ['/installed/flash_attn_3/_C.custom-python-abi.so']


@pytest.fixture
def cuda():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA primitive check')
    import libtorch_serving
    return torch, libtorch_serving.vision_kernels, torch.cuda.current_stream()


@pytest.mark.parametrize('sizes', [((28, 42), (70, 14), (14, 28)), ((14, 28), (28, 42))])
def test_packed_pixels_match_original_patches_in_image_order(cuda, sizes):
    import numpy as np
    from PIL import Image
    torch, kernels, _ = cuda
    config = SimpleNamespace(patch_size=14, downsample_ratio=3, max_image_tokens=256,
                             max_wh_ratio=4, min_pixels=0)
    images, expected, grids = [], [], []
    for width, height in sizes:
        raw = io.BytesIO()
        values = np.arange(width * height * 3, dtype=np.uint8).reshape(height, width, 3)
        Image.fromarray(values).save(raw, format='PNG')
        patches, height, width, _, _ = load_vision_module(
            'image_processing').load_image({'data': raw.getvalue()}, config)
        expected.append(patches)
        grids.append((height, width))
        images.append(prepare_uint8(raw.getvalue(), config))
    actor = backend.VisionBackend.__new__(backend.VisionBackend)
    actor.device, actor._kernels = torch.device('cuda:0'), kernels
    actor._encode_patches = lambda patches, shape, stream: (patches, shape)
    with torch.inference_mode():
        packed, actual_grids = actor.encode_rgb(images)
    torch.cuda.synchronize()
    assert actual_grids == grids and torch.equal(packed.cpu(), torch.cat(expected))


@pytest.mark.parametrize('rows', [1, 13])
def test_fp32_weight_rms_preserves_original_bf16_rounding(cuda, rows):
    torch, kernels, _stream = cuda
    model = load_vision_module('modeling')
    torch.manual_seed(31)
    norm = model.RMSNorm(1024).cuda()
    features = torch.randn(rows, 1024, device='cuda', dtype=torch.bfloat16)
    with torch.inference_mode():
        norm.weight.copy_(torch.rand(1024, device='cuda', dtype=torch.float32) + 0.5)
        actual = kernels.rms(features, norm.weight)
        expected = norm(features)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize('heads', [16, 8, 4])
def test_qkv_rope_matches_original_grid_resets(cuda, heads):
    torch, kernels, _stream = cuda
    model = load_vision_module('modeling')
    values = [model._vision_cos_sin(height, width, 32, 10000) for height, width in [(2, 3), (1, 5)]]
    cos = torch.cat([c for c, _ in values]).cuda()
    sin = torch.cat([s for _, s in values]).cuda()
    torch.manual_seed(23)
    qkv = torch.randn(11, heads * 64 * 3, device='cuda', dtype=torch.bfloat16)
    actual = kernels.rope(qkv, cos.squeeze(1), sin.squeeze(1), heads)
    query, k, value = [part.view(11, heads, 64) for part in qkv.chunk(3, dim=-1)]
    expected = model._apply_rotary(query, cos, sin), model._apply_rotary(k, cos, sin), value
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.parametrize('hidden', [2816, 1408, 704])
def test_swiglu_keeps_intermediate_silu_bf16_rounding(cuda, hidden):
    torch, kernels, _stream = cuda
    torch.manual_seed(47)
    features = torch.randn(13, hidden * 2, device='cuda', dtype=torch.bfloat16) * 3
    gate, projected = features.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * projected
    assert torch.equal(kernels.swiglu(features), expected)


@pytest.mark.parametrize('tensor_size', [2, 4])
def test_row_gemm_preserves_fp32_output_on_the_current_nondefault_stream(cuda, tensor_size):
    torch, kernels, _ = cuda
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        features = torch.randint(-3, 4, (13, 1024 // tensor_size), device='cuda').to(torch.bfloat16)
        weight = torch.randint(-3, 4, (1024, features.shape[1]), device='cuda').to(torch.bfloat16)
        actual = kernels.linear_fp32(features, weight)
        reference = features.float() @ weight.float().T
    stream.synchronize()
    assert actual.dtype == torch.float32 and torch.equal(actual, reference)


@pytest.fixture
def kernels():
    import libtorch_serving
    import torch
    return torch, libtorch_serving.vision_kernels


@pytest.mark.parametrize('operation', ['rms', 'swiglu', 'rope', 'linear_fp32', 'pixels'])
def test_tensor_binding_rejects_cpu_inputs(kernels, operation):
    torch, ops = kernels
    features = torch.empty((1, 1024), dtype=torch.bfloat16)
    arguments = {'rms': (features, torch.ones(1024)), 'swiglu': (features,),
                 'rope': (features, torch.zeros((1, 32)), torch.zeros((1, 32))),
                 'linear_fp32': (features, features),
                 'pixels': (torch.empty(588, dtype=torch.uint8), torch.zeros((1, 4), dtype=torch.int64),
                            torch.empty((1, 3, 14, 14), dtype=torch.bfloat16), 588)}
    with pytest.raises(RuntimeError, match='CUDA tensor'):
        getattr(ops, operation)(*arguments[operation])


@pytest.mark.parametrize('operation', ['rms', 'swiglu', 'rope', 'linear_fp32', 'pixels'])
def test_tensor_binding_rejects_python_objects(kernels, operation):
    _, ops = kernels
    with pytest.raises(TypeError):
        getattr(ops, operation)(object())


def test_tensor_binding_checks_layout_dtype_and_shapes(cuda):
    torch, ops, _ = cuda
    features = torch.zeros((2, 1024), device='cuda', dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match='dtype'):
        ops.rms(features, torch.ones(1024, device='cuda', dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match='contiguous'):
        ops.swiglu(features[:, ::2])
    with pytest.raises(RuntimeError, match='1024'):
        ops.rms(features[:, :512].contiguous(), torch.ones(1024, device='cuda'))
    with pytest.raises(RuntimeError, match='divisible by 16'):
        ops.swiglu(features[:, :17].contiguous())
    table = torch.zeros((2, 32), device='cuda')
    qkv = torch.zeros((2, 3 * 16 * 64), device='cuda', dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match='heads'):
        ops.rope(qkv, table, table, 0)
    with pytest.raises(RuntimeError, match='shape'):
        ops.rope(qkv, table[:1], table[:1])
    with pytest.raises(RuntimeError, match='input_dim'):
        ops.linear_fp32(features, features[:, :512].contiguous())
    rgb = torch.zeros(588, device='cuda', dtype=torch.uint8)
    desc = torch.tensor([[0, 0, 14, 14]], dtype=torch.int64)
    out = torch.empty((1, 3, 14, 14), device='cuda', dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match='batch, 4'):
        ops.pixels(rgb, desc[:, :3].contiguous(), out, 588)
    with pytest.raises(RuntimeError, match='patches'):
        ops.pixels(rgb, desc, out.flatten(), 588)
    with pytest.raises(RuntimeError, match='max_elements'):
        ops.pixels(rgb, desc, out, 0)
    assert ops.swiglu(features).shape == (2, 512)


def test_tensor_binding_handles_empty_work(cuda):
    torch, ops, _ = cuda
    features = torch.empty((0, 1024), device='cuda', dtype=torch.bfloat16)
    assert ops.rms(features, torch.ones(1024, device='cuda')).shape == features.shape
    assert ops.swiglu(features).shape == (0, 512)
    qkv = torch.empty((0, 3 * 16 * 64), device='cuda', dtype=torch.bfloat16)
    table = torch.empty((0, 32), device='cuda')
    assert all(value.shape == (0, 16, 64) for value in ops.rope(qkv, table, table))
    assert ops.linear_fp32(features, torch.empty((5, 1024), device='cuda', dtype=torch.bfloat16)).shape == (0, 5)
    ops.pixels(torch.empty(0, device='cuda', dtype=torch.uint8),
               torch.empty((0, 4), dtype=torch.int64),
               torch.empty((0, 3, 14, 14), device='cuda', dtype=torch.bfloat16), 0)


def test_tensor_binding_uses_nondefault_stream_and_owns_rope_outputs(cuda):
    torch, ops, _ = cuda
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        features = torch.randn((13, 1024), device='cuda', dtype=torch.bfloat16)
        assert torch.equal(ops.swiglu(features), torch.nn.functional.silu(features[:, :512]) * features[:, 512:])
        qkv = torch.randn((13, 3 * 16 * 64), device='cuda', dtype=torch.bfloat16)
        table = torch.ones((13, 32), device='cuda')
        query, k, value = ops.rope(qkv, table, torch.zeros_like(table))
        expected_q = qkv[:, :1024].reshape(13, 16, 64).clone()
        del qkv
        query.add_(1)
    stream.synchronize()
    assert torch.equal(query, expected_q + 1) and k.shape == value.shape == query.shape


def test_tensor_binding_guards_device_and_restores_current_device(cuda):
    torch, ops, _ = cuda
    if torch.cuda.device_count() < 2:
        pytest.skip('requires two CUDA devices')
    original = torch.cuda.current_device()
    other = (original + 1) % torch.cuda.device_count()
    stream = torch.cuda.Stream(device=other)
    features = torch.ones((2, 1024), device=f'cuda:{other}', dtype=torch.bfloat16)
    with torch.cuda.stream(stream):
        torch.cuda.set_device(original)
        actual = ops.rms(features, torch.ones(1024, device=f'cuda:{other}'))
        assert torch.cuda.current_device() == original
    stream.synchronize()
    assert actual.device.index == other and torch.equal(actual, features)
    with pytest.raises(RuntimeError, match='same device'):
        ops.rms(features, torch.ones(1024, device=f'cuda:{original}'))


def test_backend_uses_tensor_module_without_loading_a_c_library(tmp_path, monkeypatch, kernels):
    torch, ops = kernels
    model = load_vision_module('modeling')
    config = {'vision_config': {'hidden_size': 1024, 'intermediate_size': 2816, 'num_attention_heads': 16,
                                'patch_size': 14, 'downsample_ratio': 3},
              'text_config': {'hidden_size': 5120}}
    (tmp_path / 'config.json').write_text(__import__('json').dumps(config))
    sentinel = torch.empty(0)

    class Model:
        image_start = image_end = image_newline = sentinel
    fake = Model()
    # 仅模拟权重与 FA3 加载，真实后端构造须选择已编译的 Tensor 算子模块。
    monkeypatch.setattr(model, '_load_vision_state_dict', lambda _: {})
    monkeypatch.setattr(model, 'load_vision_encoder', lambda *_: fake)
    monkeypatch.setattr(backend, '_load_fa3', lambda: None)
    monkeypatch.setattr(sys.modules[type(fake).__module__], '_vision_cos_sin', model._vision_cos_sin, raising=False)
    actor = backend.VisionBackend(tmp_path)
    assert actor._kernels is ops and actor.encode_rgb([]) == []


def test_swiglu_rejects_contiguous_misaligned_storage_offset(cuda):
    torch, ops, _ = cuda
    base = torch.zeros(17, device='cuda', dtype=torch.bfloat16)
    features = base[1:].reshape(1, 16)
    assert features.is_contiguous() and features.data_ptr() % 16 == 2
    with pytest.raises(RuntimeError, match='16-byte alignment'):
        ops.swiglu(features)
    torch.cuda.synchronize()


@pytest.mark.parametrize('descriptor, maximum, message', [
    ([0, 0, 14, 7], 588, 'divisible by 14'),
    ([0, 0, 0, 14], 588, 'divisible by 14'),
    ([0, 0, 28, 28], 588, 'max_elements'),
    ([2352, 0, 28, 28], 2352, 'offsets'),
    ([0, -1, 28, 28], 2352, 'offsets'),
    ([0, 0, 14, 14], 2352, 'complete buffers'),
])
def test_pixels_rejects_invalid_cpu_descriptors_before_launch(cuda, descriptor, maximum, message):
    torch, ops, _ = cuda
    rgb = torch.zeros(2352, device='cuda', dtype=torch.uint8)
    out = torch.full((4, 3, 14, 14), 7, device='cuda', dtype=torch.bfloat16)
    desc = torch.tensor([descriptor], dtype=torch.int64)
    with pytest.raises(RuntimeError, match=message):
        ops.pixels(rgb, desc, out, maximum)
    torch.cuda.synchronize()
    assert torch.all(out == 7)


def test_pixels_rejects_device_descriptors(cuda):
    torch, ops, _ = cuda
    rgb = torch.zeros(588, device='cuda', dtype=torch.uint8)
    out = torch.empty((1, 3, 14, 14), device='cuda', dtype=torch.bfloat16)
    desc = torch.tensor([[0, 0, 14, 14]], device='cuda')
    with pytest.raises(RuntimeError, match='CPU int64'):
        ops.pixels(rgb, desc, out, 588)


def test_pixels_matches_cpu_reference_for_all_uint8_values(cuda):
    torch, ops, _ = cuda
    rgb = torch.arange(2352, dtype=torch.int32).to(torch.uint8)
    reference = ((rgb.reshape(28, 28, 3).float().permute(2, 0, 1) / 255 - 0.5) / 0.5).to(torch.bfloat16)
    reference = reference.reshape(3, 2, 14, 2, 14).permute(1, 3, 0, 2, 4).reshape(4, 3, 14, 14)
    desc = torch.tensor([[0, 0, 28, 28]], dtype=torch.int64)
    output = torch.empty_like(reference, device='cuda')
    ops.pixels(rgb.cuda(), desc, output, 2352)
    assert torch.equal(output.cpu(), reference)


def test_rms_and_swiglu_preserve_bf16_subnormals(cuda):
    torch, ops, _ = cuda
    features = torch.full((1, 1024), 2.0 ** -133, device='cuda', dtype=torch.bfloat16)
    weight = torch.ones(1024, device='cuda')
    normalized = features.float()
    normalized *= torch.rsqrt(normalized.square().mean(-1, keepdim=True) + 1e-6)
    assert torch.equal(ops.rms(features, weight), normalized.to(torch.bfloat16))
    features = torch.cat((features, torch.ones_like(features)), dim=1)
    assert torch.equal(ops.swiglu(features), torch.nn.functional.silu(features[:, :1024]))


@pytest.mark.parametrize('shape', [(14, 7, 3), (14, 14, 4)])
def test_backend_rejects_invalid_rgb_before_packing(shape):
    import numpy as np
    actor = backend.VisionBackend.__new__(backend.VisionBackend)
    with pytest.raises(ValueError, match='Vision'):
        actor.encode_rgb([np.zeros(shape, dtype=np.uint8)])


def test_pixels_uses_current_stream_with_pinned_cpu_descriptors(cuda):
    torch, ops, _ = cuda
    stream = torch.cuda.Stream()
    descriptor = torch.tensor([[0, 0, 14, 14]], dtype=torch.int64, pin_memory=True)
    with torch.cuda.stream(stream):
        rgb = torch.full((588,), 255, device='cuda', dtype=torch.uint8)
        output = torch.empty((1, 3, 14, 14), device='cuda', dtype=torch.bfloat16)
        ops.pixels(rgb, descriptor, output, 588)
        copied = output.clone()
    stream.synchronize()
    assert torch.all(copied == 1)
