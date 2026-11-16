# Copyright 2026 Tencent Inc. All rights reserved.
"""六模块迁移的配置、模型隔离和最终视觉输出回归。"""
import io
import json
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
from ksana_encoder.config import EncoderConfig, parse_service_config, resolve_parallelism
from ksana_encoder.model import RGBDecoder, load_adapter, load_model_module
from PIL import Image


def test_config_snapshot_and_cli_preserve_effective_options(tmp_path):
    import yaml
    values = dict(encoder_gpu='4,5', encoder_client='native', model_id='explicit',
                  encoder_context_para_size=2, enable_fast_image_decode=True,
                  cpu_workers=3, max_batch_images=5, max_batch_patches=2048)
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump({'model_spec': {'base_model': {'model_dir': str(tmp_path)},
                                                   'plugin_model': {'encoder': values}}}))
    effective = parse_service_config(['--config_file', str(path), '--cpu-workers', '6',
                                      '--no-enable-fast-image-decode', '--host', '127.0.0.1', '--port', '39000'])
    assert effective.cpu_workers == 6 and not effective.enable_fast_image_decode
    assert effective.max_batch_images == 5 and effective.max_batch_patches == 2048
    assert effective.encoder_data_para_size == 1 and effective.encoder_context_para_size == 2
    assert effective.model_id == 'explicit' and effective.endpoint == 'tcp://127.0.0.1:39000'
    assert EncoderConfig.from_json(effective.to_json()) == effective
    assert parse_service_config(effective.command()[3:]) == effective
    with pytest.raises(FrozenInstanceError):
        effective.cpu_workers = 9
    with pytest.raises(ValueError):
        parse_service_config(['--config-json', effective.to_json(), '--cpu-workers', '8'])


def test_config_accepts_single_integer_gpu_from_yaml(tmp_path):
    assert EncoderConfig(str(tmp_path), 'endpoint', encoder_gpu=4).encoder_gpu == ('4',)


def test_service_endpoint_excludes_host_and_port(tmp_path):
    with pytest.raises(SystemExit):
        parse_service_config(['--model', str(tmp_path), '--gpus', '4', '--endpoint', 'tcp://127.0.0.1:1',
                              '--port', '2'])


@pytest.mark.parametrize('option,value', [('enable_fast_image_decode', 'false'), ('caller_workers', True),
                                          ('encoder_tensor_para_size', 0)])
def test_config_rejects_ambiguous_types(option, value):
    with pytest.raises(ValueError):
        EncoderConfig('/model', 'endpoint', **{option: value})


def test_model_loader_uses_resolved_directory_identity_without_package_initializer(tmp_path):
    first, second = tmp_path / 'first', tmp_path / 'second'
    for directory, label in ((first, 'first'), (second, 'second')):
        directory.mkdir()
        (directory / 'value.py').write_text(f'value={label!r}')
        (directory / 'encoder_adapter.py').write_text('from .value import value\n'
                                                      'class EncoderAdapter:\n'
                                                      '    def __init__(self, model_dir):\n'
                                                      '        self.value=value\n')
    alias = tmp_path / 'alias'
    alias.symlink_to(first, target_is_directory=True)
    assert load_model_module(first, 'encoder_adapter') is load_model_module(alias, 'encoder_adapter')
    assert load_adapter(tmp_path, plugin_dir=first).value == 'first'
    assert load_adapter(tmp_path, plugin_dir=second).value == 'second'
    with pytest.raises(ValueError, match='adapter'):
        load_adapter(tmp_path, plugin_dir=tmp_path)


def test_deepseek_adapter_preserves_pixel_grid_token_and_prefix_rules(tmp_path, monkeypatch):
    from ksana_encoder import utils
    # 此处检查 NVIDIA 的并行组合；昆仑的单卡限制由设备专用测试覆盖。
    monkeypatch.setattr(utils, '_is_xpu_platform', lambda: False)
    model = {'model_type': 'deepseek_v41', 'text_config': {'hidden_size': 5120}, 'image_token_id': 99,
             'vision_config': {'hidden_size': 1024, 'intermediate_size': 2816, 'num_attention_heads': 16,
                               'patch_size': 14, 'downsample_ratio': 3, 'max_image_tokens': 128}}
    (tmp_path / 'config.json').write_text(json.dumps(model))
    adapter = load_adapter(tmp_path)
    processing = __import__(type(adapter).__module__, fromlist=['image_processing']).image_processing
    for size in ((30, 44), (140, 25)):
        buffer = io.BytesIO()
        Image.new('RGB', size, (3, 4, 5)).save(buffer, 'PNG')
        raw = buffer.getvalue()
        plan = adapter.plan(raw)
        import numpy as np
        expected = np.array(processing.resize_rgb(Image.open(io.BytesIO(raw)).convert('RGB'),
                                                  SimpleNamespace(**model['vision_config'])), dtype=np.uint8)
        assert np.array_equal(adapter.prepare(raw, plan, RGBDecoder().decode), expected)
        height, width = plan.wire['llm_height'], plan.wire['llm_width']
        assert plan.tokens == height * (width + 1) + 2
        with pytest.raises(TypeError):
            plan.wire['width'] = 0
        assert adapter.expand([7, 99, 8], [plan]) == ([7] + [99] * plan.tokens + [8], [1])
        tokens, positions = adapter.expand([7, 99, 8], [plan], prefix_cache=True)
        assert len(tokens) == plan.tokens + 2 and positions == [1] and tokens[:1] == [7] and tokens[-1:] == [8]
    adapter.validate_parallel(resolve_parallelism('4,5', context_size=2))
    with pytest.raises(ValueError, match='cannot be combined'):
        adapter.validate_parallel(resolve_parallelism('4,5,6,7', tensor_size=2, context_size=2))


def test_backend_final_spans_preserve_image_vectors_and_row_order(tmp_path, monkeypatch):
    import torch
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'deepseek_v41',
                                                      'text_config': {'hidden_size': 4},
                                                      'image_token_id': 99, 'vision_config': {}}))
    adapter = load_adapter(tmp_path)
    module = __import__(type(adapter).__module__.rsplit('.', 1)[0] + '.vision_backend', fromlist=['VisionBackend'])
    backend = module.VisionBackend.__new__(module.VisionBackend)
    backend.config, backend.local_rank, backend.last_events = adapter.config, 0, {}
    backend.image_start = torch.full((4,), 1, dtype=torch.bfloat16)
    backend.image_end = torch.full((4,), 2, dtype=torch.bfloat16)
    backend.image_newline = torch.full((4,), 3, dtype=torch.bfloat16)
    grids = [(2, 3), (1, 2)]
    features = [torch.arange(height * width * 4).reshape(height * width, 4).to(torch.bfloat16)
                for height, width in grids]
    backend.encode_rgb = lambda _: features
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: None)
    monkeypatch.setattr(torch.cuda, 'Event', lambda **_: SimpleNamespace(record=lambda _: None))
    spans = backend.encode([], [dict(llm_height=height, llm_width=width) for height, width in grids])
    for span, feature, (height, width) in zip(spans, features, grids):
        rows = [backend.image_start[None]]
        for row in feature.reshape(height, width, 4):
            rows.extend([row, backend.image_newline[None]])
        rows.append(backend.image_end[None])
        assert span.is_contiguous() and span.dtype == torch.bfloat16
        assert torch.equal(span, torch.cat(rows))
