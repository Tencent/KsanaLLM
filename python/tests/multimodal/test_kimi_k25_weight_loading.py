# Copyright 2026 Tencent Inc. All rights reserved.
import json

import pytest
import torch
from safetensors.torch import save_file

from .test_kimi_k25_moonvit_parity import _load_plugin_modeling


def _model():
    cls = _load_plugin_modeling().KimiK25VisionModel
    return cls(torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 1, bias=False))


@pytest.mark.parametrize('indexed', [False, True])
def test_mixed_shard_reads_only_vision_tensors_once(tmp_path, monkeypatch, indexed):
    """同片的两个视觉前缀不重复打开，也不读取语言权重。"""
    import safetensors
    weights = {'vision_tower.weight': torch.arange(4.).reshape(2, 2),
               'mm_projector.weight': torch.tensor([[7., 9.]]),
               'language_model.weight': torch.ones(128, 128)}
    shard = tmp_path / 'mixed.safetensors'
    save_file(weights, str(shard))
    if indexed:
        (tmp_path / 'model.safetensors.index.json').write_text(
            json.dumps({'weight_map': {name: shard.name for name in weights}}), encoding='utf-8')
    real_open, opened, loaded = safetensors.safe_open, [], []

    class TracedOpen:
        def __init__(self, path, **kwargs):
            opened.append(path)
            self.context = real_open(path, **kwargs)

        def __enter__(self):
            self.handle = self.context.__enter__()
            return self

        def __exit__(self, *args):
            return self.context.__exit__(*args)

        def keys(self):
            return self.handle.keys()

        def get_tensor(self, name):
            assert not name.startswith('language_model.')
            loaded.append(name)
            return self.handle.get_tensor(name)

    monkeypatch.setattr(safetensors, 'safe_open', TracedOpen)
    model = _model().to(torch.bfloat16)
    model.load_weights(str(tmp_path), torch.bfloat16)
    assert opened == [str(shard)]
    assert set(loaded) == {'vision_tower.weight', 'mm_projector.weight'}
    for name, tensor in model.state_dict().items():
        assert tensor.dtype == torch.bfloat16
        torch.testing.assert_close(tensor, weights[name].to(torch.bfloat16))


@pytest.mark.parametrize('kind', ['missing_projector', 'unexpected_key', 'wrong_shape', 'corrupt_shard'])
def test_weight_loading_rejects_incomplete_or_invalid_weights(tmp_path, kind):
    weights = {'vision_tower.weight': torch.ones(2, 2), 'mm_projector.weight': torch.ones(1, 2)}
    if kind == 'missing_projector':
        weights.pop('mm_projector.weight')
    elif kind == 'unexpected_key':
        weights['vision_tower.extra'] = torch.ones(1)
    elif kind == 'wrong_shape':
        weights['vision_tower.weight'] = torch.ones(3, 2)
    shard = tmp_path / 'model.safetensors'
    if kind == 'corrupt_shard':
        from safetensors import SafetensorError
        shard.write_bytes(b'invalid safetensors')
        with pytest.raises(SafetensorError):
            _model().load_weights(str(tmp_path))
    else:
        save_file(weights, str(shard))
        with pytest.raises(RuntimeError):
            _model().load_weights(str(tmp_path))


def test_required_checkpoint_missing_has_nonzero_exit(tmp_path):
    """专用测试缺资源时返回失败退出码，避免根配置的退出钩子掩盖错误。"""
    import os
    import subprocess
    import sys
    from pathlib import Path
    test_dir = Path(__file__).resolve().parent
    environment = dict(os.environ, KSANA_KIMI_K25_CHECKPOINT=str(tmp_path / 'missing'))
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', str(test_dir / 'test_kimi_k25_moonvit_parity.py'),
         '--require-kimi-checkpoint'], env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert 'Kimi checkpoint' in result.stderr and '缺少' in result.stderr
