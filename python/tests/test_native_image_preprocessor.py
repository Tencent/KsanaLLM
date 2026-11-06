# Copyright 2026 Tencent Inc. All rights reserved.
"""CPU pixel semantics and fallback checks for optional native image decoding."""
import io
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ksana_encoder  # noqa: E402
# 测试先设置源码搜索路径或导入隔离，再加载被测模块。
from ksana_encoder.model import load_model_module  # noqa: E402
from ksana_encoder.model import RGBDecoder, load_adapter  # noqa: E402

load_vision_module = partial(load_model_module,
                             Path(ksana_encoder.__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41')
_processing = load_vision_module('encoder_adapter')
prepare_uint8, vision_config = _processing.prepare_uint8, _processing.vision_config
CONFIG = {'vision_config': {'patch_size': 14, 'downsample_ratio': 3,
                            'max_image_tokens': 256, 'max_wh_ratio': 10}}


@pytest.fixture
def adapter(tmp_path):
    config = dict(CONFIG, model_type='deepseek_v41', text_config={'hidden_size': 8}, image_token_id=99)
    (tmp_path / 'config.json').write_text(json.dumps(config))
    return load_adapter(tmp_path)


def release_pixels(raw, config):
    """独立复现旧插件的 Pillow 处理，避免共用被测缩放实现。"""
    config = vision_config(config)
    with Image.open(io.BytesIO(raw)) as source:
        image = source.convert('RGB')
    _, _, height, width = load_vision_module('image_processing').plan_image_grid(image.width, image.height, config)
    if image.width >= config.max_wh_ratio * image.height:
        image = image.resize((width, height))
    else:
        image = ImageOps.pad(image, (width, height), color=(127, 127, 127))
    return np.array(image, dtype=np.uint8, copy=True)


@pytest.mark.parametrize('fast', [False, True])
@pytest.mark.parametrize('size', [(313, 197), (300, 30), (301, 30), (3, 5)])
def test_resize_pad_equals_release_pixels(adapter, fast, size):
    raw = io.BytesIO()
    rng = np.random.default_rng(7)
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(raw, format='PNG')
    processor = RGBDecoder(fast_decode=fast)
    expected = release_pixels(raw.getvalue(), CONFIG)
    assert np.array_equal(adapter.prepare(raw.getvalue(), None, processor.decode), expected)
    assert np.array_equal(prepare_uint8(raw.getvalue(), CONFIG), expected)


@pytest.mark.parametrize('mode,fmt', [('CMYK', 'JPEG'), ('P', 'GIF'), ('P', 'PNG')])
def test_unsupported_codec_conversion_uses_pillow(adapter, mode, fmt):
    raw = io.BytesIO()
    Image.new('RGB', (77, 53), (33, 90, 210)).convert(mode).save(raw, format=fmt)
    processor = RGBDecoder(fast_decode=True)
    metrics = {}
    out = adapter.prepare(raw.getvalue(), None, lambda data: processor.decode(data, metrics))
    assert metrics['decode_path'] == 'pillow'
    assert np.array_equal(out, prepare_uint8(raw.getvalue(), CONFIG))


def test_failed_optional_decoder_uses_original_conversion(adapter):
    raw = io.BytesIO()
    Image.new('RGB', (77, 53), (33, 90, 210)).save(raw, format='PNG')
    processor = RGBDecoder()

    class Decoder:
        IMREAD_UNCHANGED = -1

        def imdecode(self, *_):
            return None
    processor.opencv = Decoder()
    metrics = {}
    assert np.array_equal(adapter.prepare(raw.getvalue(), None, lambda data: processor.decode(data, metrics)),
                          prepare_uint8(raw.getvalue(), CONFIG))
    assert metrics['decode_path'] == 'pillow'


@pytest.mark.parametrize('fast', [False, True])
def test_bad_input_rejected(adapter, fast):
    processor = RGBDecoder(fast_decode=fast)
    with pytest.raises(Exception):
        adapter.prepare(b'not-an-image', None, processor.decode)


def test_missing_opencv_keeps_pillow_support(adapter, monkeypatch):
    import builtins
    original_import = builtins.__import__

    def without_opencv(name, *args, **kwargs):
        if name == 'cv2':
            raise ImportError('optional dependency unavailable')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_opencv)
    processor = RGBDecoder(fast_decode=True)
    assert processor.opencv is None
    raw = io.BytesIO()
    Image.new('RGB', (77, 53), (33, 90, 210)).save(raw, format='PNG')
    metrics = {}
    output = adapter.prepare(raw.getvalue(), None, lambda data: processor.decode(data, metrics))
    assert metrics['decode_path'] == 'pillow'
    assert np.array_equal(output, prepare_uint8(raw.getvalue(), CONFIG))
