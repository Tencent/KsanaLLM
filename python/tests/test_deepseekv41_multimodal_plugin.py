# Copyright 2026 Tencent Inc.  All rights reserved.

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

PLUGIN_DIR = Path(__file__).parents[1] / "ksana_plugin" / "deepseek_v41"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, PLUGIN_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


image_processing = load_module("deepseek_v41_image_processing", "image_processing.py")
modeling = load_module("deepseek_v41_modeling", "modeling.py")


def load_plugin_module():
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    return load_module("deepseek_v41_plugin", "ksana_plugin.py")


def vision_config():
    return SimpleNamespace(
        patch_size=14,
        hidden_size=16,
        num_attention_heads=4,
        intermediate_size=24,
        num_hidden_layers=2,
        rope_theta=10000,
        downsample_ratio=3,
        max_image_tokens=1024,
        min_pixels=295936,
        max_wh_ratio=None,
    )


def test_image_span_layout():
    types = image_processing.image_token_types(2, 3)
    assert types.tolist() == [
        image_processing.IMAGE_START,
        image_processing.IMAGE,
        image_processing.IMAGE,
        image_processing.IMAGE,
        image_processing.IMAGE_NEW_LINE,
        image_processing.IMAGE,
        image_processing.IMAGE,
        image_processing.IMAGE,
        image_processing.IMAGE_NEW_LINE,
        image_processing.IMAGE_END,
    ]
    assert len(types) == image_processing.num_image_tokens(2, 3)


@pytest.mark.parametrize("width,height", [(64, 64), (512, 512), (4096, 512)])
def test_resize_respects_token_budget(width, height):
    n_llm_h, n_llm_w, padded_h, padded_w = image_processing.plan_image_grid(
        width, height, vision_config()
    )
    assert padded_h % 14 == 0
    assert padded_w % 14 == 0
    assert image_processing.num_image_tokens(n_llm_h, n_llm_w) <= 1024


def test_vision_encoder_shapes():
    config = vision_config()
    model = modeling.DeepSeekV41VisionEncoder(config, text_hidden_size=32)
    patches = torch.randn(6, 3, 14, 14)
    output = model(patches, 2, 3)
    assert output.shape == (1, 32)


def test_vision_encoder_rejects_wrong_grid():
    config = vision_config()
    model = modeling.DeepSeekV41VisionEncoder(config, text_hidden_size=32)
    with pytest.raises(ValueError, match="Patch count"):
        model(torch.randn(5, 3, 14, 14), 2, 3)


def test_openai_protocol_accepts_numeric_reasoning_effort():
    from openaiapi.openai_protocol import ChatCompletionRequest

    request = ChatCompletionRequest(
        model="deepseek-v4.1",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=73,
    )
    assert request.reasoning_effort == 73


def test_plugin_expands_adapter_tokens_without_reencoding(monkeypatch):
    plugin_module = load_plugin_module()
    plugin = plugin_module.KsanaPlugin.__new__(plugin_module.KsanaPlugin)
    plugin.image_token_id = 129264
    plugin.vision_config = vision_config()

    types = image_processing.image_token_types(1, 2)
    monkeypatch.setattr(
        plugin_module,
        "load_image",
        lambda record, config: (torch.zeros(6, 3, 14, 14), 2, 3, 1, 2),
    )
    ksana_input = SimpleNamespace(input_tokens=[10, plugin.image_token_id, 20])
    encode_input, context = plugin.preprocess_before_encode(
        ksana_python_input=ksana_input,
        multimodal_data={"images": [{"data": b"unused"}]},
    )

    assert context["input_tokens"] == [10] + [plugin.image_token_id] * len(types) + [20]
    assert context["images"][0]["start"] == 1
    assert context["images"][0]["content_hash"] is None
    assert encode_input["image_grids"].tolist() == [[2, 3]]


def _stub_vision_weights(plugin):
    plugin.precision = torch.float32
    plugin.text_hidden_size = 4
    plugin.image_start = torch.ones(4)
    plugin.image_end = torch.ones(4) * 2
    plugin.image_newline = torch.ones(4) * 3


def test_prefix_cache_rewrites_each_image_span(monkeypatch):
    plugin_module = load_plugin_module()
    mm_prefix = load_module("mm_prefix_cache_for_v41", "../mm_prefix_cache.py")
    plugin = plugin_module.KsanaPlugin.__new__(plugin_module.KsanaPlugin)
    plugin.image_token_id = 129264
    plugin.vision_config = vision_config()
    _stub_vision_weights(plugin)
    monkeypatch.setattr(
        plugin_module,
        "load_image",
        lambda record, config: (torch.zeros(6, 3, 14, 14), 2, 3, 1, 2),
    )

    image_a = b"image-a"
    image_b = b"image-b-different"
    span = image_processing.num_image_tokens(1, 2)
    ksana_input = SimpleNamespace(
        input_tokens=[
            10,
            plugin.image_token_id,
            20,
            plugin.image_token_id,
            30,
        ],
        input_refit_embedding=SimpleNamespace(),
    )
    _, context = plugin.preprocess_before_encode(
        ksana_python_input=ksana_input,
        multimodal_data={"images": [{"data": image_a}, {"data": image_b}]},
        enable_mm_prefix_cache=True,
    )
    feature = torch.zeros(2, 4)
    plugin.preprocess_after_encode(
        {"image_embeds": [feature, feature.clone()]},
        context,
        ksana_python_input=ksana_input,
        enable_mm_prefix_cache=True,
    )

    pad_a = mm_prefix.pad_value(mm_prefix.content_hash_from_bytes(image_a))
    pad_b = mm_prefix.pad_value(mm_prefix.content_hash_from_bytes(image_b))
    tokens = ksana_input.input_tokens
    assert tokens[0] == 10
    assert tokens[1 : 1 + span] == [pad_a] * span
    assert tokens[1 + span] == 20
    second = 2 + span
    assert tokens[second : second + span] == [pad_b] * span
    assert tokens[second + span] == 30
    assert pad_a != pad_b
    assert ksana_input.input_refit_embedding.pos == [1, second]
