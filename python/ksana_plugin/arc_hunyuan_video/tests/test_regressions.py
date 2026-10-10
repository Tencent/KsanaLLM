# Copyright 2026 Tencent Inc. All rights reserved.
"""CPU regressions; media decoders and the heavyweight HF encoders are mocked.

Run with: python -m pytest python/ksana_plugin/arc_hunyuan_video/tests
Requires torch, numpy, pytest and pyyaml, but no CUDA or model weights.
"""

import importlib.util
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


PLUGIN_DIR = Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules(monkeypatch):
    """Import actual plugin code while isolating optional external services."""
    monkeypatch.setenv("KLLM_DISABLE_SGL_ATTN", "1")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    dependencies = {
        "cv2": {},
        "librosa": {"load": Mock()},
        "audioread": {"DecodeError": type("DecodeError", (Exception,), {}),
                      "NoBackendError": type("NoBackendError", (Exception,), {})},
        "soundfile": {"SoundFileError": type("SoundFileError", (Exception,), {})},
        "PIL": {name: Mock() for name in ("Image", "ImageDraw", "ImageFont")},
        "decord": {"VideoReader": Mock(), "cpu": Mock()},
        "transformers": {
            name: Mock() for name in (
                "WhisperFeatureExtractor", "AutoConfig", "ARCHunyuanVideoProcessor",
                "PretrainedConfig", "ARCHunyuanVideoAudioEncoder",
            )
        },
        "transformers.modeling_utils": {"no_init_weights": Mock()},
        "safetensors": {},
        "safetensors.torch": {"load_file": Mock()},
        "plugin_utils": {"free_cache": Mock()},
        "ksana_encoder": {},
        "ksana_encoder.encoder_client": {"EncoderClient": Mock()},
    }
    for name, attributes in dependencies.items():
        dependency = ModuleType(name)
        dependency.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, dependency)
    modeling = _load_module("arc_test_modeling", PLUGIN_DIR / "modeling.py")
    monkeypatch.setitem(sys.modules, "arc_hunyuan_video.modeling", modeling)
    plugin = _load_module("arc_test_plugin", PLUGIN_DIR / "ksana_plugin.py")
    return plugin, modeling


@pytest.fixture
def plugin(modules):
    instance = modules[0].KsanaPlugin.__new__(modules[0].KsanaPlugin)
    instance.vision_config = SimpleNamespace(max_num_frame=150)
    instance.arc_model_version = "V2"
    return instance


@pytest.mark.parametrize("tokens,start,end", [([], 0, None), ([1, 2, 3], 0, None), ([1, 2, 3], 1, 2)])
def test_text_positions_have_native_tensor_layout(plugin, tokens, start, end):
    positions, delta = plugin._get_input_positions_tensor(
        tokens, SimpleNamespace(image_token_id=9, im_start_id=8), [], [], [], start, end,
    )
    expected = torch.arange(len(tokens))[start:end, None].expand(-1, 4)
    torch.testing.assert_close(positions, expected)
    torch.testing.assert_close(delta, torch.tensor([0]))
    assert positions.is_contiguous()


def test_visual_positions_and_context_slice(plugin):
    tokens = [1, 8, 9, 9, 9, 9, 9, 9, 7, 2]
    positions, delta = plugin._get_input_positions_tensor(
        tokens, SimpleNamespace(image_token_id=9, im_start_id=8), [[1, 2, 3]], [], [], 2, 9,
    )
    expected = torch.tensor([
        [2, 2, 2, 2], [3, 0, 0, 0], [4, 1, 0, 0], [5, 2, 0, 0],
        [6, 0, 1, 0], [7, 1, 1, 0], [8, 2, 1, 0],
    ])
    torch.testing.assert_close(positions, expected)
    torch.testing.assert_close(delta, torch.tensor([0]))


@pytest.mark.parametrize("version,frame_count,duration,expected_count,expected_duration", [
    ("V2", 4, 2, 2, 2), ("V1.1", 4, 2, 4, 4), ("V2", 150, 300, 150, 300),
])
def test_coupled_and_decoupled_preprocessing_agree(
    plugin, version, frame_count, duration, expected_count, expected_duration,
):
    plugin.arc_model_version = version
    plugin._load_video_and_audio = Mock(return_value=(torch.zeros(frame_count, 3), [], torch.ones(1), duration))
    plugin._build_prompt = Mock(side_effect=lambda count, *_: f"frames={count}")
    plugin.encode = Mock(return_value={"embeddings": "encoded"})
    plugin._build_output = Mock(side_effect=lambda *args: args)
    messages = [{"content": [{"type": "text", "text": "question"},
                             {"type": "video_url", "video_url": {"url": "video"}}]}]
    encode_input, context = plugin.preprocess_before_encode(messages=messages)
    result = plugin._preprocess(messages, {})
    assert encode_input["pixel_values"].shape[0] == expected_count
    assert encode_input["duration"] == expected_duration
    actual_input = plugin.encode.call_args.args[0]
    torch.testing.assert_close(actual_input["pixel_values"], encode_input["pixel_values"])
    assert actual_input["duration"] == expected_duration
    assert result == ("encoded", context["prompt"])


def test_parallel_loading_drains_and_reports_both_failures(plugin, caplog):
    barrier = threading.Barrier(2)
    finished = threading.Event()

    def fail_video(_):
        barrier.wait(timeout=5)
        raise ValueError("video decode failed")

    def fail_audio(*_):
        barrier.wait(timeout=5)
        finished.set()
        raise RuntimeError("audio decode failed")

    plugin._load_video_frames = fail_video
    plugin._process_audio = fail_audio
    with ThreadPoolExecutor(max_workers=2) as pool:
        plugin._thread_pool = pool
        with caplog.at_level(logging.WARNING), pytest.raises(ValueError, match="video decode failed"):
            plugin._load_video_and_audio("video", "audio")
        assert finished.is_set()
    assert "audio decode failed" in caplog.text


@pytest.mark.parametrize("audio_error", [False, True])
def test_parallel_loading_success_and_audio_failure(plugin, audio_error):
    plugin._load_video_frames = Mock(return_value=("pixels", [1]))
    plugin._process_audio = Mock(return_value=("audio", 1))
    if audio_error:
        plugin._process_audio.side_effect = RuntimeError("audio failed")
    with ThreadPoolExecutor(max_workers=2) as pool:
        plugin._thread_pool = pool
        if audio_error:
            with pytest.raises(RuntimeError, match="audio failed"):
                plugin._load_video_and_audio("video", "audio")
        else:
            assert plugin._load_video_and_audio("video", "audio") == ("pixels", [1], "audio", 1)


def test_plugin_close_releases_pool_and_is_idempotent(plugin):
    pool = ThreadPoolExecutor(max_workers=2)
    plugin._thread_pool = pool
    assert pool.submit(lambda: 1).result() == 1
    plugin.close()
    plugin.close()
    with pytest.raises(RuntimeError, match="shutdown"):
        pool.submit(lambda: 1)
    pool.shutdown(wait=True)


def test_plugin_finalization_releases_pool(modules):
    instance = modules[0].KsanaPlugin.__new__(modules[0].KsanaPlugin)
    pool = ThreadPoolExecutor(max_workers=2)
    instance._thread_pool = pool
    del instance
    with pytest.raises(RuntimeError, match="shutdown"):
        pool.submit(lambda: 1)


@pytest.mark.parametrize("stage", ["load", "cut"])
def test_audio_programming_errors_do_not_become_silence(plugin, modules, stage):
    if stage == "load":
        modules[0].librosa.load.side_effect = TypeError("invalid decoder input")
    else:
        modules[0].librosa.load.return_value = (np.zeros(16000), 16000)
        plugin._cut_audio = Mock(side_effect=TypeError("invalid decoder input"))
    with pytest.raises(TypeError, match="invalid decoder input"):
        plugin._process_audio("video", None)
    modules[0].VideoReader.assert_not_called()


class _VideoReader:
    def __init__(self, frames, fps):
        self.frames = frames
        self.fps = fps

    def __len__(self):
        return self.frames

    def get_avg_fps(self):
        return self.fps


@pytest.mark.parametrize("frames,fps", [(30, 0), (30, -1), (30, float("nan")), (30, float("inf")), (0, 30)])
def test_invalid_video_metadata_preserves_audio_error(plugin, modules, frames, fps):
    audio_error = OSError("cannot decode audio")
    modules[0].librosa.load.side_effect = audio_error
    modules[0].VideoReader.return_value = _VideoReader(frames, fps)
    with pytest.raises(ValueError, match="Invalid video metadata") as error:
        plugin._process_audio("video", None)
    assert error.value.__cause__ is audio_error


@pytest.mark.parametrize("frames,fps,seconds", [(45, 30, 2), (18000, 30, 300)])
def test_missing_audio_uses_bounded_video_duration(plugin, modules, frames, fps, seconds):
    modules[0].librosa.load.side_effect = OSError("no audio stream")
    modules[0].VideoReader.return_value = _VideoReader(frames, fps)
    plugin._extract_spectrogram = Mock(side_effect=lambda audio, _: audio)
    audio, duration = plugin._process_audio("video", None)
    assert duration == seconds
    assert audio.shape == (16000 * seconds,)
    assert audio.dtype == np.float32
    assert not audio.any()


@pytest.mark.parametrize("duration,tokens", [(1, 112), (3, 112), (6, 112), (6, 100)])
def test_mixed_embeddings_preserve_audio_and_zero_padding(modules, duration, tokens):
    encoder = SimpleNamespace(max_num_frames=3)
    frame_count = min(duration, 3)
    vision = torch.ones(frame_count, tokens, 2)
    audio = torch.arange(duration * 50 * 2, dtype=torch.float32).reshape(1, -1, 2)
    mixed = modules[1].KsanaVideoAudioEncoder.create_mixed_embeddings(encoder, vision, audio, duration)
    grouped = audio.reshape(frame_count, -1, 2)
    torch.testing.assert_close(mixed[:, :grouped.shape[1]], grouped + 1)
    torch.testing.assert_close(mixed[:, grouped.shape[1]:], torch.ones_like(mixed[:, grouped.shape[1]:]))


def test_audio_overflow_is_explicit_and_does_not_silently_trim(modules):
    with pytest.raises(ValueError, match="Audio tokens per frame .* exceed visual tokens"):
        modules[1].KsanaVideoAudioEncoder.create_mixed_embeddings(
            SimpleNamespace(max_num_frames=3), torch.zeros(3, 112, 2), torch.ones(1, 350, 2), 7,
        )


def test_position_interpolation_checks_shape(modules, monkeypatch):
    model = modules[1]
    config = SimpleNamespace(hidden_size=4, max_image_size=64, patch_size=16,
                             max_vit_seq_len=16, force_image_size=32, num_channels=3)
    embeddings = model.KsanaArcHunyuanAnyResEmbeddings(config)
    monkeypatch.setattr(model.F, "interpolate", lambda *_args, **_kwargs: torch.zeros(1, 4, 1, 1))
    with pytest.raises(RuntimeError, match="Position encoding interpolation shape mismatch"):
        embeddings._interpolate_pos_encoding(torch.zeros(1, 4, 4), 32, 32)


def test_index_file_is_closed_when_json_parsing_fails(modules, monkeypatch, tmp_path):
    index = tmp_path / "model.safetensors.index.json"
    index.write_text("{malformed", encoding="utf-8")
    opened = []

    def tracked_open(*args, **kwargs):
        handle = open(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(modules[0], "open", tracked_open, raising=False)
    with pytest.raises(json.JSONDecodeError):
        modules[0].load_state_dict_from_safetensors(str(tmp_path), ["vision_model."])
    assert len(opened) == 1
    assert opened[0].closed


def test_autocast_accepts_an_indexed_device(plugin):
    plugin.device = "cpu:0"
    plugin.config = SimpleNamespace(torch_dtype=torch.float32)
    plugin.mm_encoder = Mock(return_value=torch.ones(1, 2, 4))
    result = plugin._forward_mm_encoder(torch.zeros(1, 3), torch.zeros(1, 3), 1)
    torch.testing.assert_close(result, torch.ones(1, 2, 4))


@pytest.mark.parametrize("overrides,message", [
    ({"num_key_value_heads": 1}, "num_kv_heads == num_heads"),
    ({"use_rotary_pos_emb": True}, "requires no RoPE"),
    ({"use_qk_norm": True}, "requires no RoPE"),
    ({"is_causal": True}, "requires no RoPE"),
])
def test_optimized_attention_rejects_unsupported_configs(modules, overrides, message):
    config = dict(num_attention_heads=2, num_key_value_heads=2, attention_head_dim=4,
                  hidden_size=8, use_rotary_pos_emb=False, use_qk_norm=False, is_causal=False)
    config.update(overrides)
    with pytest.raises(ValueError, match=message):
        modules[1].KsanaArcHunyuanAttention(SimpleNamespace(**config))


@pytest.mark.parametrize("encoder_gpu,expected", [("6", "6"), (None, "2")])
def test_encoder_device_overrides_llm_config(monkeypatch, tmp_path, encoder_gpu, expected):
    utils = _load_module("encoder_test_utils", PLUGIN_DIR.parents[1] / "ksana_encoder" / "utils.py")
    config = tmp_path / "config.yaml"
    config.write_text("model_spec:\n  plugin_model:\n    encoder:\n      llm_gpu: '2'\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["encoder_server.py", "--config_file", str(config)])
    for name in ("CUDA_VISIBLE_DEVICES", "XPU_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "0")
    monkeypatch.delenv("ENCODER_GPU", raising=False)
    if encoder_gpu is not None:
        monkeypatch.setenv("ENCODER_GPU", encoder_gpu)
    utils.pre_configure_cuda()
    # Repeated package initialization must not reset the encoder selection.
    utils.pre_configure_cuda()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == expected
    assert os.environ["XPU_VISIBLE_DEVICES"] == expected
