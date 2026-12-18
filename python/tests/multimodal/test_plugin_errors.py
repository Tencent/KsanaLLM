# Copyright 2026 Tencent Inc. All rights reserved.

import contextlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml

from .utils import PythonInput, load_engine_modules, load_kimi_plugin


@pytest.fixture
def modules(monkeypatch):
    from libtorch_serving import EmbeddingStore
    plugin, engine, package_name = load_engine_modules(monkeypatch)
    plugin.EmbeddingStore = EmbeddingStore
    monkeypatch.setattr(plugin.torch.cuda, "Stream", lambda: object())
    monkeypatch.setattr(plugin.torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    yield plugin, engine
    for pool in (engine.plugin_executor, engine.submit_executor, engine.engine_wait_executor):
        pool.shutdown(wait=True)
    for name in list(sys.modules):
        if name.startswith(f"{package_name}."):
            del sys.modules[name]


class FailingPlugin:
    def __init__(self, stage, error):
        self.stage = stage
        self.error = error
        self.calls = []

    def _run(self, stage):
        self.calls.append(stage)
        if self.stage == stage:
            raise self.error

    def preprocess(self, **kwargs):
        self._run("coupled")

    def preprocess_before_encode(self, **kwargs):
        self._run("before")
        return {"media": True}, {}

    def encode(self, encode_input):
        self._run("encode")
        return None if self.stage == "encode_none" else {"embeddings": []}

    def preprocess_after_encode(self, **kwargs):
        self._run("after")


def make_manager(plugin_module, plugin, decoupled, plugin_name="legacy"):
    manager = plugin_module.KsanaPlugin.__new__(plugin_module.KsanaPlugin)
    manager._ksana_plugin = [plugin]
    manager._native_encoder = None
    manager._plugin_name = plugin_name
    manager._strict_errors = plugin_name == "kimi_k25"
    manager.streams = [object()]
    manager._thread_pool = ThreadPoolExecutor(1)
    manager._encoder_pool = ThreadPoolExecutor(1) if decoupled else None
    manager.preprocess_router = plugin_module.SimplePluginRouter(1)
    manager._supports_decoupled = decoupled
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["preprocess_before_encode", "encode", "preprocess_after_encode"])
@pytest.mark.parametrize("streamer", [False, True])
async def test_kimi_stage_failure_prevents_native_submission(modules, stage, streamer):
    plugin_module, engine_module = modules
    plugin = load_kimi_plugin().KsanaPlugin.__new__(load_kimi_plugin().KsanaPlugin)
    plugin.preprocess_before_encode = Mock(return_value=({}, {}))
    plugin.encode = Mock(return_value={})
    plugin.preprocess_after_encode = Mock()
    getattr(plugin, stage).side_effect = RuntimeError(f"{stage} failed")
    manager = make_manager(plugin_module, plugin, False, plugin_name="kimi_k25")
    engine = engine_module.KsanaLLMEngine.__new__(engine_module.KsanaLLMEngine)
    engine._ksana_plugin = manager
    engine._enable_mm_prefix_cache = False
    engine.pre_post_processor = SimpleNamespace(
        get_stop_token_ids=lambda: [], get_tokenizer_stop_token_ids=lambda: None,
    )
    native_call = Mock()
    engine._serving = SimpleNamespace(generate=native_call, generate_streaming=native_call)
    request = {"messages": [{"role": "user", "content": "hello"}], "sampling_config": {}}
    try:
        with pytest.raises(RuntimeError, match=f"{stage} failed"):
            await engine.generate(request_dict=request, streamer=streamer)
        native_call.assert_not_called()
        getattr(plugin, stage).assert_called_once()
    finally:
        manager.__del__()


@pytest.mark.parametrize("stage", ["coupled", "before", "encode", "after", "encode_none"])
def test_other_plugins_retain_error_tolerance(modules, stage):
    plugin_module, _ = modules
    plugin = FailingPlugin(stage, RuntimeError("legacy"))
    manager = make_manager(plugin_module, plugin, stage != "coupled")
    try:
        input_data = PythonInput()
        input_data.input_tokens = [1, 2]
        manager.preprocess(input_data, messages=[])
        assert input_data.input_tokens == [1, 2]
    finally:
        manager.__del__()


def test_legacy_encoder_preserves_prefix_error_tolerance(modules):
    plugin_module, _ = modules
    error = plugin_module._mm_prefix_mod.MmPrefixCacheError("legacy encoder")
    plugin = FailingPlugin("encode", error)
    manager = make_manager(plugin_module, plugin, decoupled=True)
    try:
        assert manager._encode_remote(0, {}, None) is None
    finally:
        manager.__del__()


@pytest.mark.parametrize("encoder_url", [[], ["tcp://encoder"]])
def test_kimi_remote_encoder_fails_before_resources(modules, encoder_url, monkeypatch):
    plugin_module, _ = modules
    stream = Mock(side_effect=AssertionError("must fail before CUDA resources"))
    monkeypatch.setattr(plugin_module.torch.cuda, "Stream", stream)
    config = plugin_module.PluginConfig(plugin_name="kimi_k25", encoder_url=encoder_url)
    with pytest.raises(ValueError, match="local vision encoding"):
        plugin_module.KsanaPlugin(config)
    stream.assert_not_called()


def test_explicit_kimi_plugin_missing_is_startup_error(modules, monkeypatch):
    plugin_module, _ = modules
    monkeypatch.setattr(plugin_module.KsanaPlugin, "search_plugin_path", lambda *args: None)
    with pytest.raises(ImportError, match="plugin was not found"):
        plugin_module.KsanaPlugin(plugin_module.PluginConfig(plugin_name="kimi_k25"))
    manager = plugin_module.KsanaPlugin(plugin_module.PluginConfig(plugin_name="text_only"))
    assert manager._ksana_plugin is None


@pytest.mark.parametrize("body", ["raise ImportError('missing dependency')", "class OtherPlugin: pass"])
def test_kimi_module_load_error_is_not_silenced(modules, tmp_path, body):
    plugin_module, _ = modules
    path = tmp_path / "ksana_plugin.py"
    path.write_text(body, encoding="utf-8")
    write_vision_index(tmp_path)
    config_path = tmp_path / "serving.yaml"
    config_path.write_text("setting: {}\n", encoding="utf-8")
    with pytest.raises(ImportError):
        plugin_module.KsanaPlugin(plugin_module.PluginConfig(
            model_dir=str(tmp_path), plugin_name="kimi_k25", config_file=str(config_path)))
    assert plugin_module.KsanaPlugin.load_plugin(str(path)) is None


@pytest.mark.parametrize("plugin_name,raises", [("kimi_k25", True), ("legacy", False)])
def test_initialization_error_remains_scoped_to_kimi(modules, tmp_path, plugin_name, raises):
    plugin_module, _ = modules
    path = tmp_path / "ksana_plugin.py"
    path.write_text(
        "class KsanaPlugin:\n"
        "    def init_plugin(self, **kwargs):\n"
        "        raise RuntimeError('vision weights missing')\n",
        encoding="utf-8",
    )
    write_vision_index(tmp_path)
    config_path = tmp_path / "serving.yaml"
    config_path.write_text("setting: {}\n", encoding="utf-8")
    config = plugin_module.PluginConfig(
        model_dir=str(tmp_path), plugin_name=plugin_name, config_file=str(config_path))
    if raises:
        with pytest.raises(RuntimeError, match="vision weights missing"):
            plugin_module.KsanaPlugin(config)
    else:
        manager = plugin_module.KsanaPlugin(config)
        assert manager._ksana_plugin is None
        manager.__del__()


def test_engine_forwards_optional_template_options(modules):
    _, engine_module = modules
    engine = engine_module.KsanaLLMEngine.__new__(engine_module.KsanaLLMEngine)
    engine._enable_mm_prefix_cache = True
    engine.pre_post_processor = SimpleNamespace(
        get_stop_token_ids=lambda: [], get_tokenizer_stop_token_ids=lambda: None,
    )
    options = {"template_kwargs": {"tools": [{"name": "calculator"}]}, "add_special_tokens": False}
    input_data, _, plugin_kwargs = engine._build_python_input(
        {"input_tokens": [1], "chat_template_options": options},
        engine._build_generator_config({}),
    )
    assert plugin_kwargs["chat_template_options"] is options
    assert input_data.input_tokens == [1]


def write_local_config(tmp_path, section=None, values=None):
    config = {"setting": {"batch_scheduler": {}},
              "model_spec": {"base_model": {"model_dir": str(tmp_path)}}}
    if section:
        target = config
        for part in section.split('.'):
            target = target.setdefault(part, {})
        target.update(values)
    path = tmp_path / "serving.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_non_kimi_constructor_retains_existing_config_policy(modules, tmp_path, monkeypatch):
    plugin, engine = modules
    path = write_local_config(tmp_path, 'setting.batch_scheduler', {'enable_auto_prefix_cache': True})
    native = Mock(return_value=SimpleNamespace(endpoint_config=SimpleNamespace(),
                                             create_embedding_store=lambda capacity, enable_cache: object()))
    monkeypatch.setattr(engine.libtorch_serving, 'Serving', native, raising=False)
    monkeypatch.setattr(engine, 'KsanaPlugin', lambda config: object())
    engine.KsanaLLMEngine(str(path), plugin.PluginConfig(plugin_name='legacy'), engine.EndpointConfig(),
                          SimpleNamespace(inner_tokenizer=SimpleNamespace()), enable_auto_prefix_cache=True)
    native.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [1, 2, 3])
@pytest.mark.parametrize("cache_enabled", [False, True])
async def test_small_image_refit_reaches_native_and_reuses_embedding_cache(
        modules, tmp_path, monkeypatch, length, cache_enabled):
    plugin_module, engine_module = modules
    from .utils import load_kimi_plugin
    plugin = load_kimi_plugin().KsanaPlugin.__new__(load_kimi_plugin().KsanaPlugin)
    plugin.precision = torch.bfloat16
    plugin.text_hidden_size = 8
    plugin.device = torch.device("cpu")
    plugin.model_path = str(tmp_path)
    plugin.media_placeholder_token_id = 163605
    plugin.cache_hits = plugin.cache_misses = 0
    plugin._cache_metrics_lock = threading.Lock()
    plugin.embedding_store = plugin_module.EmbeddingStore(4096) if cache_enabled else None
    pixels = torch.arange(4 * length, dtype=torch.bfloat16).reshape(-1, 1)
    grid = torch.tensor([1, 2, 2 * length])
    encode_input = {"pixel_values": pixels, "grid_thws": grid.unsqueeze(0),
                    "media_cache_keys": [plugin._build_media_cache_key(pixels, grid)]}
    encoder = Mock(return_value=torch.ones(length, 8, dtype=torch.bfloat16))
    plugin._encode_uncached = encoder
    submitted = []

    class Manager(plugin_module.KsanaPlugin):
        def __init__(self):
            self._native_encoder = None

        def preprocess(self, native_input, **kwargs):
            assert kwargs["enable_mm_prefix_cache"] is False
            tokens, starts = plugin._expand_media_pads([1] * 63 + [163605, 2], [length])
            output = plugin.encode(encode_input)
            plugin._write_to_ksana_input(native_input, tokens, starts,
                                         plugin._scatter_embeds(output, starts, [length]), [])

        def postprocess(self, *args):
            pass

    def generate(native_input, context):
        submitted.append(native_input)
        return SimpleNamespace(OK=lambda: True), SimpleNamespace(output_tokens=[[42]])

    native_ctor = Mock(return_value=SimpleNamespace(endpoint_config=SimpleNamespace(), generate=generate,
                                                   create_embedding_store=lambda capacity, enable_cache: object()))
    monkeypatch.setattr(engine_module.libtorch_serving, "Serving", native_ctor, raising=False)
    monkeypatch.setattr(engine_module, "KsanaPlugin", lambda config: Manager())
    processor = SimpleNamespace(inner_tokenizer=SimpleNamespace(),
                                get_stop_token_ids=lambda: [], get_tokenizer_stop_token_ids=lambda: None)
    path = write_local_config(tmp_path)
    path.chmod(0o444)
    before = path.read_bytes()
    engine = engine_module.KsanaLLMEngine(str(path), plugin_module.PluginConfig(plugin_name="kimi_k25"),
                                          engine_module.EndpointConfig(access_log=False), processor)
    for _ in range(2):
        await engine.generate({"messages": [], "sampling_config": {}})
    native_ctor.assert_called_once()
    assert len(submitted) == 2
    assert encoder.call_count == (1 if cache_enabled else 2)
    assert path.read_bytes() == before
    for native_input in submitted:
        assert len(native_input.input_tokens) == 64 + length
        assert native_input.input_refit_embedding.pos == [63]
        assert native_input.input_refit_embedding.embedding_tensors[0].shape == (length, 8)
        assert not hasattr(native_input, "kv_cache_shareable_token_num")


@pytest.mark.parametrize("requires_postprocess, submitted", [(False, False), (True, True), (None, True)])
def test_postprocess_skips_plugin_pool_only_when_plugin_opts_out(modules, requires_postprocess, submitted):
    plugin_module, _ = modules
    plugin = SimpleNamespace(postprocess=Mock())
    if requires_postprocess is not None:
        plugin.requires_postprocess = requires_postprocess
    manager = make_manager(plugin_module, plugin, decoupled=False)
    manager.postprocess_router = plugin_module.SimplePluginRouter(1)
    manager.postprocess(PythonInput(), SimpleNamespace())
    assert plugin.postprocess.called is submitted


def test_kimi_plugin_opts_out_of_postprocess():
    assert load_kimi_plugin().KsanaPlugin.requires_postprocess is False


@pytest.mark.parametrize("concurrent", [True, False])
def test_concurrent_plugin_preprocesses_on_the_caller_thread(modules, concurrent):
    plugin_module, _ = modules
    threads = []
    plugin = SimpleNamespace(preprocess=lambda **kwargs: threads.append(threading.current_thread()))
    if concurrent:
        plugin.concurrent_preprocess = True
    manager = make_manager(plugin_module, plugin, decoupled=False, plugin_name="kimi_k25")
    manager._preprocess_dispatch(PythonInput(), messages=[])
    assert (threads == [threading.current_thread()]) is concurrent


def test_kimi_plugin_preprocesses_concurrently():
    assert load_kimi_plugin().KsanaPlugin.concurrent_preprocess is True


def write_vision_index(directory, names=None):
    if names is None:
        names = ["vision_tower.weight", "mm_projector.weight"]
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors" for name in names}}), encoding="utf-8"
    )


@pytest.mark.parametrize("names", [
    ["model.embed_tokens.weight"], ["vision_tower.weight"], ["mm_projector.weight"], [],
])
def test_text_checkpoint_skips_plugin_import_and_cuda(modules, tmp_path, monkeypatch, names):
    plugin_module, _ = modules
    write_vision_index(tmp_path, names)
    # Light exports retain this config block despite having no vision tensors.
    (tmp_path / "config.json").write_text('{"vision_config": {"hidden_size": 8}}', encoding="utf-8")
    stream = Mock(side_effect=AssertionError("text-only startup must not allocate CUDA resources"))
    load = Mock(side_effect=AssertionError("text-only startup must not import the vision plugin"))
    monkeypatch.setattr(plugin_module.torch.cuda, "Stream", stream)
    monkeypatch.setattr(plugin_module.KsanaPlugin, "load_plugin", load)
    manager = plugin_module.KsanaPlugin(plugin_module.PluginConfig(
        model_dir=str(tmp_path), plugin_name="kimi_k25"))
    assert manager._ksana_plugin is None
    data = PythonInput()
    data.input_tokens = [1, 2]
    manager.preprocess(data, messages=[{"role": "user", "content": "hello"}])
    manager.preprocess(data, prompt="hello", multimodal_data={"images": []})
    manager.preprocess(data, messages=[{"role": "user", "content": "hello"}],
                       chat_template_options={"tools": [{"parameters": {"properties": {"image": {}}}}]})
    manager.postprocess(data, SimpleNamespace())
    assert data.input_tokens == [1, 2]
    stream.assert_not_called()
    load.assert_not_called()


@pytest.mark.parametrize("media", [
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "unused"}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "unused"}}]}]},
    {"multimodal_data": {"images": ["unused"]}},
])
@pytest.mark.asyncio
@pytest.mark.parametrize("streamer", [False, True])
async def test_text_checkpoint_rejects_media_before_native_submission(modules, tmp_path, monkeypatch, media, streamer):
    plugin_module, engine_module = modules
    write_vision_index(tmp_path, ["model.embed_tokens.weight"])
    manager = plugin_module.KsanaPlugin(plugin_module.PluginConfig(
        model_dir=str(tmp_path), plugin_name="kimi_k25"))
    resolve = Mock(side_effect=AssertionError("media must be rejected before download"))
    monkeypatch.setattr(plugin_module.ResourceManager, "resolve", resolve)
    engine = engine_module.KsanaLLMEngine.__new__(engine_module.KsanaLLMEngine)
    engine._ksana_plugin = manager
    engine._enable_mm_prefix_cache = False
    engine.pre_post_processor = SimpleNamespace(
        get_stop_token_ids=lambda: [], get_tokenizer_stop_token_ids=lambda: None,
    )
    native_call = Mock()
    engine._serving = SimpleNamespace(generate=native_call, generate_streaming=native_call)
    with pytest.raises(ValueError, match="vision plugin is disabled"):
        await engine.generate(request_dict={"input_tokens": [1], **media}, streamer=streamer)
    native_call.assert_not_called()
    resolve.assert_not_called()


@pytest.mark.parametrize("vision", [False, True])
def test_unsharded_checkpoint_inspects_headers_only(modules, tmp_path, vision, monkeypatch):
    from safetensors.torch import save_file

    plugin_module, _ = modules
    names = ["vision_tower.weight", "mm_projector.weight"] if vision else ["model.embed_tokens.weight"]
    save_file({name: torch.ones(1) for name in names}, str(tmp_path / "model.safetensors"))
    initialized = SimpleNamespace(init_plugin=Mock())
    load = Mock(return_value=initialized)
    monkeypatch.setattr(plugin_module.KsanaPlugin, "load_plugin", load)
    manager = plugin_module.KsanaPlugin(plugin_module.PluginConfig(
        model_dir=str(tmp_path), plugin_name="kimi_k25"))
    try:
        assert (manager._ksana_plugin is not None) is vision
        assert initialized.init_plugin.called is vision
    finally:
        manager.__del__()


def test_vision_checkpoint_initializes_plugin_normally(modules, tmp_path, monkeypatch):
    plugin_module, _ = modules
    write_vision_index(tmp_path)
    initialized = SimpleNamespace(init_plugin=Mock())
    load = Mock(return_value=initialized)
    monkeypatch.setattr(plugin_module.KsanaPlugin, "load_plugin", load)
    manager = plugin_module.KsanaPlugin(plugin_module.PluginConfig(
        model_dir=str(tmp_path), plugin_name="kimi_k25"))
    try:
        assert manager._ksana_plugin == [initialized]
        initialized.init_plugin.assert_called_once()
        assert initialized.init_plugin.call_args.kwargs["model_path"] == str(tmp_path)
    finally:
        manager.__del__()


@pytest.mark.parametrize("index", ["{", "{}", '{"weight_map": []}', '{"weight_map": {"vision_tower.weight": 3}}'])
def test_corrupt_kimi_index_fails_before_plugin_import_and_cuda(modules, tmp_path, monkeypatch, index):
    plugin_module, _ = modules
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(index, encoding="utf-8")
    stream, load = Mock(), Mock()
    monkeypatch.setattr(plugin_module.torch.cuda, "Stream", stream)
    monkeypatch.setattr(plugin_module.KsanaPlugin, "load_plugin", load)
    with pytest.raises(ValueError, match="Invalid Kimi weight index") as error:
        plugin_module.KsanaPlugin(plugin_module.PluginConfig(model_dir=str(tmp_path), plugin_name="kimi_k25"))
    assert str(path) in str(error.value)
    stream.assert_not_called()
    load.assert_not_called()
