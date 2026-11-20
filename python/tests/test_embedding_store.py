"""Exercise real C++ storage with small CPU tensors; no model or GPU is required."""
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from libtorch_serving import EmbeddingStore


@pytest.mark.parametrize("mode", ["text", "native", "plugin", "kimi-text"])
@pytest.mark.parametrize("enable_cache", [True, False])
def test_startup_registration_depends_on_encoder_availability_not_cache(monkeypatch, mode, enable_cache):
    from ksana_encoder.caller import EncoderRuntime
    from ksana_llm.ksana_engine import KsanaLLMEngine
    from ksana_llm.ksana_plugin import KsanaPlugin, PluginConfig

    config = PluginConfig(plugin_name="kimi_k25" if mode == "kimi-text" else "deepseek_v41",
                          model_dir="/unused/model", enable_embedding_cache=enable_cache)
    native = SimpleNamespace(close=lambda: None) if mode == "native" else None
    monkeypatch.setattr(EncoderRuntime, "from_config", lambda _: native)
    monkeypatch.setattr(KsanaPlugin, "search_plugin_path", lambda *_: "/fake/plugin" if mode == "plugin" else None)
    monkeypatch.setattr(KsanaPlugin, "load_plugin", lambda *_: SimpleNamespace())
    monkeypatch.setattr(KsanaPlugin, "_has_kimi_vision_weights", staticmethod(lambda _: False))

    def stream():
        assert mode == "plugin", "Text/native startup must not create plugin CUDA streams"
        return object()

    monkeypatch.setattr(torch.cuda, "Stream", stream)
    plugin = KsanaPlugin(config)
    engine = KsanaLLMEngine.__new__(KsanaLLMEngine)
    engine._ksana_plugin = plugin
    calls = []
    engine._serving = SimpleNamespace(init_serving=lambda *args: calls.append(args))
    try:
        engine.initialize([17, 23])
        assert calls == [([17, 23], mode in ("native", "plugin"))]
    finally:
        plugin.close()


def test_acquire_preserves_cache_storage_order_and_duplicate_media():
    store = EmbeddingStore(4096)
    original = store.put(1, {"embeds": torch.full((512,), 7, dtype=torch.bfloat16)})
    pointer = original["embeds"].data_ptr()
    del original
    values, missing = store.acquire([2, 1, 2], [(512,), (512,), (512,)])
    assert missing == [0]
    assert values[1]["embeds"].data_ptr() == pointer
    assert values[0]["embeds"].data_ptr() == values[2]["embeds"].data_ptr()
    values[0]["embeds"].fill_(3)
    store.put(2, values[0])
    assert store.get(2)["embeds"].eq(3).all()
    assert values[1]["embeds"].eq(7).all()


def test_concurrent_mixed_requests_release_before_waiting_for_remaining_space():
    store = EmbeddingStore(4096)
    for key in (1, 2):
        store.put(key, {"embeds": torch.full((1024,), key, dtype=torch.bfloat16)})

    def request(keys):
        values, missing = store.acquire(keys, [(1024,), (1024,)])
        for index in missing:
            values[index]["embeds"].fill_(keys[index])
            store.put(keys[index], values[index])
        assert [int(value["embeds"][0]) for value in values] == keys

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(request, [1, 3])
        second = pool.submit(request, [2, 4])
        first.result(timeout=5)
        second.result(timeout=5)
    gc.collect()
    assert store.size() <= 4096


def test_cache_can_be_disabled_without_disabling_shared_request_storage():
    store = EmbeddingStore(4096, False)
    values, missing = store.acquire([1], [(1024,)])
    assert missing == [0]
    values[0]["embeds"].fill_(9)
    inserted = store.put(1, values[0])
    assert inserted["embeds"].data_ptr() == values[0]["embeds"].data_ptr()
    assert store.get(1) is None
    del inserted, values
    assert store.size() == 0


def test_plugin_tensor_fields_lists_and_scalar_metadata_share_storage():
    store = EmbeddingStore(4096)
    value = {"embeds": torch.arange(8), "deepstack_features": [torch.ones(2, 4)],
             "embedding_stage": "final", "timing": 1.25, "enabled": True, "optional": None}
    inserted = store.put(1, value)
    cached = store.get(1)
    assert inserted["embeds"].data_ptr() == cached["embeds"].data_ptr()
    assert inserted["deepstack_features"][0].data_ptr() == cached["deepstack_features"][0].data_ptr()
    assert cached["embedding_stage"] == "final" and cached["timing"] == 1.25
    assert cached["enabled"] is True and cached["optional"] is None
    del store, inserted
    assert cached["embeds"].tolist() == list(range(8))
    assert cached["deepstack_features"][0].eq(1).all()


@pytest.mark.parametrize("unsupported", [
    {"nested": torch.ones(2)}, (torch.ones(2),), [[torch.ones(2)]],
])
def test_plugin_results_are_limited_to_tensor_fields_lists_and_scalars(unsupported):
    store = EmbeddingStore(4096)
    with pytest.raises((TypeError, RuntimeError)):
        store.put(1, {"embeds": torch.ones(2), "unsupported": unsupported})
    assert store.get(1) is None and store.size() == 0


def test_invalid_request_size_fails_without_waiting_or_losing_space():
    store = EmbeddingStore(4096)
    with pytest.raises(ValueError):
        store.acquire([1, 2], [(1536,), (1536,)])
    with pytest.raises(ValueError):
        store.put(1, {"embeds": torch.empty(0)})
    assert store.size() == 0
    _, missing = store.acquire([1], [(2048,)])
    assert missing == [0] and store.size() == 4096


def test_pinned_size_and_cache_counters():
    store = EmbeddingStore(4096)
    assert store.pinned_size() == 0
    assert store.cache_hits == 0 and store.cache_misses == 0
    values, missing = store.acquire(["k1"], [(1024,)])
    assert missing == [0]
    assert store.pinned_size() == 2048
    assert store.cache_hits == 0 and store.cache_misses == 1
    store.put("k1", values[0])
    del values
    assert store.pinned_size() == 0
    hit = store.get("k1")
    assert hit is not None
    assert store.pinned_size() == 2048
    assert store.cache_hits == 1 and store.cache_misses == 1
    del hit
    assert store.pinned_size() == 0


@pytest.mark.parametrize("size_gb,expected_bytes", [(None, 1 << 30), (4, 4 << 30), (0.5, 1 << 29)])
def test_yaml_capacity_uses_gb_and_normalizes_to_bytes(tmp_path, size_gb, expected_bytes):
    from ksana_llm.arg_utils import EngineArgs
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 8}))
    multimodal = {} if size_gb is None else {"cache_size_gb": size_gb}
    config = tmp_path / "worker.yaml"
    config.write_text(yaml.safe_dump({"setting": {"batch_scheduler": {}, "multimodal": multimodal}, "model_spec": {
        "base_model": {"model_dir": str(tmp_path)}}}))
    assert EngineArgs.from_config_file(str(config)).embedding_store_bytes == expected_bytes


@pytest.mark.parametrize("configured,expected", [
    (None, True), (False, False), (True, True),
])
def test_cache_switch_yaml_default_and_cli_precedence(tmp_path, monkeypatch, configured, expected):
    from ksana_llm.arg_utils import EngineArgs
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 8}))
    multimodal = {} if configured is None else {"enable_cache": configured}
    config = tmp_path / "worker.yaml"
    config.write_text(yaml.safe_dump({"setting": {"batch_scheduler": {}, "multimodal": multimodal}, "model_spec": {
        "base_model": {"model_dir": str(tmp_path)}}}))
    command = ["serving_server.py", "--config_file", str(config)]
    monkeypatch.setattr(sys, "argv", command)
    assert EngineArgs.from_command_line().enable_embedding_cache is expected


@pytest.mark.parametrize("multimodal,pattern", [
    ({"cache_size_gb": 0}, r"setting\.multimodal\.cache_size_gb"),
    ({"cache_size_gb": -1.5}, r"setting\.multimodal\.cache_size_gb"),
    ({"cache_size_gb": True}, r"setting\.multimodal\.cache_size_gb"),
    ({"cache_size_gb": "1.0"}, r"setting\.multimodal\.cache_size_gb"),
    ({"cache_size_gb": float("nan")}, r"setting\.multimodal\.cache_size_gb"),
    ({"cache_size_gb": float("inf")}, r"setting\.multimodal\.cache_size_gb"),
    ({"cache_size_gb": 1e-12}, r"setting\.multimodal\.cache_size_gb"),
    ({"enable_cache": "false"}, r"setting\.multimodal\.enable_cache"),
    ({"enable_cache": 0}, r"setting\.multimodal\.enable_cache"),
])
def test_yaml_rejects_invalid_embedding_store_settings(tmp_path, multimodal, pattern):
    from ksana_llm.arg_utils import EngineArgs
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 8}))
    config = tmp_path / "worker.yaml"
    config.write_text(yaml.safe_dump({
        "setting": {"batch_scheduler": {}, "multimodal": multimodal},
        "model_spec": {"base_model": {"model_dir": str(tmp_path)}},
    }))
    with pytest.raises(ValueError, match=pattern):
        EngineArgs.from_config_file(str(config))


@pytest.mark.parametrize("transport,expected_args", [
    ("shmem", ([17, 23], True)),
    ("zmq", ([17, 23], True)),
    ("tent", ([17, 23], True, False)),
])
def test_tent_transport_preserves_shm_path_while_non_tent_unlinks_after_init(monkeypatch, transport, expected_args):
    from ksana_encoder.caller import EncoderRuntime
    from ksana_llm.ksana_engine import KsanaLLMEngine
    from ksana_llm.ksana_plugin import KsanaPlugin, PluginConfig

    native = SimpleNamespace(close=lambda: None, resolved=SimpleNamespace(output_transport=transport))
    monkeypatch.setattr(EncoderRuntime, "from_config", lambda _: native)
    store = EmbeddingStore(4096)
    config = PluginConfig(plugin_name="deepseek_v41", model_dir="/unused/model", embedding_store=store)
    plugin = KsanaPlugin(config)
    engine = KsanaLLMEngine.__new__(KsanaLLMEngine)
    engine._ksana_plugin = plugin
    calls = []
    engine._serving = SimpleNamespace(init_serving=lambda *args: calls.append(args))
    try:
        engine.initialize([17, 23])
        assert calls == [expected_args]
    finally:
        plugin.close()
    assert plugin.embedding_store is None


def test_unlink_removes_shm_entry_and_keeps_tensors_usable():
    store = EmbeddingStore(4096)
    assert not store.is_unlinked
    values, missing = store.acquire(["k1"], [(512,)])
    assert missing == [0]
    values[0]["embeds"].fill_(11)
    store.put("k1", values[0])
    store.unlink()
    assert store.is_unlinked
    hit = store.get("k1")
    assert hit is not None and hit["embeds"].eq(11).all()
