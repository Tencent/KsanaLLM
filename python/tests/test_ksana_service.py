# Copyright 2026 Tencent Inc.  All rights reserved.
"""验证真实 HTTP 服务的构造和退出关闭，无需加载模型或 GPU。"""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def service(monkeypatch):
    model = SimpleNamespace(close_engine=AsyncMock())
    dependencies = {
        "ksana_llm": {"KsanaLLMEngine": SimpleNamespace(from_engine_args=Mock(return_value=model))},
        "ksana_llm.arg_utils": {"EngineArgs": object},
        "ksana_llm.exceptions": {"KsanaEngineError": RuntimeError},
        "request_id": {"generate_request_id": Mock(), "try_install_redis_allocator_from_yaml": Mock()},
        "transformers": {"logging": Mock()},
        "openaiapi.openai_adapter": {"OpenAIConfig": Mock(), "add_openai_routes": Mock()},
    }
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "ksana_llm/ksana_service.py"
    spec = importlib.util.spec_from_file_location("ksana_service_lifecycle_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LLMService(SimpleNamespace(config_file="engine.yaml"))


def test_http_service_starts_and_closes_engine(service):
    """通过 ASGI 启停应用，确认构造成功且退出时关闭引擎一次。"""
    with TestClient(service.app) as client:
        assert client.get("/missing").status_code == 404
        service.model.close_engine.assert_not_awaited()
    service.model.close_engine.assert_awaited_once_with()


def test_lifespan_closes_engine_on_exception(service):
    """生命周期内抛异常时仍执行关闭，并保留原异常。"""
    async def run():
        with pytest.raises(RuntimeError, match="service failed"):
            async with service.app.router.lifespan_context(service.app):
                raise RuntimeError("service failed")

    asyncio.run(run())
    service.model.close_engine.assert_awaited_once_with()


def _load_llm_service_cls(monkeypatch):
    import transformers as real_transformers
    dependencies = {
        "ksana_llm": {"KsanaLLMEngine": SimpleNamespace(from_engine_args=Mock())},
        "ksana_llm.arg_utils": {"EngineArgs": object},
        "ksana_llm.exceptions": {"KsanaEngineError": RuntimeError},
        "request_id": {"generate_request_id": Mock(), "try_install_redis_allocator_from_yaml": Mock()},
        "openaiapi.openai_adapter": {"OpenAIConfig": Mock(), "add_openai_routes": Mock()},
    }
    monkeypatch.setattr(real_transformers.logging, "set_verbosity_error", Mock())
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "ksana_llm/ksana_service.py"
    spec = importlib.util.spec_from_file_location("ksana_service_think_end_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LLMService


class _FakeTokenizer:
    def __init__(self, vocab=None, encoded=None):
        self._vocab = vocab or {}
        self._encoded = encoded or {}

    def get_vocab(self):
        return dict(self._vocab)

    def encode(self, text, add_special_tokens=False):
        return list(self._encoded.get(text, []))


@pytest.mark.parametrize("reasoning_parser", [None, ""])
def test_get_think_end_token_ids_returns_empty_when_unset(monkeypatch, reasoning_parser):
    cls = _load_llm_service_cls(monkeypatch)
    svc = SimpleNamespace(reasoning_parser=reasoning_parser, tokenizer=_FakeTokenizer({"</think>": 151668}))
    assert cls._get_think_end_token_ids(svc) == []


@pytest.mark.parametrize(
    "parser_name",
    [
        "deepseek-r1",
        "qwen3",
        "qwen3-thinking",
        "glm45",
        "deepseek-v3",
        "deepseek-v4",
        "deepseek-v41",
        "arc_hunyuan_video_v2",
    ],
)
def test_get_think_end_token_ids_standard_models(monkeypatch, parser_name):
    cls = _load_llm_service_cls(monkeypatch)
    svc = SimpleNamespace(
        reasoning_parser=parser_name,
        tokenizer=_FakeTokenizer({"</think>": 151668}),
    )
    assert cls._get_think_end_token_ids(svc) == [151668]


@pytest.mark.parametrize(
    "legacy_name",
    ["deepseek_r1", "deepseek_v3", "deepseek_v4", "deepseek_v41", "qwen3_thinking"],
)
def test_get_think_end_token_ids_legacy_aliases_warn_and_resolve(monkeypatch, legacy_name):
    cls = _load_llm_service_cls(monkeypatch)
    svc = SimpleNamespace(
        reasoning_parser=legacy_name,
        tokenizer=_FakeTokenizer({"</think>": 128014}),
    )
    with pytest.warns(DeprecationWarning):
        assert cls._get_think_end_token_ids(svc) == [128014]


@pytest.mark.parametrize(
    "vocab, expected",
    [
        ({"</think>": 1001}, [1001]),
        ({"<think:opensource>": 2001, "</think:opensource>": 2002}, [2002]),
    ],
)
def test_get_think_end_token_ids_hunyuan_variants(monkeypatch, vocab, expected):
    cls = _load_llm_service_cls(monkeypatch)
    svc = SimpleNamespace(reasoning_parser="hunyuan", tokenizer=_FakeTokenizer(vocab))
    assert cls._get_think_end_token_ids(svc) == expected


def test_get_think_end_token_ids_kimi_and_kimi_k3(monkeypatch):
    cls = _load_llm_service_cls(monkeypatch)
    kimi_svc = SimpleNamespace(
        reasoning_parser="kimi",
        tokenizer=_FakeTokenizer({"◁/think▷": 3003}),
    )
    assert cls._get_think_end_token_ids(kimi_svc) == [3003]

    k3_svc = SimpleNamespace(
        reasoning_parser="kimi_k3",
        tokenizer=_FakeTokenizer(encoded={"<|close|>think<|sep|>": [4001, 4002, 4003]}),
    )
    assert cls._get_think_end_token_ids(k3_svc) == [4001, 4002, 4003]


def test_get_think_end_token_ids_arc_hunyuan_video_v11(monkeypatch):
    cls = _load_llm_service_cls(monkeypatch)
    svc = SimpleNamespace(
        reasoning_parser="arc_hunyuan_video_v1.1",
        tokenizer=_FakeTokenizer({"</think>": 151668}),
    )
    assert cls._get_think_end_token_ids(svc) == []


def test_get_think_end_token_ids_invalid_parser_raises_runtime_error(monkeypatch):
    cls = _load_llm_service_cls(monkeypatch)
    svc = SimpleNamespace(
        reasoning_parser="nonexistent_reasoning_parser",
        tokenizer=_FakeTokenizer({"</think>": 151668}),
    )
    with pytest.raises(RuntimeError, match="Failed to get think_end_token_ids"):
        cls._get_think_end_token_ids(svc)
