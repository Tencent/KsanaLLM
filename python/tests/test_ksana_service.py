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
