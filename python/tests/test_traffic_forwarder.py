# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Unit and integration tests for local-only one-way traffic forwarding."""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

from aiohttp import web
from fastapi import Request
import httpx
import pytest


def _load_service_module(monkeypatch):
    """Load ksana_service.py without requiring C++ bindings or GPU."""
    fake_status = SimpleNamespace(OK=lambda: True, GetMessage=lambda: "", GetCode=lambda: SimpleNamespace(value=0))
    fake_output = SimpleNamespace(
        input_tokens=[1, 2],
        output_tokens=[[3, 4]],
        logprobs=[],
        cache_stat={},
    )
    model = SimpleNamespace(
        close_engine=AsyncMock(),
        generate=AsyncMock(return_value=(fake_status, fake_output, None)),
        forward=AsyncMock(return_value=(fake_status, b"resp")),
        tokenizer=SimpleNamespace(),
        pre_post_processor=SimpleNamespace(decode=lambda tokens, skip: "hello"),
    )
    dependencies = {
        "ksana_llm": {"KsanaLLMEngine": SimpleNamespace(from_engine_args=Mock(return_value=model))},
        "ksana_llm.arg_utils": {"EngineArgs": object},
        "ksana_llm.exceptions": {"KsanaEngineError": RuntimeError},
        "request_id": {"generate_request_id": Mock(return_value=123), "try_install_redis_allocator_from_yaml": Mock()},
        "transformers": {"logging": Mock()},
        "openaiapi.openai_adapter": {"OpenAIConfig": Mock(), "add_openai_routes": Mock()},
    }
    if importlib.util.find_spec("partial_json_parser") is None:
        dependencies["utilize.xpu_noc_idle_monitor"] = {
            "start_xpu_noc_idle_monitor": Mock(),
            "stop_xpu_noc_idle_monitor": Mock(),
        }
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    path = Path(__file__).resolve().parents[1] / "ksana_llm/ksana_service.py"
    spec = importlib.util.spec_from_file_location("ksana_service_traffic_forward_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def llm_service(monkeypatch):
    module = _load_service_module(monkeypatch)
    service = module.LLMService(
        SimpleNamespace(config_file="engine.yaml", model_type="llama", connector_backend=None)
    )
    service.tokenizer = service.model.tokenizer
    service.pre_post_processor = service.model.pre_post_processor

    @service.app.post("/v1/chat/completions")
    async def _mock_chat(request: Request):
        body = await request.json()
        return {"id": "chatcmpl-test", "echo_model": body.get("model")}

    return service


class _RecordingServer:
    """Lightweight local aiohttp server recording received HTTP requests."""

    def __init__(self, *, response_status: int = 200, delay: float = 0.0, response_body: bytes = b"ok"):
        self.records = []
        self.event = asyncio.Event()
        self.expected_count = 1
        self.response_status = response_status
        self.delay = delay
        self.response_body = response_body
        self._runner = None
        self.base_url = ""

    async def _handle(self, request: web.Request) -> web.Response:
        body = await request.read()
        self.records.append({
            "method": request.method,
            "path": request.path,
            "query": request.query_string,
            "headers": {k.lower(): v for k, v in request.headers.items()},
            "body": body,
        })
        if len(self.records) >= self.expected_count:
            self.event.set()
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        return web.Response(status=self.response_status, body=self.response_body)

    async def __aenter__(self):
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._runner is not None:
            await self._runner.cleanup()


def _make_client(service, peer_ip: str = "127.0.0.1") -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=service.app, client=(peer_ip, 45678))
    return httpx.AsyncClient(transport=transport, base_url="http://ksana.local")


def test_local_only_permissions_match_clear_cache(llm_service):
    async def run():
        # Loopback peers succeed
        for peer in ("127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"):
            async with _make_client(llm_service, peer) as client:
                resp = await client.get("/traffic_forward")
                assert resp.status_code == 200, f"expected 200 for {peer}, got {resp.text}"
                resp = await client.post("/traffic_forward", json={"target": "http://127.0.0.1:9999"})
                assert resp.status_code == 200
                resp = await client.delete("/traffic_forward")
                assert resp.status_code == 200

        # Non-loopback peers are rejected with 403
        for peer in ("10.0.0.5", "192.168.1.10", "testclient", ""):
            async with _make_client(llm_service, peer) as client:
                assert (await client.get("/traffic_forward")).status_code == 403
                assert (
                    await client.post("/traffic_forward", json={"target": "http://127.0.0.1:9999"})
                ).status_code == 403
                assert (await client.delete("/traffic_forward")).status_code == 403

        # Loopback with reverse-proxy headers is rejected with 403
        for header_name in ("X-Forwarded-For", "X-Real-IP", "Forwarded"):
            async with _make_client(llm_service, "127.0.0.1") as client:
                headers = {header_name: "203.0.113.10"}
                assert (await client.get("/traffic_forward", headers=headers)).status_code == 403
                assert (
                    await client.post(
                        "/traffic_forward",
                        json={"target": "http://127.0.0.1:9999"},
                        headers=headers,
                    )
                ).status_code == 403
                assert (await client.delete("/traffic_forward", headers=headers)).status_code == 403

        await llm_service.traffic_forwarder.close()

    asyncio.run(run())


def test_config_validation_and_lifecycle(llm_service):
    async def run():
        async with _make_client(llm_service, "127.0.0.1") as client:
            # Invalid JSON / empty body / unknown keys
            assert (await client.post("/traffic_forward", content=b"")).status_code == 400
            assert (await client.post("/traffic_forward", content=b"{bad")).status_code == 400
            assert (await client.post("/traffic_forward", json={"unknown_key": 1})).status_code == 400
            assert (await client.post("/traffic_forward", json={"enabled": True})).status_code == 400
            assert (
                await client.post(
                    "/traffic_forward",
                    json={"target": "http://127.0.0.1:8081", "targets": ["http://127.0.0.1:8082"]},
                )
            ).status_code == 400
            assert (await client.post("/traffic_forward", json={"target": "ftp://127.0.0.1:8081"})).status_code == 400
            assert (
                await client.post("/traffic_forward", json={"target": "http://127.0.0.1:8081?x=1"})
            ).status_code == 400
            assert (
                await client.post("/traffic_forward", json={"target": "http://127.0.0.1:8081", "sample_rate": 1.5})
            ).status_code == 400
            assert (
                await client.post(
                    "/traffic_forward", json={"target": "http://127.0.0.1:8081", "paths": ["/clear_cache"]}
                )
            ).status_code == 400

            # Valid config with trailing slash normalization & deduplication
            resp = await client.post(
                "/traffic_forward",
                json={
                    "targets": ["http://127.0.0.1:8081/", "http://127.0.0.1:8081"],
                    "paths": ["/v1/*"],
                    "sample_rate": 0.5,
                    "timeout_seconds": 2.5,
                    "max_pending": 64,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["enabled"] is True
            assert data["targets"] == ["http://127.0.0.1:8081"]
            assert data["paths"] == ["/v1/*"]
            assert data["sample_rate"] == 0.5
            assert data["timeout_seconds"] == 2.5
            assert data["max_pending"] == 64

            # Disable keeps targets; DELETE clears them
            resp = await client.post("/traffic_forward", json={"enabled": False})
            assert resp.status_code == 200
            assert resp.json()["enabled"] is False
            assert resp.json()["targets"] == ["http://127.0.0.1:8081"]

            resp = await client.delete("/traffic_forward")
            assert resp.status_code == 200
            assert resp.json()["enabled"] is False
            assert resp.json()["targets"] == []

        await llm_service.traffic_forwarder.close()

    asyncio.run(run())


def test_one_way_traffic_forwarding_to_real_server(llm_service):
    async def run():
        async with _RecordingServer() as receiver1, _RecordingServer() as receiver2:
            receiver1.expected_count = 2
            receiver2.expected_count = 2
            async with _make_client(llm_service, "127.0.0.1") as client:
                cfg_resp = await client.post(
                    "/traffic_forward",
                    json={
                        "targets": [f"{receiver1.base_url}/mirror", receiver2.base_url],
                    },
                )
                assert cfg_resp.status_code == 200

            # Send primary inference requests from an external IP; forwarding still triggers.
            async with _make_client(llm_service, "10.20.30.40") as ext_client:
                gen_resp = await ext_client.post(
                    "/generate?debug=1",
                    headers={"X-Custom-Trace": "trace-abc"},
                    json={"prompt": "hi", "stream": False},
                )
                assert gen_resp.status_code == 200
                assert gen_resp.json()["texts"] == ["hello"]

                chat_resp = await ext_client.post(
                    "/v1/chat/completions",
                    json={"model": "ksana-test", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert chat_resp.status_code == 200
                assert chat_resp.json()["echo_model"] == "ksana-test"

                # Health and clear_cache / traffic_forward must NOT be forwarded
                await ext_client.get("/health")

            await asyncio.wait_for(asyncio.gather(receiver1.event.wait(), receiver2.event.wait()), timeout=3.0)
            await llm_service.traffic_forwarder.drain(timeout=2.0)

            assert len(receiver1.records) == 2
            assert len(receiver2.records) == 2

            rec1 = receiver1.records[0]
            assert rec1["method"] == "POST"
            assert rec1["path"] == "/mirror/generate"
            assert rec1["query"] == "debug=1"
            assert rec1["headers"]["x-custom-trace"] == "trace-abc"
            assert rec1["headers"]["x-ksana-traffic-forwarded"] == "1"
            assert b'"prompt": "hi"' in rec1["body"] or b'"prompt":"hi"' in rec1["body"]

            rec2 = receiver2.records[1]
            assert rec2["path"] == "/v1/chat/completions"
            assert rec2["headers"]["x-ksana-traffic-forwarded"] == "1"

            # Incoming request already marked forwarded must not loop
            async with _make_client(llm_service, "10.20.30.40") as ext_client:
                resp = await ext_client.post(
                    "/generate",
                    headers={"X-Ksana-Traffic-Forwarded": "1"},
                    json={"prompt": "loop", "stream": False},
                )
                assert resp.status_code == 200
            await llm_service.traffic_forwarder.drain(timeout=1.0)
            assert len(receiver1.records) == 2

            async with _make_client(llm_service, "127.0.0.1") as local_client:
                stats = (await local_client.get("/traffic_forward")).json()["stats"]
                assert stats["matched_total"] == 2
                assert stats["dispatched_total"] == 4
                assert stats["sent_ok"] == 4
                assert stats["failed_send"] == 0
                assert stats["skipped_loop"] == 1

        await llm_service.traffic_forwarder.close()

    asyncio.run(run())


def test_fire_and_forget_does_not_block_or_fail_on_slow_or_broken_target(llm_service):
    async def run():
        # Slow receiver (takes 1.5s to respond) + unreachable port + 500 receiver
        async with _RecordingServer(delay=1.5, response_status=500, response_body=b"boom") as slow_err_server:
            # Find an unused closed port
            sock_server = await asyncio.start_server(lambda r, w: None, "127.0.0.1", 0)
            closed_port = sock_server.sockets[0].getsockname()[1]
            sock_server.close()
            await sock_server.wait_closed()

            async with _make_client(llm_service, "127.0.0.1") as local_client:
                resp = await local_client.post(
                    "/traffic_forward",
                    json={
                        "targets": [slow_err_server.base_url, f"http://127.0.0.1:{closed_port}"],
                        "timeout_seconds": 0.2,
                    },
                )
                assert resp.status_code == 200

            loop = asyncio.get_running_loop()
            start = loop.time()
            async with _make_client(llm_service, "10.0.0.2") as ext_client:
                gen_resp = await ext_client.post(
                    "/generate",
                    json={"prompt": "fast-primary", "stream": False},
                )
            elapsed = loop.time() - start

            # Primary request returns immediately without waiting for slow_err_server (1.5s) or timeout (0.2s)
            assert gen_resp.status_code == 200
            assert elapsed < 0.15

            # Slow receiver still received the request body even though sender timed out on response
            await asyncio.wait_for(slow_err_server.event.wait(), timeout=2.0)
            assert len(slow_err_server.records) == 1

            await llm_service.traffic_forwarder.drain(timeout=2.0)
            async with _make_client(llm_service, "127.0.0.1") as local_client:
                stats = (await local_client.get("/traffic_forward")).json()["stats"]
                assert stats["dispatched_total"] == 2
                assert stats["failed_send"] == 2

        await llm_service.traffic_forwarder.close()

    asyncio.run(run())


def test_queue_backpressure_and_body_size_limit(llm_service):
    async def run():
        async with _RecordingServer(delay=0.4) as slow_server:
            async with _make_client(llm_service, "127.0.0.1") as local_client:
                await local_client.post(
                    "/traffic_forward",
                    json={
                        "target": slow_server.base_url,
                        "max_pending": 1,
                        "max_body_bytes": 64,
                        "timeout_seconds": 1.0,
                    },
                )

            async with _make_client(llm_service, "10.0.0.3") as ext_client:
                # 1st request takes the single pending slot; 2nd is dropped due to max_pending=1
                assert (await ext_client.post("/generate", json={"prompt": "a", "stream": False})).status_code == 200
                assert (await ext_client.post("/generate", json={"prompt": "b", "stream": False})).status_code == 200
                # Oversized body (> 64 bytes) is skipped without failing primary request
                assert (
                    await ext_client.post("/generate", json={"prompt": "x" * 200, "stream": False})
                ).status_code == 200

            await llm_service.traffic_forwarder.drain(timeout=2.0)
            async with _make_client(llm_service, "127.0.0.1") as local_client:
                stats = (await local_client.get("/traffic_forward")).json()["stats"]
                assert stats["dropped_queue_full"] == 1
                assert stats["skipped_body_too_large"] == 1
                assert stats["sent_ok"] == 1

        await llm_service.traffic_forwarder.close()

    asyncio.run(run())


def test_streaming_primary_response_not_blocked_or_buffered(llm_service):
    async def _fake_stream():
        for tok in ([10], [11]):
            yield SimpleNamespace(
                finish_status=None,
                input_tokens=[1],
                output_tokens=[tok],
                logprobs=[],
                cache_stat={},
            )

        def _noop():
            return None

    async def _stream_gen(**_kwargs):
        class _Iter:
            def __init__(self):
                self._items = [
                    SimpleNamespace(
                        finish_status=None,
                        input_tokens=[1],
                        output_tokens=[[10]],
                        logprobs=[],
                        cache_stat={},
                    ),
                    SimpleNamespace(
                        finish_status=None,
                        input_tokens=[1],
                        output_tokens=[[11]],
                        logprobs=[],
                        cache_stat={},
                    ),
                ]
                self.aborted = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not self._items:
                    raise StopAsyncIteration
                return self._items.pop(0)

            def abort(self):
                self.aborted = True

        ok_status = SimpleNamespace(OK=lambda: True, GetMessage=lambda: "", GetCode=lambda: SimpleNamespace(value=0))
        return ok_status, _Iter(), None

    llm_service.model.generate = AsyncMock(side_effect=_stream_gen)

    async def run():
        async with _RecordingServer() as receiver:
            async with _make_client(llm_service, "127.0.0.1") as local_client:
                await local_client.post("/traffic_forward", json={"target": receiver.base_url})

            async with _make_client(llm_service, "10.0.0.4") as ext_client:
                resp = await ext_client.post("/generate", json={"prompt": "stream", "stream": True})
                assert resp.status_code == 200
                chunks = [chunk for chunk in resp.content.split(b"\x00") if chunk]
                assert len(chunks) == 2

            await asyncio.wait_for(receiver.event.wait(), timeout=2.0)
            await llm_service.traffic_forwarder.drain(timeout=2.0)
            assert len(receiver.records) == 1
            assert receiver.records[0]["path"] == "/generate"

        await llm_service.traffic_forwarder.close()

    asyncio.run(run())


def test_lifespan_closes_traffic_forwarder(llm_service):
    async def run():
        async with llm_service.app.router.lifespan_context(llm_service.app):
            llm_service.traffic_forwarder.configure({"target": "http://127.0.0.1:9000"})
        assert llm_service.traffic_forwarder._session is None
        llm_service.model.close_engine.assert_awaited_once_with()

    asyncio.run(run())


def test_binary_forward_path_filter_sample_rate_and_strip_headers(llm_service):
    async def run():
        async with _RecordingServer() as receiver:
            async with _make_client(llm_service, "127.0.0.1") as local_client:
                # sample_rate=0.0 skips all requests
                resp = await local_client.post(
                    "/traffic_forward",
                    json={"target": receiver.base_url, "sample_rate": 0.0},
                )
                assert resp.status_code == 200

            async with _make_client(llm_service, "10.0.0.5") as ext_client:
                assert (
                    await ext_client.post("/generate", json={"prompt": "skip", "stream": False})
                ).status_code == 200
            await llm_service.traffic_forwarder.drain(timeout=1.0)
            assert len(receiver.records) == 0

            async with _make_client(llm_service, "127.0.0.1") as local_client:
                # Forward only /forward with preserve_headers=False
                resp = await local_client.post(
                    "/traffic_forward",
                    json={
                        "target": receiver.base_url,
                        "paths": ["/forward"],
                        "sample_rate": 1.0,
                        "preserve_headers": False,
                    },
                )
                assert resp.status_code == 200

            binary_payload = b"\x81\xa8requests\x90"
            async with _make_client(llm_service, "10.0.0.5") as ext_client:
                # /generate should not match paths=["/forward"]
                assert (
                    await ext_client.post("/generate", json={"prompt": "skip", "stream": False})
                ).status_code == 200
                fwd_resp = await ext_client.post(
                    "/forward",
                    headers={"Content-Type": "application/x-msgpack", "X-Secret-Header": "secret"},
                    content=binary_payload,
                )
                assert fwd_resp.status_code == 200

            await asyncio.wait_for(receiver.event.wait(), timeout=2.0)
            await llm_service.traffic_forwarder.drain(timeout=2.0)
            assert len(receiver.records) == 1
            rec = receiver.records[0]
            assert rec["path"] == "/forward"
            assert rec["body"] == binary_payload
            assert "x-secret-header" not in rec["headers"]
            assert rec["headers"]["content-type"] == "application/x-msgpack"
            assert rec["headers"]["x-ksana-traffic-forwarded"] == "1"

        await llm_service.traffic_forwarder.close()

    asyncio.run(run())
