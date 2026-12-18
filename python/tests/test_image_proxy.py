# Copyright 2026 Tencent Inc. All rights reserved.
"""Tests for the image-only proxy with async route racing and TTLCache."""

import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError

import pytest

from ksana_encoder.model import load_image_bytes
from ksana_plugin.mm_prefix_cache import read_image_content_bytes
from utilize.image_proxy import _RUNTIME, _redact_proxy, image_proxy_urlopen
from utilize.resource_manager import ResourceManager


class Origin(BaseHTTPRequestHandler):
    # BaseHTTPRequestHandler dispatches on the literal method name "do_GET".
    def do_GET(self):  # pylint: disable=invalid-name
        self.server.auth_headers.append(self.headers.get("Proxy-Authorization"))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"origin")

    def log_message(self, *_args):
        pass


class Proxy(BaseHTTPRequestHandler):
    # BaseHTTPRequestHandler dispatches on the literal method name "do_GET".
    def do_GET(self):  # pylint: disable=invalid-name
        self.server.paths.append(self.path)
        self.server.auth_headers.append(self.headers.get("Proxy-Authorization"))
        if self.server.delay_sec > 0:
            time.sleep(self.server.delay_sec)
        if self.server.status_code is not None:
            self.send_response(self.server.status_code)
            self.end_headers()
            return
        if self.path.endswith("/redirect"):
            self.send_response(302)
            self.send_header("Location", self.server.redirect_url)
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"proxy")

    def log_message(self, *_args):
        pass


@pytest.fixture
def servers(monkeypatch):
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY",
                 "no_proxy", "NO_PROXY", "KSANA_IMAGE_PROXY"):
        monkeypatch.delenv(name, raising=False)
    _RUNTIME.route_cache.clear()
    origin = ThreadingHTTPServer(("127.0.0.1", 0), Origin)
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    origin.auth_headers = []
    proxy.paths = []
    proxy.auth_headers = []
    proxy.status_code = None
    proxy.delay_sec = 0.0
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in (origin, proxy)]
    for thread in threads:
        thread.start()
    yield origin, proxy
    for server in (origin, proxy):
        server.shutdown()
        server.server_close()
    for thread in threads:
        thread.join()


def test_image_proxy_and_unrelated_requests(monkeypatch, servers):
    origin, proxy = servers
    ext_url = "http://external.invalid/image"
    local_url = f"http://127.0.0.1:{origin.server_port}/media"
    monkeypatch.setenv("KSANA_IMAGE_PROXY", f"http://127.0.0.1:{proxy.server_port}")
    before = dict(os.environ)

    assert load_image_bytes({"url": ext_url}, max_bytes=5) == b"proxy"
    with pytest.raises(ValueError, match="caller_max_image_bytes"):
        load_image_bytes({"url": ext_url}, max_bytes=4)
    assert read_image_content_bytes({"image": ext_url}) == b"proxy"
    assert read_image_content_bytes({"video": local_url}) == b"origin"
    with ResourceManager() as manager:
        messages = [{"content": [{"type": "image_url", "image_url": {"url": ext_url}},
                                 {"type": "video_url", "video_url": {"url": local_url}}]}]
        resolved = manager.resolve(messages)
        path = resolved[0]["content"][0]["image_url"]["url"]
        video = resolved[0]["content"][1]["video_url"]["url"]
        with open(path, "rb") as source:
            assert source.read() == b"proxy"
        with open(video, "rb") as source:
            assert source.read() == b"origin"
    assert not os.path.exists(path) and not os.path.exists(video)
    with urllib.request.urlopen(local_url, timeout=5) as response:
        assert response.read() == b"origin"
    assert dict(os.environ) == before
    assert proxy.paths == [ext_url] * 4


def test_unset_proxy_private_ip_and_no_proxy(monkeypatch, servers):
    origin, proxy = servers
    local_url = f"http://127.0.0.1:{origin.server_port}/image"
    assert load_image_bytes({"url": local_url}) == b"origin"

    # Private / loopback literal IPs automatically go direct without NO_PROXY.
    monkeypatch.setenv("KSANA_IMAGE_PROXY", f"http://127.0.0.1:{proxy.server_port}")
    assert load_image_bytes({"url": local_url}) == b"origin"
    assert not proxy.paths

    # Existing NO_PROXY still bypasses proxy for domain names.
    monkeypatch.setenv("NO_PROXY", "external.invalid")
    with pytest.raises(OSError):
        image_proxy_urlopen("http://external.invalid/image", timeout=5)
    assert not proxy.paths


def test_race_cancels_slow_proxy_caches_route_and_self_heals(monkeypatch, servers):
    origin, proxy = servers
    url = f"http://127.0.0.1:{origin.server_port}/image"
    monkeypatch.setattr("utilize.image_proxy._is_private_or_loopback", lambda _u: False)
    monkeypatch.setenv("KSANA_IMAGE_PROXY", f"http://127.0.0.1:{proxy.server_port}")
    proxy.delay_sec = 2.0

    start = time.monotonic()
    with image_proxy_urlopen(url, timeout=5) as response:
        assert response.read() == b"origin"
    assert time.monotonic() - start < 1.0

    # Second request hits TTLCache ("direct") and skips proxy.
    proxy.paths.clear()
    with image_proxy_urlopen(url, timeout=5) as response:
        assert response.read() == b"origin"
    assert not proxy.paths

    # Cached proxy route returning 502 invalidates cache and re-races to direct.
    _RUNTIME.route_cache.clear()
    proxy.delay_sec = 0.0
    key = ("http", "127.0.0.1", origin.server_port, f"http://127.0.0.1:{proxy.server_port}")
    _RUNTIME.route_cache[key] = "proxy"
    proxy.status_code = 502
    with image_proxy_urlopen(url, timeout=5) as response:
        assert response.read() == b"origin"

    # 403 on cached proxy route is not bypassed.
    _RUNTIME.route_cache[key] = "proxy"
    proxy.status_code = 403
    with pytest.raises(HTTPError) as exc_info:
        image_proxy_urlopen(url, timeout=5)
    assert exc_info.value.code == 403


def test_redirect_does_not_leak_proxy_credentials(monkeypatch, servers):
    origin, proxy = servers
    proxy.redirect_url = f"http://127.0.0.1:{origin.server_port}/image"
    monkeypatch.setenv("KSANA_IMAGE_PROXY", f"http://user:pass@127.0.0.1:{proxy.server_port}")
    with image_proxy_urlopen("http://external.invalid/redirect", timeout=5) as response:
        assert response.read() == b"origin"
    assert proxy.auth_headers[0].startswith("Basic ")
    assert origin.auth_headers == [None]


def test_rejects_unsupported_proxy_and_redirect(monkeypatch, servers):
    _, proxy = servers
    monkeypatch.setenv("KSANA_IMAGE_PROXY", f"https://127.0.0.1:{proxy.server_port}")
    with pytest.raises(ValueError, match="HTTP proxy URL"):
        image_proxy_urlopen("http://external.invalid/image", timeout=5)
    monkeypatch.setenv("KSANA_IMAGE_PROXY", f"http://127.0.0.1:{proxy.server_port}")
    proxy.redirect_url = "ftp://external.invalid/image"
    with pytest.raises(HTTPError, match="Unsupported image redirect scheme"):
        image_proxy_urlopen("http://external.invalid/redirect", timeout=5)


def test_failed_image_download_is_logged(monkeypatch):
    """A failed fetch must leave a log line naming the URL and the transport."""
    from ksana_encoder import model as model_module

    captured = []

    class _Capture:
        def warning(self, message, *args):
            captured.append((message, args))

    monkeypatch.setattr(model_module, "logger", _Capture())
    monkeypatch.delenv("KSANA_IMAGE_PROXY", raising=False)
    url = "http://127.0.0.1:1/missing.png"  # closed port -> connection refused
    with pytest.raises(OSError):
        load_image_bytes({"url": url})
    assert captured, "failed image download produced no log line"
    assert url in captured[0][1]
    assert "direct" in captured[0][1]


@pytest.mark.parametrize("proxy,expected", [
    ("http://user:secret@proxy.example.com:3128", "http://proxy.example.com:3128"),
    ("http://102.1.2.3:3128", "http://102.1.2.3:3128"),
    ("http://u:p@[::1]:8080", "http://[::1]:8080"),
])
def test_proxy_redaction_hides_credentials(proxy, expected):
    redacted = _redact_proxy(proxy)
    assert redacted == expected
    assert "secret" not in redacted and "u:p@" not in redacted


def test_build_ssl_context_falls_back_when_default_ca_empty(monkeypatch, tmp_path):
    import ssl
    from types import SimpleNamespace
    from utilize import image_proxy

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    empty_dir = tmp_path / "empty_certs"
    empty_dir.mkdir()
    monkeypatch.setattr(
        ssl,
        "get_default_verify_paths",
        lambda: SimpleNamespace(cafile=None, capath=str(empty_dir)),
    )
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("dummy", encoding="utf-8")
    monkeypatch.setattr(image_proxy, "_SYSTEM_CA_FILES", (str(ca_file),))
    captured = {}

    def _fake_ctx(*, cafile=None):
        captured["cafile"] = cafile
        return "fake-ssl-ctx"

    monkeypatch.setattr(ssl, "create_default_context", _fake_ctx)
    assert image_proxy.build_ssl_context() == "fake-ssl-ctx"
    assert captured["cafile"] == str(ca_file)
