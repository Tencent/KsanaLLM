# Copyright 2026 Tencent Inc. All rights reserved.
"""Request-scoped image proxy with async route racing, TTLCache, and SSL CA fallback."""

from __future__ import annotations

import asyncio
import atexit
import functools
import ipaddress
import os
import ssl
import tempfile
import threading
import urllib.request
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlsplit

from cachetools import TTLCache

if TYPE_CHECKING:
    import aiohttp

try:
    from utilize.logger import get_logger
    logger = get_logger("utilize.image_proxy")
except ImportError:  # package layout without the top-level `utilize` alias
    import logging
    logger = logging.getLogger("utilize.image_proxy")

_SYSTEM_CA_FILES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
)
_SPOOL_MAX_BYTES = 8 * 1024 * 1024
_CHUNK_BYTES = 65536
_ReqInfo = Tuple[str, str, Dict[str, str], Optional[bytes]]


@functools.lru_cache(maxsize=8)
def _build_ssl_context_cached(
    env_cafile: str,
    env_cadir: str,
    default_cafile: str,
    default_capath: str,
) -> ssl.SSLContext:
    if (env_cafile and os.path.exists(env_cafile)) or (
        env_cadir and os.path.isdir(env_cadir)
    ):
        return ssl.create_default_context()

    has_capath_entry = False
    if default_capath and os.path.isdir(default_capath):
        with os.scandir(default_capath) as entries:
            has_capath_entry = any(entries)

    if (default_cafile and os.path.exists(default_cafile)) or has_capath_entry:
        return ssl.create_default_context()

    candidates = list(_SYSTEM_CA_FILES)
    try:
        import certifi  # pylint: disable=import-outside-toplevel
        candidates.append(certifi.where())
    except ImportError:
        pass
    for ca_path in candidates:
        if ca_path and os.path.isfile(ca_path):
            return ssl.create_default_context(cafile=ca_path)
    return ssl.create_default_context()


def build_ssl_context() -> ssl.SSLContext:
    """Build an SSLContext even when custom OpenSSL has an empty default cert dir."""
    env_cafile = os.environ.get("SSL_CERT_FILE", "").strip()
    env_cadir = os.environ.get("SSL_CERT_DIR", "").strip()
    paths = ssl.get_default_verify_paths()
    return _build_ssl_context_cached(
        env_cafile,
        env_cadir,
        paths.cafile or "",
        paths.capath or "",
    )


@functools.lru_cache(maxsize=8)
def _get_direct_opener(ssl_context: ssl.SSLContext) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl_context)
    )


def direct_urlopen(url, *, timeout):
    """Open *url* directly with the environment proxies and resolved CA roots."""
    opener = _get_direct_opener(build_ssl_context())
    return opener.open(url, timeout=timeout)


def _aiohttp():
    import aiohttp  # pylint: disable=import-outside-toplevel
    return aiohttp


class _BufferedHTTPResponse:
    """Minimal urllib-compatible response backed by SpooledTemporaryFile."""

    def __init__(self, status: int, headers: Any, body: tempfile.SpooledTemporaryFile):
        self.status, self.headers, self._body = status, headers, body

    def read(self, size: int = -1) -> bytes:
        return self._body.read(size)

    def close(self) -> None:
        if not self._body.closed:
            self._body.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class _AsyncRuntime:
    """Process-local background event loop, aiohttp ClientSession, and route TTLCache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pid: Optional[int] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self.cache_lock = threading.Lock()
        self.route_cache: TTLCache = TTLCache(maxsize=1024, ttl=300)
        atexit.register(self.close)

    def ensure_started(self) -> Tuple[asyncio.AbstractEventLoop, aiohttp.ClientSession]:
        with self._lock:
            pid = os.getpid()
            if self._pid == pid and self._loop is not None and self._session is not None and not self._session.closed:
                return self._loop, self._session
            if self._pid is not None and self._pid != pid:
                # Child after os.fork(): drop parent references without closing parent FDs.
                self._loop = self._thread = self._session = None
                with self.cache_lock:
                    self.route_cache.clear()
            elif self._loop is not None:
                self._stop_locked()

            loop = asyncio.new_event_loop()
            ready = threading.Event()
            holder: Dict[str, Any] = {}

            aiohttp_mod = _aiohttp()

            async def _make_session() -> aiohttp.ClientSession:
                connector = aiohttp_mod.TCPConnector(
                    limit=128,
                    ttl_dns_cache=300,
                    ssl=build_ssl_context(),
                )
                return aiohttp_mod.ClientSession(connector=connector)

            def _run() -> None:
                asyncio.set_event_loop(loop)
                holder["session"] = loop.run_until_complete(_make_session())
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    loop.run_until_complete(holder["session"].close())
                    loop.close()

            thread = threading.Thread(target=_run, name="ksana-image-proxy", daemon=True)
            thread.start()
            ready.wait()
            self._pid, self._loop, self._thread, self._session = pid, loop, thread, holder["session"]
            return loop, self._session

    def _stop_locked(self) -> None:
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2)
        self._loop = self._thread = self._session = None

    def close(self) -> None:
        with self._lock:
            if self._pid == os.getpid():
                self._stop_locked()


_RUNTIME = _AsyncRuntime()


def _redact_proxy(proxy: str) -> str:
    """Strip userinfo so proxy credentials never reach the logs."""
    parts = urlsplit(proxy)
    host = f"[{parts.hostname}]" if parts.hostname and ":" in parts.hostname else (parts.hostname or "")
    try:
        port = f":{parts.port}" if parts.port else ""
    except ValueError:  # non-numeric port; the open() call will report it
        port = ""
    return f"{parts.scheme}://{host}{port}"


def _is_private_or_loopback(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


def _is_bypassed(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    return bool(host and urllib.request.proxy_bypass(host))


def _route_cache_key(url: str, proxy: str) -> Tuple[str, str, Optional[int], str]:
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = None
    return (parts.scheme.lower(), (parts.hostname or "").lower(), port, proxy)


def _map_exception(exc: BaseException, url: str) -> Exception:
    if isinstance(exc, (HTTPError, URLError, ValueError)):
        return exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return URLError(TimeoutError("timed out"))
    if isinstance(exc, (_aiohttp().ClientError, OSError)):
        return URLError(exc)
    return URLError(RuntimeError(f"failed to fetch {url}: {exc}"))


def _should_rerace(exc: Exception) -> bool:
    return exc.code in (502, 503, 504) if isinstance(exc, HTTPError) else isinstance(exc, (URLError, OSError))


async def _open_with_redirects(
    session: aiohttp.ClientSession,
    req: _ReqInfo,
    proxy: Optional[str],
    timeout_sec: Optional[float],
    max_redirects: int = 10,
) -> aiohttp.ClientResponse:
    method, url, headers, data = req
    clean_headers = {k: v for k, v in headers.items() if k.lower() != "proxy-authorization"}
    aiohttp_mod = _aiohttp()
    client_timeout = aiohttp_mod.ClientTimeout(total=timeout_sec)

    for _ in range(max_redirects + 1):
        hop_proxy = None if (not proxy or _is_private_or_loopback(url) or _is_bypassed(url)) else proxy
        proxy_url = proxy_auth = None
        if hop_proxy:
            parts = urlsplit(hop_proxy)
            if parts.username is None:
                proxy_url = hop_proxy
            else:
                proxy_url = _redact_proxy(hop_proxy)
                proxy_auth = aiohttp_mod.BasicAuth(unquote(parts.username), unquote(parts.password or ""))
        try:
            resp = await session.request(
                method, url, headers=clean_headers, data=data,
                proxy=proxy_url, proxy_auth=proxy_auth, allow_redirects=False, timeout=client_timeout,
            )
        except Exception as exc:  # pylint: disable=broad-except
            raise _map_exception(exc, url) from exc

        if resp.status in (301, 302, 303, 307, 308):
            location, err_headers = resp.headers.get("Location"), resp.headers
            await resp.release()
            if not location:
                raise HTTPError(url, resp.status, resp.reason or "Redirect without Location", err_headers, None)
            next_url = urljoin(url, location)
            if urlsplit(next_url).scheme.lower() not in ("http", "https"):
                raise HTTPError(next_url, resp.status, "Unsupported image redirect scheme", err_headers, None)
            if resp.status in (301, 302, 303) and method not in ("GET", "HEAD"):
                method, data = "GET", None
            url = next_url
            continue
        if resp.status >= 400:
            reason, err_headers = resp.reason or f"HTTP {resp.status}", resp.headers
            await resp.release()
            raise HTTPError(url, resp.status, reason, err_headers, None)
        return resp
    raise HTTPError(url, 310, "Too many redirects", {}, None)


async def _read_spooled(resp: aiohttp.ClientResponse) -> _BufferedHTTPResponse:
    body = tempfile.SpooledTemporaryFile(max_size=_SPOOL_MAX_BYTES)
    try:
        async for chunk in resp.content.iter_chunked(_CHUNK_BYTES):
            body.write(chunk)
        body.seek(0)
        return _BufferedHTTPResponse(resp.status, resp.headers, body)
    except Exception as exc:  # pylint: disable=broad-except
        body.close()
        raise _map_exception(exc, str(resp.url)) from exc
    finally:
        await resp.release()


async def _race_open(
    session: aiohttp.ClientSession, req: _ReqInfo, proxy: str, timeout_sec: Optional[float],
) -> Tuple[_BufferedHTTPResponse, str]:
    tasks = {
        asyncio.create_task(_open_with_redirects(session, req, None, timeout_sec)): "direct",
        asyncio.create_task(_open_with_redirects(session, req, proxy, timeout_sec)): "proxy",
    }
    pending = set(tasks.keys())
    errors: Dict[str, Exception] = {}

    while pending:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            route = tasks[task]
            try:
                resp = task.result()
            except Exception as exc:  # pylint: disable=broad-except
                errors[route] = exc
                continue
            for other in pending:
                other.cancel()
            if pending:
                for res in await asyncio.gather(*pending, return_exceptions=True):
                    if isinstance(res, _aiohttp().ClientResponse):
                        await res.release()
            return await _read_spooled(resp), route

    raise errors.get("proxy") or errors["direct"]


async def _fetch_image_async(
    session: aiohttp.ClientSession, req: _ReqInfo, proxy: str, timeout_sec: Optional[float],
) -> _BufferedHTTPResponse:
    url = req[1]
    if _is_bypassed(url):
        logger.debug("image download (direct, no_proxy): %s", url)
        return await _read_spooled(await _open_with_redirects(session, req, None, timeout_sec))

    key = _route_cache_key(url, proxy)
    with _RUNTIME.cache_lock:
        route = _RUNTIME.route_cache.get(key)
    if route is None and _is_private_or_loopback(url):
        route = "direct"

    if route is not None:
        try:
            logger.debug("image download (route=%s): %s", route, url)
            resp = await _open_with_redirects(session, req, proxy if route == "proxy" else None, timeout_sec)
            return await _read_spooled(resp)
        except Exception as exc:  # pylint: disable=broad-except
            with _RUNTIME.cache_lock:
                _RUNTIME.route_cache.pop(key, None)
            if not _should_rerace(exc):
                raise
            logger.warning("image route failed (url=%s, route=%s, err=%s); re-racing", url, route, exc)

    logger.debug("image download racing direct vs proxy %s: %s", _redact_proxy(proxy), url)
    buffered, winner = await _race_open(session, req, proxy, timeout_sec)
    with _RUNTIME.cache_lock:
        _RUNTIME.route_cache[key] = winner
    return buffered


def image_proxy_urlopen(url, *, timeout, default_open=None):
    """Use KSANA_IMAGE_PROXY with async route racing, TTLCache, and SSL CA fallback."""
    proxy = os.environ.get("KSANA_IMAGE_PROXY", "").strip()
    is_req = isinstance(url, urllib.request.Request)
    target_url = url.get_full_url() if is_req else url
    use_default_open = (
        default_open is not None and default_open is not urllib.request.urlopen
    )
    if not proxy:
        logger.debug("image download (direct): %s", target_url)
        if use_default_open:
            return default_open(url, timeout=timeout)
        return direct_urlopen(url, timeout=timeout)
    if urlsplit(proxy).scheme != "http" or not urlsplit(proxy).hostname:
        raise ValueError("KSANA_IMAGE_PROXY must be an HTTP proxy URL")
    if _is_bypassed(target_url) and use_default_open:
        logger.debug("image download (direct, no_proxy): %s", target_url)
        return default_open(url, timeout=timeout)

    req_info: _ReqInfo = (
        url.get_method() if is_req else "GET",
        target_url,
        dict(url.header_items()) if is_req else {},
        url.data if is_req else None,
    )
    loop, session = _RUNTIME.ensure_started()
    return asyncio.run_coroutine_threadsafe(
        _fetch_image_async(session, req_info, proxy, timeout), loop
    ).result()
