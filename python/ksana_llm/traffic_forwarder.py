# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""One-way, fire-and-forget HTTP traffic forwarding for Ksana LLMService."""

import asyncio
import logging
import math
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit

import aiohttp
from multidict import CIMultiDict

logger = logging.getLogger(__name__)

# Default inference endpoints eligible for traffic forwarding.
DEFAULT_FORWARD_PATHS: Tuple[str, ...] = (
    "/generate",
    "/forward",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
)

# Operational / control / health endpoints that must never be forwarded to
# prevent self-inflicted control loops or probe amplification.
EXCLUDED_FORWARD_PATHS = frozenset({
    "/traffic_forward",
    "/clear_cache",
    "/health",
    "/docs",
    "/openapi.json",
    "/redoc",
})

# Marker header added to forwarded requests to break accidental forwarding loops.
FORWARDED_LOOP_HEADER = "x-ksana-traffic-forwarded"

# Hop-by-hop headers stripped when mirroring incoming HTTP requests.
HOP_BY_HOP_HEADERS = frozenset({
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "upgrade",
})

DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_PENDING = 1024
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_SAMPLE_RATE = 1.0
_FAILURE_LOG_INTERVAL_SECONDS = 30.0

_ALLOWED_CONFIG_KEYS = frozenset({
    "enabled",
    "target",
    "targets",
    "paths",
    "sample_rate",
    "timeout_seconds",
    "timeout",
    "max_pending",
    "max_body_bytes",
    "preserve_headers",
})


def _normalize_path(path: str) -> str:
    if not path:
        return "/"
    if path == "/":
        return "/"
    return path.rstrip("/") or "/"


def _validate_target_url(raw_url: Any) -> str:
    if not isinstance(raw_url, str):
        raise ValueError("target URL must be a string")
    url = raw_url.strip()
    if not url:
        raise ValueError("target URL must not be empty")
    if any(ch.isspace() for ch in url):
        raise ValueError("target URL must not contain whitespace: %r" % raw_url)
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError("target URL scheme must be http or https: %r" % raw_url)
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("target URL must include host: %r" % raw_url)
    if parsed.query or parsed.fragment:
        raise ValueError("target base URL must not include query or fragment: %r" % raw_url)
    base_path = parsed.path.rstrip("/")
    return "%s://%s%s" % (scheme, parsed.netloc, base_path)


def _validate_targets(raw_targets: Any) -> List[str]:
    if not isinstance(raw_targets, list):
        raise ValueError("'targets' must be a list of URL strings")
    normalized: List[str] = []
    seen: Set[str] = set()
    for item in raw_targets:
        url = _validate_target_url(item)
        if url not in seen:
            seen.add(url)
            normalized.append(url)
    return normalized


def _validate_paths(raw_paths: Any) -> List[str]:
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError("'paths' must be a non-empty list of path strings")
    normalized: List[str] = []
    seen: Set[str] = set()
    for item in raw_paths:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("each entry in 'paths' must be a non-empty string")
        entry = item.strip()
        if entry == "*":
            norm = "*"
        else:
            if not entry.startswith("/"):
                raise ValueError("path entry must start with '/' or be '*': %r" % item)
            if entry.endswith("/*"):
                base = _normalize_path(entry[:-2])
                norm = "/*" if base == "/" else (base + "/*")
            else:
                norm = _normalize_path(entry)
                if norm in EXCLUDED_FORWARD_PATHS:
                    raise ValueError("path %r cannot be forwarded" % norm)
        if norm not in seen:
            seen.add(norm)
            normalized.append(norm)
    return normalized


def _validate_float(value: Any, name: str, *, min_value: float, max_value: Optional[float] = None,
                    allow_min: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%r must be a number" % name)
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("%r must be finite" % name)
    if allow_min:
        if num < min_value:
            raise ValueError("%r must be >= %s" % (name, min_value))
    else:
        if num <= min_value:
            raise ValueError("%r must be > %s" % (name, min_value))
    if max_value is not None and num > max_value:
        raise ValueError("%r must be <= %s" % (name, max_value))
    return num


def _validate_int(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%r must be an integer" % name)
    if value < min_value:
        raise ValueError("%r must be >= %s" % (name, min_value))
    return value


def _path_matches(path: str, patterns: Sequence[str]) -> bool:
    norm = _normalize_path(path)
    if norm in EXCLUDED_FORWARD_PATHS:
        return False
    for pattern in patterns:
        if pattern == "*":
            return True
        if pattern.endswith("/*"):
            prefix = pattern[:-1]
            if norm.startswith(prefix) or (norm + "/") == prefix:
                return True
        elif norm == pattern:
            return True
    return False


class TrafficForwarder:
    """Manages configuration and one-way async dispatch of mirrored HTTP traffic."""

    def __init__(self) -> None:
        self._enabled: bool = False
        self._targets: List[str] = []
        self._paths: List[str] = list(DEFAULT_FORWARD_PATHS)
        self._sample_rate: float = DEFAULT_SAMPLE_RATE
        self._timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
        self._max_pending: int = DEFAULT_MAX_PENDING
        self._max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
        self._preserve_headers: bool = True

        self._session: Optional[aiohttp.ClientSession] = None
        self._session_loop: Optional[asyncio.AbstractEventLoop] = None
        self._pending_tasks: Set[asyncio.Task] = set()
        self._last_failure_log_ts: float = 0.0

        self._stats: Dict[str, int] = {
            "matched_total": 0,
            "dispatched_total": 0,
            "sent_ok": 0,
            "failed_send": 0,
            "dropped_queue_full": 0,
            "skipped_loop": 0,
            "skipped_sampled_out": 0,
            "skipped_body_too_large": 0,
        }

    @property
    def max_body_bytes(self) -> int:
        return self._max_body_bytes

    def snapshot(self) -> Dict[str, Any]:
        """Return current configuration and runtime counters."""
        stats = dict(self._stats)
        stats["pending"] = len(self._pending_tasks)
        return {
            "status": "ok",
            "enabled": self._enabled,
            "targets": list(self._targets),
            "paths": list(self._paths),
            "sample_rate": self._sample_rate,
            "timeout_seconds": self._timeout_seconds,
            "max_pending": self._max_pending,
            "max_body_bytes": self._max_body_bytes,
            "preserve_headers": self._preserve_headers,
            "stats": stats,
        }

    def configure(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and apply a configuration update from POST /traffic_forward."""
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")

        unknown_keys = sorted(set(payload.keys()) - _ALLOWED_CONFIG_KEYS)
        if unknown_keys:
            raise ValueError("Unsupported parameter(s): %s" % ", ".join(unknown_keys))

        has_target = "target" in payload and payload["target"] is not None
        has_targets = "targets" in payload and payload["targets"] is not None
        if has_target and has_targets:
            raise ValueError("Specify either 'target' or 'targets', not both")

        new_targets = list(self._targets)
        targets_explicitly_set = False
        if has_target:
            new_targets = [_validate_target_url(payload["target"])]
            targets_explicitly_set = True
        elif has_targets:
            new_targets = _validate_targets(payload["targets"])
            targets_explicitly_set = True

        new_paths = list(self._paths)
        if "paths" in payload and payload["paths"] is not None:
            new_paths = _validate_paths(payload["paths"])

        new_sample_rate = self._sample_rate
        if "sample_rate" in payload and payload["sample_rate"] is not None:
            new_sample_rate = _validate_float(
                payload["sample_rate"], "sample_rate", min_value=0.0, max_value=1.0, allow_min=True
            )

        timeout_raw = payload.get("timeout_seconds")
        if timeout_raw is None and "timeout" in payload:
            timeout_raw = payload.get("timeout")
        new_timeout = self._timeout_seconds
        if timeout_raw is not None:
            new_timeout = _validate_float(
                timeout_raw, "timeout_seconds", min_value=0.0, allow_min=False
            )

        new_max_pending = self._max_pending
        if "max_pending" in payload and payload["max_pending"] is not None:
            new_max_pending = _validate_int(payload["max_pending"], "max_pending", min_value=1)

        new_max_body_bytes = self._max_body_bytes
        if "max_body_bytes" in payload and payload["max_body_bytes"] is not None:
            new_max_body_bytes = _validate_int(payload["max_body_bytes"], "max_body_bytes", min_value=0)

        new_preserve_headers = self._preserve_headers
        if "preserve_headers" in payload and payload["preserve_headers"] is not None:
            if not isinstance(payload["preserve_headers"], bool):
                raise ValueError("'preserve_headers' must be a boolean")
            new_preserve_headers = payload["preserve_headers"]

        if "enabled" in payload and payload["enabled"] is not None:
            if not isinstance(payload["enabled"], bool):
                raise ValueError("'enabled' must be a boolean")
            new_enabled = payload["enabled"]
        elif targets_explicitly_set:
            new_enabled = bool(new_targets)
        else:
            new_enabled = self._enabled

        if new_enabled and not new_targets:
            raise ValueError("At least one target URL is required when enabling traffic forwarding")

        self._enabled = new_enabled
        self._targets = new_targets
        self._paths = new_paths
        self._sample_rate = new_sample_rate
        self._timeout_seconds = new_timeout
        self._max_pending = new_max_pending
        self._max_body_bytes = new_max_body_bytes
        self._preserve_headers = new_preserve_headers
        return self.snapshot()

    def disable_and_clear(self) -> Dict[str, Any]:
        """Disable traffic forwarding and clear configured target URLs."""
        self._enabled = False
        self._targets = []
        return self.snapshot()

    def should_consider(self, scope: Dict[str, Any]) -> bool:
        """Fast-path check whether an ASGI HTTP scope should be mirrored."""
        if not self._enabled or not self._targets:
            return False

        path = scope.get("path", "/")
        if not _path_matches(path, self._paths):
            return False

        for key_bytes, _ in scope.get("headers", ()):
            if key_bytes.lower() == FORWARDED_LOOP_HEADER.encode("latin-1"):
                self._stats["skipped_loop"] += 1
                return False

        if self._sample_rate <= 0.0:
            self._stats["skipped_sampled_out"] += 1
            return False
        if self._sample_rate < 1.0 and random.random() >= self._sample_rate:
            self._stats["skipped_sampled_out"] += 1
            return False

        return True

    def record_body_too_large(self) -> None:
        self._stats["skipped_body_too_large"] += 1

    def enqueue_request(
        self,
        *,
        method: str,
        path: str,
        query_bytes: bytes,
        raw_headers: Iterable[Tuple[bytes, bytes]],
        body: bytes,
    ) -> None:
        """Schedule non-blocking fire-and-forget forwarding to all configured targets."""
        if not self._enabled or not self._targets:
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        self._stats["matched_total"] += 1
        targets = list(self._targets)
        timeout_seconds = self._timeout_seconds
        max_pending = self._max_pending
        headers = self._build_headers(raw_headers, self._preserve_headers)
        query_suffix = ("?" + query_bytes.decode("latin-1")) if query_bytes else ""

        for target_base in targets:
            if len(self._pending_tasks) >= max_pending:
                self._stats["dropped_queue_full"] += 1
                continue
            target_url = f"{target_base}{path}{query_suffix}"
            self._stats["dispatched_total"] += 1
            task = loop.create_task(
                self._send_one(
                    target_url=target_url,
                    method=method,
                    headers=headers,
                    body=body,
                    timeout_seconds=timeout_seconds,
                )
            )
            self._pending_tasks.add(task)
            task.add_done_callback(self._on_task_done)

    @staticmethod
    def _build_headers(
        raw_headers: Iterable[Tuple[bytes, bytes]],
        preserve_headers: bool,
    ) -> CIMultiDict:
        headers = CIMultiDict()
        for key_bytes, val_bytes in raw_headers:
            key = key_bytes.decode("latin-1")
            key_lower = key.lower()
            if key_lower in HOP_BY_HOP_HEADERS or key_lower == FORWARDED_LOOP_HEADER:
                continue
            if not preserve_headers and key_lower not in ("content-type", "content-encoding"):
                continue
            headers.add(key, val_bytes.decode("latin-1"))
        headers.add("X-Ksana-Traffic-Forwarded", "1")
        return headers

    def _on_task_done(self, task: asyncio.Task) -> None:
        self._pending_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.debug("Unexpected traffic forward task error: %r", exc)

    async def _get_or_create_session(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        if self._session is not None and not self._session.closed and self._session_loop is loop:
            return self._session
        if self._session is not None and not self._session.closed:
            if self._session_loop is loop:
                await self._session.close()
        connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300)
        self._session = aiohttp.ClientSession(connector=connector)
        self._session_loop = loop
        return self._session

    def _log_send_failure(self, target_url: str, exc: Exception) -> None:
        now = time.monotonic()
        if now - self._last_failure_log_ts >= _FAILURE_LOG_INTERVAL_SECONDS:
            self._last_failure_log_ts = now
            logger.warning("Traffic forward send to %s failed: %r", target_url, exc)
        else:
            logger.debug("Traffic forward send to %s failed: %r", target_url, exc)

    async def _send_one(
        self,
        *,
        target_url: str,
        method: str,
        headers: CIMultiDict,
        body: bytes,
        timeout_seconds: float,
    ) -> None:
        try:
            session = await self._get_or_create_session()
            timeout = aiohttp.ClientTimeout(total=timeout_seconds)
            async with session.request(
                method=method,
                url=target_url,
                headers=headers,
                data=body if body else None,
                timeout=timeout,
                allow_redirects=False,
            ) as _resp:
                # Fire-and-forget: do not read, decode, or process the response.
                pass
            self._stats["sent_ok"] += 1
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError, RuntimeError) as exc:
            self._stats["failed_send"] += 1
            self._log_send_failure(target_url, exc)

    async def drain(self, timeout: Optional[float] = 2.0) -> None:
        """Wait briefly for active background forwarding tasks (primarily for tests/shutdown)."""
        if not self._pending_tasks:
            return
        tasks = list(self._pending_tasks)
        await asyncio.wait(tasks, timeout=timeout)

    async def close(self) -> None:
        """Cancel pending forwarding tasks and close the underlying HTTP session."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        tasks = [task for task in list(self._pending_tasks) if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks and loop is not None:
            same_loop_tasks = [task for task in tasks if task.get_loop() is loop]
            if same_loop_tasks:
                await asyncio.gather(*same_loop_tasks, return_exceptions=True)
        self._pending_tasks.clear()

        if self._session is not None and not self._session.closed:
            if loop is not None and self._session_loop is loop:
                await self._session.close()
        self._session = None
        self._session_loop = None


class TrafficForwardMiddleware:
    """Pure ASGI middleware that tees incoming request bodies for one-way forwarding."""

    def __init__(self, app: Any, forwarder: TrafficForwarder) -> None:
        self.app = app
        self.forwarder = forwarder

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or not self.forwarder.should_consider(scope):
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        raw_path = scope.get("raw_path")
        if raw_path:
            path = raw_path.split(b"?", 1)[0].decode("latin-1")
        else:
            path = scope.get("path", "/")
        if not path.startswith("/"):
            path = "/" + path
        query_bytes = scope.get("query_string", b"") or b""
        raw_headers = list(scope.get("headers", ()))
        max_body_bytes = self.forwarder.max_body_bytes

        body_chunks: List[bytes] = []
        body_size = 0
        body_too_large = False
        dispatched = False

        def _dispatch_once() -> None:
            nonlocal dispatched
            if dispatched:
                return
            dispatched = True
            if body_too_large:
                self.forwarder.record_body_too_large()
                return
            payload = b"".join(body_chunks)
            body_chunks.clear()
            self.forwarder.enqueue_request(
                method=method,
                path=path,
                query_bytes=query_bytes,
                raw_headers=raw_headers,
                body=payload,
            )

        async def tee_receive() -> Dict[str, Any]:
            nonlocal body_size, body_too_large
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                if chunk and not body_too_large:
                    body_size += len(chunk)
                    if body_size > max_body_bytes:
                        body_too_large = True
                        body_chunks.clear()
                    else:
                        body_chunks.append(chunk)
                if not message.get("more_body", False):
                    _dispatch_once()
            return message

        try:
            await self.app(scope, tee_receive, send)
        finally:
            if not dispatched and method in ("GET", "HEAD", "DELETE", "OPTIONS"):
                _dispatch_once()
