#!/usr/bin/env python3
"""Content-addressed cache for generated Triton/TileLang kernel artifacts.

The cmake skip stamp (``md5_sum/.<NAME>.md5sums``) only works when the same
output directory is reused on the same machine. This module puts the *finished*
per-job directory into a shared store so a fresh checkout, a new
``KSANA_TRITON_KERNEL_PATH`` or another machine can skip the generator run
entirely. That is what sccache cannot do for Triton: ptxas itself is only a few
hundredths of a second per kernel, the cost is Python start-up plus ``--tune``.

Backend is a plain Redis over a small RESP client (no ``redis`` dependency,
which matters because a stray ``LD_PRELOAD`` breaks conda's ssl module and any
third-party import would drag that in). Entries are tar archives of exactly the
files listed in the job's own md5 manifest, so what is restored is what the
stamp claims to describe.

Cache key = scheme version + job definition (command line and env with
machine-specific paths normalised) + source md5 + GPU compute capability +
driver version + an explicit ``KSANA_TRITON_CACHE_VERSION`` knob.

Environment:
  KSANA_TRITON_CACHE              on/off (default: on when an endpoint exists)
  KSANA_TRITON_CACHE_ENDPOINT     redis://host:port; falls back to
                                  SCCACHE_REDIS_ENDPOINT
  KSANA_TRITON_CACHE_PASSWORD     falls back to SCCACHE_REDIS_PASSWORD
  KSANA_TRITON_CACHE_DB           default 1, so sccache's DB 0 stays separate
  KSANA_TRITON_CACHE_TTL          seconds, default 0 (no expiry)
  KSANA_TRITON_CACHE_UPLOAD       default 1
  KSANA_TRITON_CACHE_DOWNLOAD     default 1
  KSANA_TRITON_CACHE_MAX_BYTES    largest single entry, default 512 MiB
  KSANA_TRITON_CACHE_VERSION      bump on Triton/CUDA upgrade, default "1"
  KSANA_TRITON_CACHE_ARCH         override the detected compute capability
  KSANA_TRITON_CACHE_TIMEOUT      socket timeout seconds, default 10
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import subprocess
import tarfile
import threading
from pathlib import Path, PurePosixPath

SCHEME = "v1"
ARCH_ENV = "KSANA_TRITON_CACHE_ARCH"
DEFAULT_PREFIX = "ksana:triton:"
DEFAULT_MAX_BYTES = 512 * 1024 * 1024


def _truthy(value: str, default: bool) -> bool:
    if value == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


class _RespError(RuntimeError):
    pass


class _Redis:
    """Minimal RESP client: GET/SET/AUTH/SELECT/PING, one connection per thread."""

    def __init__(self, host: str, port: int, db: int, password: str, timeout: float):
        self.host = host
        self.port = port
        self.db = db
        self.password = password
        self.timeout = timeout
        self._local = threading.local()

    def _conn(self) -> tuple[socket.socket, io.BufferedReader]:
        pair = getattr(self._local, "conn", None)
        if pair is not None:
            return pair
        sock = socket.create_connection((self.host, self.port), self.timeout)
        sock.settimeout(self.timeout)
        reader = sock.makefile("rb")
        pair = (sock, reader)
        self._local.conn = pair
        if self.password:
            self._roundtrip(b"AUTH", self.password.encode())
        if self.db:
            self._roundtrip(b"SELECT", str(self.db).encode())
        return pair

    def close(self) -> None:
        pair = getattr(self._local, "conn", None)
        self._local.conn = None
        if pair is not None:
            try:
                pair[1].close()
                pair[0].close()
            except OSError:
                pass

    def _roundtrip(self, *args: bytes):
        sock, reader = self._conn()
        out = [b"*%d\r\n" % len(args)]
        for arg in args:
            out.append(b"$%d\r\n%s\r\n" % (len(arg), arg))
        sock.sendall(b"".join(out))
        return self._read(reader)

    def _read(self, reader: io.BufferedReader):
        line = reader.readline()
        if not line:
            raise _RespError("connection closed by server")
        kind, payload = line[:1], line[1:].rstrip(b"\r\n")
        if kind == b"+":
            return payload
        if kind == b"-":
            raise _RespError(payload.decode("utf-8", "replace"))
        if kind == b":":
            return int(payload)
        if kind == b"$":
            size = int(payload)
            if size < 0:
                return None
            data = reader.read(size + 2)
            if len(data) != size + 2:
                raise _RespError("short read from server")
            return data[:-2]
        if kind == b"*":
            count = int(payload)
            if count < 0:
                return None
            return [self._read(reader) for _ in range(count)]
        raise _RespError(f"unexpected reply type {kind!r}")

    def get(self, key: str):
        return self._roundtrip(b"GET", key.encode())

    def set(self, key: str, value: bytes, ttl: int = 0) -> None:
        if ttl > 0:
            self._roundtrip(b"SET", key.encode(), value, b"EX", str(ttl).encode())
        else:
            self._roundtrip(b"SET", key.encode(), value)

    def ping(self) -> bool:
        try:
            self._roundtrip(b"PING")
            return True
        except (OSError, _RespError):
            return False

    def stat(self, key: str) -> tuple[bool, int]:
        """(exists, size-in-bytes) without transferring the value."""
        reply = self._roundtrip(b"STRLEN", key.encode())
        return (reply > 0, reply)


def parse_endpoint(raw: str) -> tuple[str, int, str]:
    """redis://[user:pass@]host:port[/db] -> (host, port, password)."""
    text = raw.strip()
    for scheme in ("redis://", "rediss://"):
        if text.startswith(scheme):
            text = text[len(scheme):]
            break
    password = ""
    if "@" in text:
        creds, text = text.rsplit("@", 1)
        if ":" in creds:
            password = creds.split(":", 1)[1]
        else:
            password = creds
    text = text.split("/", 1)[0]
    host, _, port = text.partition(":")
    return host or "127.0.0.1", int(port or "6379"), password


_arch_cache: dict[str, str] = {}
_arch_lock = threading.Lock()


def gpu_arch(gpu_spec: str) -> str:
    """Architecture identity of the first card in ``gpu_spec``.

    Returns "" when it cannot be determined. An empty value disables the cache
    for that job (see run_job): a placeholder like "unknown" would let every
    unidentifiable host share one key, which means handing one architecture
    another one's cubins.

    Cached per gpu_spec: probing spawns nvidia-smi/rocminfo, and the runner
    calls this once per job.
    """
    with _arch_lock:
        cached = _arch_cache.get(gpu_spec)
    if cached is not None:
        return cached
    arch = _detect_gpu_arch(gpu_spec)
    with _arch_lock:
        _arch_cache[gpu_spec] = arch
    return arch


def _detect_gpu_arch(gpu_spec: str) -> str:
    override = os.environ.get(ARCH_ENV, "").strip()
    if override:
        return override

    env = os.environ.copy()
    if gpu_spec:
        env["CUDA_VISIBLE_DEVICES"] = gpu_spec
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        out = None
    if out is not None and out.returncode == 0:
        lines = out.stdout.strip().splitlines()
        if lines and lines[0].strip():
            return lines[0].strip()

    return _hip_arch(gpu_spec)


def _hip_arch(gpu_spec: str) -> str:
    """gfx target of the selected DCU/HIP card, e.g. "gfx936"."""
    # CMake already resolved the target for this build; the same value on every
    # host means the same cubin, so preferring it keeps cross-host keys stable.
    for name in ("HIP_ARCHITECTURES", "CMAKE_HIP_ARCHITECTURES", "AMDGPU_TARGETS",
                 ARCH_ENV):
        value = os.environ.get(name, "").strip()
        if value:
            # CMake lists use ';', command lines use ','. Take the first target.
            return value.replace(";", ",").split(",")[0].strip()
    # rocminfo lists every agent; pick the one this job may use.
    try:
        out = subprocess.run(
            ["rocminfo"], capture_output=True, text=True, timeout=15
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if out.returncode != 0:
        return ""
    agents = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if line.startswith("Name:") and "gfx" in line:
            agents.append(line.split("gfx", 1)[1].strip().split()[0])
    if not agents:
        return ""
    if gpu_spec:
        try:
            index = int(gpu_spec.split(",")[0])
            if 0 <= index < len(agents):
                return "gfx" + agents[index]
        except ValueError:
            pass
    return "gfx" + agents[0]


def _driver_version() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if out.returncode != 0:
        return "unknown"
    first = out.stdout.strip().splitlines()
    return first[0].strip() if first else "unknown"


def _normalize_path(value: str, source_root: str, staging: str) -> str:
    """Replace machine-specific roots so two checkouts produce the same key."""
    if staging and value == staging:
        return "<OUT>"
    if source_root and value.startswith(source_root.rstrip("/") + "/"):
        return "<SRC>" + value[len(source_root.rstrip("/")):]
    if source_root and value == source_root.rstrip("/"):
        return "<SRC>"
    return value


class TritonCache:
    def __init__(
        self,
        redis: _Redis,
        prefix: str,
        ttl: int,
        upload: bool,
        download: bool,
        max_bytes: int,
        version: str,
    ):
        self.redis = redis
        self.prefix = prefix
        self.ttl = ttl
        self.upload = upload
        self.download = download
        self.max_bytes = max_bytes
        self.version = version
        self._driver = None

    # -- key ---------------------------------------------------------------
    def key_for(self, job: dict, arch: str) -> str:
        staging = job.get("artifact_dir") or ""
        root = job.get("source_root") or ""
        material = {
            "scheme": SCHEME,
            "version": self.version,
            "name": job.get("name"),
            "md5": job.get("md5_value"),
            "cwd": _normalize_path(job.get("cwd") or "", root, staging),
            "cmd": [_normalize_path(str(a), root, staging) for a in (job.get("cmd") or [])],
            "env": {
                str(k): _normalize_path(str(v), root, staging)
                for k, v in (job.get("env") or {}).items()
            },
            "multi_gpu": bool(job.get("multi_gpu")),
            "arch": arch,
            "driver": self._driver_version(),
        }
        blob = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
        return self.prefix + hashlib.sha256(blob).hexdigest()

    def _driver_version(self) -> str:
        if self._driver is None:
            self._driver = _driver_version()
        return self._driver

    # -- transfer ----------------------------------------------------------
    def fetch(self, key: str, dest_dir: str) -> bool:
        """Restore the archived job directory under ``dest_dir``. True on hit."""
        if not dest_dir:
            return False
        blob = self.redis.get(key)
        if blob is None:
            return False
        if len(blob) > self.max_bytes:
            return False
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        written = 0
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                rel = PurePosixPath(member.name)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"refusing unsafe archive path: {member.name}")
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                handle = tf.extractfile(member)
                if handle is None:
                    continue
                target.write_bytes(handle.read())
                written += 1
        return written > 0

    def store(self, key: str, src_dir: str, relatives: list[str]) -> bool:
        """Archive exactly ``relatives`` from ``src_dir`` into the cache."""
        if not src_dir or not relatives:
            return False
        base = Path(src_dir)
        buf = io.BytesIO()
        total = 0
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for rel in relatives:
                path = base / rel
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                total += size
                if total > self.max_bytes:
                    return False
                tf.add(str(path), arcname=rel, recursive=False)
        blob = buf.getvalue()
        if len(blob) > self.max_bytes:
            return False
        self.redis.set(key, blob, self.ttl)
        return True

    def describe(self) -> str:
        return (
            f"redis {self.redis.host}:{self.redis.port} db={self.redis.db} "
            f"prefix={self.prefix} ttl={self.ttl or 'none'} "
            f"download={int(self.download)} upload={int(self.upload)}"
        )


def cache_from_env() -> TritonCache | None:
    """Build the cache from the environment, or None when disabled/misconfigured."""
    endpoint = (
        os.environ.get("KSANA_TRITON_CACHE_ENDPOINT", "").strip()
        or os.environ.get("SCCACHE_REDIS_ENDPOINT", "").strip()
    )
    if not _truthy(os.environ.get("KSANA_TRITON_CACHE", "on"), True):
        return None
    if not endpoint:
        return None
    try:
        host, port, password = parse_endpoint(endpoint)
    except (ValueError, IndexError):
        return None
    password = (
        os.environ.get("KSANA_TRITON_CACHE_PASSWORD", "").strip()
        or os.environ.get("SCCACHE_REDIS_PASSWORD", "").strip()
        or password
    )
    db = int(os.environ.get("KSANA_TRITON_CACHE_DB", "1") or "1")
    ttl = int(os.environ.get("KSANA_TRITON_CACHE_TTL", "0") or "0")
    max_bytes = int(os.environ.get("KSANA_TRITON_CACHE_MAX_BYTES", str(DEFAULT_MAX_BYTES)))
    timeout = float(os.environ.get("KSANA_TRITON_CACHE_TIMEOUT", "10") or "10")
    redis = _Redis(host, port, db, password, timeout)
    return TritonCache(
        redis=redis,
        prefix=os.environ.get("KSANA_TRITON_CACHE_PREFIX", DEFAULT_PREFIX),
        ttl=ttl,
        upload=_truthy(os.environ.get("KSANA_TRITON_CACHE_UPLOAD", "1"), True),
        download=_truthy(os.environ.get("KSANA_TRITON_CACHE_DOWNLOAD", "1"), True),
        max_bytes=max_bytes,
        version=os.environ.get("KSANA_TRITON_CACHE_VERSION", "1") or "1",
    )


def parse_manifest(path: Path) -> list[str]:
    """Read "<md5>  <relpath>" lines written by commit_success."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    rels = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            rels.append(parts[1].strip())
    return rels
