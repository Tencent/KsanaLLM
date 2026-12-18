# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""ENABLE_GLOBAL_CACHE_HOOK=1 时拉起本地 Mooncake master + 持段 client。

部署形态
--------
* `GLOBAL_CACHE_SKIP_LOCAL_MASTER=0`（默认）：本进程独占本地 master，负责拉起
  `mooncake_master`，并**同时**拉起 `mooncake_client` 持有 KV pool。
  其它 serving/executor 一律作为 pure requester 读写这个 pool。
* `GLOBAL_CACHE_SKIP_LOCAL_MASTER=1`：master 与 client 都由外部部署（HA / 多机），
  这里**直接跳过、不启动也不清理任何进程**。

环境变量（只保留部署必需项；其余参数走 yaml）
--------------------------------------------
  ENABLE_GLOBAL_CACHE_HOOK        1 = 启用（默认 0）
  GLOBAL_CACHE_SKIP_LOCAL_MASTER  1 = master/client 由外部管理（默认 0）
  MOONCAKE_CLIENT_SEGMENT_SIZE_GB client 持段大小，单位 GB（默认 256）
  MOONCAKE_MASTER_BIN             master 可执行文件路径（默认包内 bin/ 或 PATH）
  KLLM_LOG_FILE                   日志目录（沿用）
  LD_LIBRARY_PATH                 动态库路径（沿用）

client 的 master 地址 / metadata / protocol / RDMA 设备名从 serving 的
`--config_file` 里读取 `setting.global_cache_connector.*`，与 engine 侧配置保持一致。
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# 线程数默认值。
DEFAULT_RPC_THREAD_NUM = 32
DEFAULT_MAX_THREADS = 32
# client 持段大小默认值（GB）：测试标定用的容量。
DEFAULT_CLIENT_SEGMENT_SIZE_GB = 256
# 强制清理旧 master 时，SIGTERM 之后等多久再 SIGKILL。
# 实测 mooncake_master 对 SIGTERM 没有及时响应（会等满整个宽限期），
# 因此这里给 5 秒就够，避免每次重启多等 10 秒。
_KILL_GRACE_SECONDS = 5
# 拉起后等待端口就绪的上限。
_READY_TIMEOUT_SECONDS = 90
_CLIENT_READY_TIMEOUT_SECONDS = 90


def _env(name: str, default: str | None = None) -> str | None:
    """读环境变量；空字符串视为未设置。"""
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _port_listening(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _detect_local_ip(master_addr: str) -> str:
    """Best-effort local IP towards the master (UDP connect does not send packets)."""
    host = master_addr
    port = "50051"
    if ":" in master_addr:
        host, port = master_addr.rsplit(":", 1)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((host, int(port)))
            return sock.getsockname()[0]
    except OSError as exc:
        logger.warning("[mooncake] detect local ip failed (%s), fall back to 127.0.0.1", exc)
        return "127.0.0.1"


def _config_file_from_argv() -> str:
    """从 serving 命令行里取出 --config_file（bootstrap 早于 EngineArgs 执行）。"""
    argv = os.sys.argv
    for i, arg in enumerate(argv):
        if arg == "--config_file" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--config_file="):
            return arg.split("=", 1)[1]
    return ""


def _connector_settings() -> dict:
    """读 yaml 的 setting.global_cache_connector，供 client 启动参数使用。"""
    settings = {
        "master_server_addr": "127.0.0.1:50051",
        "metadata_server": "http://127.0.0.1:8080/metadata",
        "protocol": "tcp",
        "rdma_devices": "",
        "tenant_id": "default",
    }
    path = _config_file_from_argv()
    if not path or not os.path.isfile(path):
        return settings
    try:
        import yaml  # noqa: PLC0415  (只在 bootstrap 需要时导入)

        with open(path, "r", encoding="utf-8") as fp:
            cfg = yaml.safe_load(fp) or {}
        gc = ((cfg.get("setting") or {}).get("global_cache_connector") or {})
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("[mooncake] read connector settings from %s failed: %s", path, exc)
        return settings
    master = gc.get("master_server_addr")
    if master:
        settings["master_server_addr"] = str(master)
    # client 的 metadata 方式必须与 serving 的 service_endpoint 一致：两端不一致时
    # （如 serving 为 P2PHANDSHAKE 而 client 走 HTTP metadata）传输会全部 TRANSFER_FAIL。
    # 因此直接跟随 service_endpoint，不做任何固定回退。
    endpoint = gc.get("service_endpoint")
    if endpoint:
        settings["metadata_server"] = str(endpoint)
    protocol = gc.get("protocol")
    if protocol:
        settings["protocol"] = str(protocol)
    devices = gc.get("rdma_devices")
    if devices:
        settings["rdma_devices"] = str(devices)
    tenant = gc.get("tenant_id")
    if tenant:
        settings["tenant_id"] = str(tenant)
    return settings


def _bin_path(env_name: str, name: str) -> Path:
    pkg = Path(__file__).resolve().parent
    env_bin = _env(env_name, "")
    packaged = pkg / "bin" / name
    which = shutil.which(name)
    if env_bin:
        return Path(env_bin)
    if packaged.is_file():
        return packaged
    if which:
        return Path(which)
    return packaged


def _log_dir() -> str:
    log_dir = "log"
    if os.environ.get("KLLM_LOG_FILE"):
        parent = os.path.dirname(os.path.abspath(os.environ["KLLM_LOG_FILE"]))
        if parent:
            log_dir = parent
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def _child_env() -> dict:
    env = os.environ.copy()
    lib = Path(__file__).resolve().parent / "lib"
    if lib.is_dir():
        old = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib}:{old}" if old else str(lib)
    return env


def _skip_local() -> bool:
    return _env("GLOBAL_CACHE_SKIP_LOCAL_MASTER", "0") == "1"


def _iter_master_pids(rpc_port: int) -> list[int]:
    """找出命令行里带 mooncake_master 且 rpc_port 匹配的进程（排除自己）。

    只按 /proc 里的 cmdline 判断，不依赖 pkill 之类的模式匹配，
    避免误杀名字相近的进程（例如 workspace daemon）。
    """
    pids: list[int] = []
    self_pid = os.getpid()
    marker = f"--rpc_port={rpc_port}"
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == self_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fp:
                raw = fp.read()
        except (OSError, PermissionError):
            continue
        if not raw:
            continue
        args = [part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part]
        if not args:
            continue
        # 第一个参数是可执行文件路径；必须真的是 mooncake_master。
        if "mooncake_master" not in os.path.basename(args[0]):
            continue
        if marker not in args:
            continue
        pids.append(pid)
    return pids


def _kill_stale_masters(rpc_port: int) -> None:
    """强制结束占用该 RPC 端口的旧 master。"""
    pids = _iter_master_pids(rpc_port)
    if not pids:
        return

    logger.warning("[mooncake] found stale master(s) on rpc_port=%s: %s, killing", rpc_port, pids)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError as exc:
            logger.warning("[mooncake] SIGTERM pid=%s failed: %s", pid, exc)

    deadline = time.time() + _KILL_GRACE_SECONDS
    while time.time() < deadline:
        alive = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
        if not alive:
            logger.info("[mooncake] stale master(s) exited gracefully: %s", pids)
            return
        time.sleep(0.2)

    alive = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
    for pid in alive:
        try:
            logger.warning("[mooncake] SIGTERM timeout, SIGKILL pid=%s", pid)
            os.kill(pid, signal.SIGKILL)
        except OSError as exc:
            logger.warning("[mooncake] SIGKILL pid=%s failed: %s", pid, exc)

    # 等端口真正释放，避免新 master 绑定时 EADDRINUSE。
    deadline = time.time() + 5
    while time.time() < deadline:
        if not _port_listening("127.0.0.1", rpc_port):
            break
        time.sleep(0.2)


def ensure_mooncake_master(
    http_port: int | None = None,
    rpc_port: int | None = None,
    metrics_port: int | None = None,
) -> None:
    """Hook 开启且本进程负责 master 时拉起 mooncake_master。

    * 外部管理（GLOBAL_CACHE_SKIP_LOCAL_MASTER=1）：直接返回，不启动也不杀任何进程。
    * 端口已在监听：复用现有 master，不杀旧进程。
    """
    if os.environ.get("ENABLE_GLOBAL_CACHE_HOOK", "0") != "1":
        return

    if _skip_local():
        logger.info("[mooncake] skip local master/client (GLOBAL_CACHE_SKIP_LOCAL_MASTER=1)")
        return

    if http_port is None or rpc_port is None or metrics_port is None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--mooncake-http-port", type=int, default=8080)
        parser.add_argument("--mooncake-rpc-port", type=int, default=50051)
        parser.add_argument("--mooncake-metrics-port", type=int, default=9003)
        args, _ = parser.parse_known_args()
        http_port = http_port if http_port is not None else args.mooncake_http_port
        rpc_port = rpc_port if rpc_port is not None else args.mooncake_rpc_port
        metrics_port = metrics_port if metrics_port is not None else args.mooncake_metrics_port

    # 与 base 一致：先清理同端口的旧 master（无论它是否还在监听），再拉起新的。
    _kill_stale_masters(rpc_port)

    master_bin = _bin_path("MOONCAKE_MASTER_BIN", "mooncake_master")
    if not master_bin.is_file():
        raise RuntimeError(
            f"mooncake_master not found at {master_bin}; set MOONCAKE_MASTER_BIN, "
            "install into PATH, or reinstall the ksana_llm wheel"
        )

    log_path = os.path.join(_log_dir(), "mooncake_master.log")
    cmd = [
        str(master_bin),
        "--enable_http_metadata_server=true",
        "--http_metadata_server_host=0.0.0.0",
        f"--http_metadata_server_port={http_port}",
        f"--rpc_port={rpc_port}",
        # ylt dual-stack on 0.0.0.0 binds IPv6 then IPv4 -> EADDRINUSE, master exits 1.
        "--rpc_address=127.0.0.1",
        f"--rpc_thread_num={DEFAULT_RPC_THREAD_NUM}",
        f"--max_threads={DEFAULT_MAX_THREADS}",
        f"--metrics_port={metrics_port}",
        "--enable_metric_reporting=false",
    ]
    logger.info("[mooncake] launching master: %s", " ".join(cmd))

    with open(log_path, "a", encoding="utf-8") as log_fp:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=_child_env(),
        )

    # 日志里的 "Master service started" 早于 WrappedMasterService 构造与 RPC bind；
    # 以 127.0.0.1:rpc_port 能 TCP 连通为准，避免 Client::Create 打到半初始化 master。
    for i in range(1, _READY_TIMEOUT_SECONDS + 1):
        if proc.poll() is not None:
            raise RuntimeError(f"mooncake_master exited early, see {log_path}")
        if _port_listening("127.0.0.1", rpc_port):
            logger.info("[mooncake] master pid=%s rpc listening (%ss)", proc.pid, i)
            return
        time.sleep(1)
    raise RuntimeError(f"mooncake_master rpc {rpc_port} not listening within {_READY_TIMEOUT_SECONDS}s, "
                       f"see {log_path}")


def ensure_mooncake_client() -> None:
    """与本地 master 一起拉起持段 client（pure requester 之外唯一的容量来源）。

    * 外部管理（GLOBAL_CACHE_SKIP_LOCAL_MASTER=1）：直接返回，不启动也不杀任何进程。
    * client 端口已在监听：复用它（它持有的就是当前 KV pool）。
    * 段大小取 MOONCAKE_CLIENT_SEGMENT_SIZE_GB（GB），<=0 表示不启动 client。
    """
    if os.environ.get("ENABLE_GLOBAL_CACHE_HOOK", "0") != "1":
        return
    if _skip_local():
        logger.info("[mooncake] skip local client (GLOBAL_CACHE_SKIP_LOCAL_MASTER=1)")
        return

    try:
        segment_gb = int(_env("MOONCAKE_CLIENT_SEGMENT_SIZE_GB", str(DEFAULT_CLIENT_SEGMENT_SIZE_GB)))
    except ValueError:
        logger.warning("[mooncake] invalid MOONCAKE_CLIENT_SEGMENT_SIZE_GB, fallback to %sGB",
                       DEFAULT_CLIENT_SEGMENT_SIZE_GB)
        segment_gb = DEFAULT_CLIENT_SEGMENT_SIZE_GB
    if segment_gb <= 0:
        logger.warning("[mooncake] MOONCAKE_CLIENT_SEGMENT_SIZE_GB<=0, skip store client; "
                       "the store will have no segment and every Put fails")
        return

    settings = _connector_settings()
    master_addr = settings["master_server_addr"]
    host = _detect_local_ip(master_addr)
    port = 50052
    if _port_listening(host, port) or _port_listening("127.0.0.1", port):
        logger.info("[mooncake] store client already listening on %s:%s, reuse it", host, port)
        return

    client_bin = _bin_path("MOONCAKE_CLIENT_BIN", "mooncake_client")
    if not client_bin.is_file():
        raise RuntimeError(
            f"mooncake_client not found at {client_bin}; install into PATH or reinstall the ksana_llm wheel"
        )

    log_path = os.path.join(_log_dir(), "mooncake_client.log")
    cmd = [
        str(client_bin),
        f"--host={host}:{port}",
        f"--port={port}",
        f"--master_server_address={master_addr}",
        f"--metadata_server={settings['metadata_server']}",
        f"--protocol={settings['protocol']}",
        f"--global_segment_size={segment_gb} GB",
        "--local_buffer_size=0",
        f"--tenant_id={settings['tenant_id']}",
    ]
    if settings["rdma_devices"]:
        cmd.append(f"--device_names={settings['rdma_devices']}")

    env = _child_env()
    # RDMA 发现参数（与 engine 侧一致的默认值）。
    env.setdefault("MC_MS_AUTO_DISC", "1")
    env.setdefault("MC_GID_INDEX", "3")
    env.setdefault("MC_DISABLE_HUGETLB", "1")
    if settings["rdma_devices"]:
        env.setdefault("MC_MS_FILTERS", settings["rdma_devices"])

    logger.info("[mooncake] launching store client: %s", " ".join(cmd))
    with open(log_path, "a", encoding="utf-8") as log_fp:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )

    # 端口起来代表 RealClient setup + MountSegment 完成（RPC server 在 setup 之后才 bind）。
    for i in range(1, _CLIENT_READY_TIMEOUT_SECONDS + 1):
        if proc.poll() is not None:
            raise RuntimeError(f"mooncake_client exited early, see {log_path}")
        if _port_listening(host, port) or _port_listening("127.0.0.1", port):
            logger.info("[mooncake] store client pid=%s listening (%ss), segment=%sGB", proc.pid, i, segment_gb)
            return
        time.sleep(1)
    raise RuntimeError(f"mooncake_client not listening within {_CLIENT_READY_TIMEOUT_SECONDS}s, see {log_path}")
