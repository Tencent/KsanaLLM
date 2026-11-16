# pylint: disable=broad-except
# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Embedded encoder management utilities.

This module provides functions for the embedded encoder mode, where
serving_server automatically manages encoder subprocess lifecycle instead
of requiring separate manual encoder_server startup.
"""

import ctypes
import ctypes.util
import importlib.util
import os
import signal
import subprocess
import sys
import time

if __package__:
    from .config import encoder_settings
else:
    from ksana_encoder.config import encoder_settings

# Preserve the caller's devices before package bootstrap applies llm_gpu.
ORIGINAL_CUDA_VISIBLE_DEVICES = os.environ.get('CUDA_VISIBLE_DEVICES')
if ORIGINAL_CUDA_VISIBLE_DEVICES is not None:
    os.environ.setdefault('KSANA_ENCODER_VISIBLE_DEVICES', ORIGINAL_CUDA_VISIBLE_DEVICES)

try:
    from utilize.logger import get_logger
    logger = get_logger("ksana_encoder")
except ImportError:
    import logging
    logger = logging.getLogger("ksana_encoder")

# Cache libc handle at module level to avoid repeated lookups in preexec_fn.
try:
    _LIBC = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
except Exception:
    _LIBC = None


# Set by start_encoder_processes() so an encoder child stays recognizable even when
# it is re-exec'd by a wrapper (nsys, shell, ...).
_ENCODER_PROCESS_ENV = "KSANA_ENCODER_SERVER"


def _is_xpu_platform() -> bool:
    """Whether this Python can drive Kunlun XPU (torch_xmlir importable).

    Uses find_spec only: this runs before ``import torch``.
    """
    try:
        return importlib.util.find_spec("torch_xmlir") is not None
    except (ImportError, ValueError):
        return False


def _is_encoder_process() -> bool:
    if os.environ.get(_ENCODER_PROCESS_ENV) == "1":
        return True
    return os.path.basename(sys.argv[0] or "") == "encoder_server.py"


def _configure_visible_devices(devices, environment=None):
    """Do not create XPU_VISIBLE_DEVICES on NVIDIA: it selects Kunlun at bootstrap."""
    environment = os.environ if environment is None else environment
    kunlun = environment.get('XPU_VISIBLE_DEVICES') is not None
    if not kunlun:
        kunlun = _is_xpu_platform()
    environment['CUDA_VISIBLE_DEVICES'] = str(devices)
    if kunlun:
        environment['XPU_VISIBLE_DEVICES'] = str(devices)


def pre_configure_cuda():
    """Pre-read YAML config to set CUDA_VISIBLE_DEVICES before torch import.

    In embedded encoder mode the serving process is restricted to ``llm_gpu``
    and every encoder child to its own ``ENCODER_GPU``. llm_gpu and encoder_gpu
    may overlap (encoders then share device memory with the LLM); only
    ``reserved_device_memory_ratio`` has to leave room for the vision tower.

    This MUST happen before importing torch, as the CUDA runtime caches the
    device count at first initialization.
    """
    # Encoder subprocesses must not inherit the LLM device from the shared YAML.
    encoder_gpu = os.environ.get("ENCODER_GPU")
    if encoder_gpu is not None:
        if _is_encoder_process():
            _configure_visible_devices(encoder_gpu)
            return
        # A stale ENCODER_GPU (e.g. exported while testing encoders by hand) must
        # not pin the LLM serving process to a single device: that surfaces later
        # as "CUDA error 101: invalid device ordinal" once executors ask for
        # ranks >= 1, and as bogus cudaGetDeviceCount() warnings.
        logger.warning(
            "Ignoring ENCODER_GPU=%s outside an encoder process (stale env?); "
            "using model_spec.plugin_model.encoder.llm_gpu instead.", encoder_gpu)
        os.environ.pop("ENCODER_GPU", None)

    config_file = None
    for i, arg in enumerate(sys.argv):
        if arg == "--config_file" and i + 1 < len(sys.argv):
            config_file = sys.argv[i + 1]
            break
        if arg.startswith("--config_file="):
            config_file = arg.split("=", 1)[1]
            break

    if not config_file or not os.path.exists(config_file):
        return

    _, encoder_config = encoder_settings(config_file)
    llm_gpu = encoder_config.get("llm_gpu")
    if llm_gpu is not None:
        _configure_visible_devices(llm_gpu)
    elif encoder_config.get("encoder_gpu") is not None:
        # llm_gpu is optional for embedded encoders sharing the LLM devices: keep
        # the inherited device list and only note that they will share memory.
        logger.warning(
            "encoder_gpu is configured without llm_gpu: the LLM keeps the inherited "
            "device list and will share GPUs with the encoders."
        )


def _parse_gpu_list(value) -> list:
    """Split a comma separated GPU id string, dropping blanks."""
    if value is None:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _parse_encoder_endpoints(engine_args, *, warn_overlap=False):
    """Resolve each physical encoder GPU's port from the parent environment."""
    encoder_gpus = _parse_gpu_list(engine_args.encoder_gpu)
    _validate_encoder_gpus(encoder_gpus, getattr(engine_args, "llm_gpu", None) if warn_overlap else None)
    ports = []
    for gpu_id in encoder_gpus:
        name = f"KSANA_ENCODER_PORT_{gpu_id}"
        value = os.environ.get(name)
        if value is None or not value.isascii() or not value.isdigit():
            raise ValueError(f"{name} must be set to a TCP port in the range 1-65535")
        port = int(value)
        if not 1 <= port <= 65535:
            raise ValueError(f"{name} must be set to a TCP port in the range 1-65535")
        if port in ports:
            raise ValueError(f"{name} duplicates an encoder port: {port}")
        ports.append(port)
    return encoder_gpus, engine_args.host, ports


def _validate_encoder_gpus(encoder_gpus, llm_gpu=None) -> None:
    """Validate encoder_gpu entries and warn when they overlap llm_gpu.

    Overlap is supported: the vision encoder and the LLM simply share device
    memory, so reserved_device_memory_ratio has to leave room for the ViT.
    """
    if not encoder_gpus:
        raise ValueError("encoder_gpu is configured but empty")

    for gpu_id in encoder_gpus:
        if not gpu_id.isdigit():
            raise ValueError(
                f"Invalid encoder_gpu entry {gpu_id!r}: physical GPU ids are expected, "
                f"e.g. encoder_gpu: \"0,1,2,3\""
            )

    duplicates = sorted({g for g in encoder_gpus if encoder_gpus.count(g) > 1})
    if duplicates:
        raise ValueError(
            f"Duplicate encoder_gpu entries {duplicates}: one encoder process per GPU "
            f"is expected, otherwise they fight over the same device"
        )

    shared = [g for g in encoder_gpus if g in _parse_gpu_list(llm_gpu)]
    if shared:
        logger.warning(
            "encoder_gpu overlaps llm_gpu on GPU(s) %s. This is supported, but the "
            "vision encoder (~1GB ViT per GPU) shares device memory with the LLM: "
            "keep reserved_device_memory_ratio high enough and expect slightly "
            "lower KV capacity.", ",".join(shared)
        )


def _set_pdeathsig():
    """preexec_fn: set PR_SET_PDEATHSIG so the child receives SIGTERM
    when the parent dies (including SIGKILL)."""
    if _LIBC is not None:
        try:
            _LIBC.prctl(1, signal.SIGTERM)   # 1 == PR_SET_PDEATHSIG
        except Exception:
            pass


def start_encoder_processes(engine_args):
    """Start encoder subprocesses, one per GPU in *encoder_gpu*.

    Each encoder gets its own ``CUDA_VISIBLE_DEVICES`` and ZMQ port.

    Returns:
        list[subprocess.Popen]
    """
    encoder_gpus, host, ports = _parse_encoder_endpoints(engine_args, warn_overlap=True)

    encoder_script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "encoder_server.py",
    )
    if not os.path.exists(encoder_script):
        raise FileNotFoundError(
            f"Encoder server script not found: {encoder_script}"
        )

    procs = []
    for i, (gpu_id, port) in enumerate(zip(encoder_gpus, ports)):
        env = os.environ.copy()
        _configure_visible_devices(gpu_id, env)
        env["ENCODER_GPU"] = gpu_id
        # Marks the child as an encoder process so pre_configure_cuda() keeps
        # honoring ENCODER_GPU instead of treating it as stale shell state.
        env[_ENCODER_PROCESS_ENV] = "1"

        cmd = [
            sys.executable, "-u", encoder_script,
            "--config_file", engine_args.config_file,
            "--host", host,
            "--port", str(port),
        ]

        logger.info(f"Starting encoder {i} on GPU {gpu_id}, port {port}")
        proc = subprocess.Popen(cmd, env=env, preexec_fn=_set_pdeathsig)
        procs.append(proc)

    return procs


def wait_encoders_ready(engine_args, encoder_processes, timeout=120):
    """Block until every encoder's ZMQ ROUTER socket is reachable.

    Uses a per-encoder DEALER socket monitor watching for EVENT_CONNECTED.

    Raises:
        RuntimeError: If any encoder is unreachable or exits prematurely.
    """
    import zmq
    from zmq.utils.monitor import recv_monitor_message

    urls = build_encoder_urls(engine_args)

    ctx = zmq.Context()
    try:
        for i, url in enumerate(urls):
            sock = ctx.socket(zmq.DEALER)
            monitor = sock.get_monitor_socket()
            sock.connect(url)

            deadline = time.time() + timeout
            ready = False
            while time.time() < deadline:
                if monitor.poll(timeout=1000):
                    evt = recv_monitor_message(monitor)
                    if evt["event"] == zmq.EVENT_CONNECTED:
                        ready = True
                        break

                if (i < len(encoder_processes)
                        and encoder_processes[i].poll() is not None):
                    raise RuntimeError(
                        f"Encoder {i} ({url}) exited prematurely "
                        f"with return code {encoder_processes[i].returncode}"
                    )

            sock.disable_monitor()
            monitor.close()
            sock.close()

            if not ready:
                raise RuntimeError(
                    f"Encoder at {url} not ready within {timeout}s"
                )
            logger.info(f"Encoder {i} at {url} is ready")
    finally:
        ctx.term()


def build_encoder_urls(engine_args):
    """Build the encoder URL list from configuration.

    Embedded encoders are always local child processes, so a wildcard bind host
    (``0.0.0.0``) is rewritten to loopback for the connect URL. Connecting to
    ``0.0.0.0`` is not portable and fails on some stacks.

    Returns:
        list[str], e.g. ``["tcp://127.0.0.1:30000", "tcp://127.0.0.1:30001"]``
    """
    _, host, ports = _parse_encoder_endpoints(engine_args)
    connect_host = "127.0.0.1" if host in ("", "0.0.0.0", "::", "[::]") else host
    return [f"tcp://{connect_host}:{port}" for port in ports]


def cleanup_encoder_processes(encoder_processes):
    """Gracefully terminate, then force-kill encoder subprocesses."""
    for proc in encoder_processes:
        if proc.poll() is None:
            logger.info(f"Terminating encoder process (pid={proc.pid})")
            proc.terminate()
    for proc in encoder_processes:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning(f"Force killing encoder process (pid={proc.pid})")
            proc.kill()
