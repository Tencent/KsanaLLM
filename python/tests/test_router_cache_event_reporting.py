# Copyright 2026 Tencent Inc.  All rights reserved.
"""Live Worker integration test verifying:
1. Basic Register (HTTP + gRPC addresses & EngineDescriptor)
2. Basic Report (KV events BlockStored/BlockRemoved + LoadRecord/ping-pong)
3. Multimodal pool Register ("KSANA_AGENT_ENABLE_MULTIMODAL": "true")
4. Large-input pool Register ("KSANA_AGENT_ENABLE_LARGE_INPUT": "true")
"""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
MOCK_AGENT = REPO_ROOT / "tools" / "mock_router_agent.py"
SERVING_SERVER = REPO_ROOT / "python" / "serving_server.py"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_model_dir() -> Optional[Path]:
    candidates = [
        os.environ.get("KSANA_TEST_MODEL_DIR", ""),
        "/model/qwen1.5-hf/0.5B-Chat",
        "/data1/models/Qwen1.5-0.5B-Chat-16519",
    ]
    for path in candidates:
        if path and Path(path).is_dir():
            return Path(path)
    return None


def _has_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except (ImportError, RuntimeError, OSError):
        return False


def _pick_free_gpu() -> Optional[str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        best = max(
            ((int(line.split(",")[1]), line.split(",")[0].strip()) for line in out.strip().splitlines() if "," in line),
            default=(0, ""),
        )
        return best[1] or None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _build_lib_dirs() -> List[Path]:
    dirs = []
    if os.environ.get("KSANA_BUILD_DIR"):
        dirs.append(Path(os.environ["KSANA_BUILD_DIR"]) / "lib")
    dirs.extend(
        [
            REPO_ROOT / "build" / "lib",
            REPO_ROOT / "python" / "ksana_llm",
            REPO_ROOT / "python" / "lib",
        ]
    )
    for ld in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if ld:
            dirs.append(Path(ld))
    return dirs


def _has_grpc_endpoint_plugin() -> bool:
    return any((d / "libgrpc_endpoint.so").is_file() for d in _build_lib_dirs())


def test_worker_register_report_and_resource_pools_via_mock_agent():
    if not _has_gpu():
        pytest.skip("CUDA GPU is required for live Worker Register/Report integration test")
    model_dir = _resolve_model_dir()
    if model_dir is None:
        pytest.skip("Qwen1.5-0.5B-Chat test model directory not found")
    if not _has_grpc_endpoint_plugin():
        pytest.skip("libgrpc_endpoint.so not found (build with -DWITH_GRPC_ENDPOINT=ON)")

    served_model = model_dir.name
    http_port = _find_free_port()
    grpc_port = _find_free_port()
    while grpc_port == http_port:
        grpc_port = _find_free_port()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ce_dir = tmp_path / "ce"
        ce_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = tmp_path / "worker.yaml"
        ready_file = tmp_path / "agent_ready.json"
        summary_file = tmp_path / "agent_summary.json"
        worker_log = tmp_path / "worker.log"
        agent_log = tmp_path / "agent.log"

        cfg_path.write_text(
            f"""setting:
  batch_scheduler:
    scheduler_type: 1
    schedule_strategy: 0
    waiting_timeout_in_ms: 3600000
    max_waiting_queue_len: 128
    max_step_tokens: 4096
    max_token_len: 4096
    max_batch_size: 32
    swapout_block_threshold: 1.0
    swapin_block_threshold: 2.0
    launch_block_threshold: 2.0
    enable_auto_prefix_cache: true
    split_fuse_token_num: 0
    swap_threadpool_size: 4
    preempt_mode: 0
    min_flexible_cache_num: 0
  block_manager:
    block_token_num: 16
    reserved_device_memory_ratio: 0.3
    block_device_memory_ratio: -1.0
    block_host_memory_factor: 0.0
  quantization_config:
    kv_cache:
      dtype: auto
    weight:
      quant_method: null
  endpoint_type: python
  global:
    tensor_para_size: 1
    expert_para_size: 1
    attn_data_para_size: 1
    pipeline_para_size: 1
    enable_lora_adapter: false
    embed_tokens_use_cpu: false
    enable_cuda_graph: false
    is_version_report: false
  profiler:
    stat_interval_second: 0
model_spec:
  base_model:
    model_name: {served_model}
    model_dir: {model_dir}
  lora_models: null
"""
        )

        env = os.environ.copy()
        for var in (
            "http_proxy",
            "https_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "KSANA_AGENT_ENABLE_MULTIMODAL",
            "KSANA_AGENT_ENABLE_LARGE_INPUT",
        ):
            env.pop(var, None)
        lib_dirs = [str(d) for d in _build_lib_dirs() if d.is_dir()]
        py_paths = [str(REPO_ROOT / "python"), *lib_dirs]
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(py_paths)
        env["LD_LIBRARY_PATH"] = ":".join([*lib_dirs, env.get("LD_LIBRARY_PATH", "")])
        free_gpu = _pick_free_gpu()
        if free_gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = free_gpu

        worker_proc = None
        agent_proc = None
        try:
            with worker_log.open("w") as wf, agent_log.open("w") as af:
                worker_proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(SERVING_SERVER),
                        "--config_file",
                        str(cfg_path),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(http_port),
                        "--grpc-port",
                        str(grpc_port),
                        "--grpc-host",
                        "127.0.0.1",
                        "--cache-event-dir",
                        str(ce_dir),
                        "--cache-event-request-host",
                        "127.0.0.1",
                        "--served-model-name",
                        served_model,
                    ],
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdout=wf,
                    stderr=subprocess.STDOUT,
                )

                agent_proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(MOCK_AGENT),
                        "--cache-event-dir",
                        str(ce_dir),
                        "--ranks",
                        "1",
                        "--duration",
                        "0",
                        "--ping-interval",
                        "0.5",
                        "--ready-file",
                        str(ready_file),
                        "--output-json",
                        str(summary_file),
                        "--assert-valid",
                        "--verify-endpoints",
                        "--min-block-stored",
                        "1",
                        "--min-block-removed",
                        "1",
                        "--min-load-records",
                        "1",
                        "--min-ping-pongs",
                        "1",
                        "--expect-engine",
                        "ksanallm",
                        "--expect-http-port",
                        str(http_port),
                        "--expect-request-endpoint",
                        f"127.0.0.1:{grpc_port}",
                        "--expect-model-id",
                        served_model,
                    ],
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdout=af,
                    stderr=subprocess.STDOUT,
                )

            # Part 1: Wait for Register handshake + dual-port HTTP/gRPC endpoint verification.
            deadline = time.monotonic() + 180.0
            while time.monotonic() < deadline:
                if worker_proc.poll() is not None:
                    raise RuntimeError(
                        f"Worker exited early (rc={worker_proc.returncode}):\n{worker_log.read_text()[-4000:]}"
                    )
                if agent_proc.poll() is not None:
                    raise RuntimeError(
                        f"Mock agent exited early (rc={agent_proc.returncode}):\n{agent_log.read_text()[-4000:]}"
                    )
                if ready_file.is_file():
                    ready_data = json.loads(ready_file.read_text())
                    reg = ready_data.get("register", {})
                    assert reg.get("valid") is True, f"Register validation failed: {reg}"
                    assert reg.get("resource_pools") == ["ordinary"]
                    ep = reg.get("endpoints") or {}
                    assert ep.get("grpc_reachable") is True, f"gRPC register probe failed: {ep}"
                    assert ep.get("http_health_ok") is True, f"HTTP /health probe failed: {ep}"
                    assert ep.get("http_models_ok") is True, f"HTTP /v1/models probe failed: {ep}"
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError(
                    f"Timed out waiting for Worker + Mock Agent Register:\n{worker_log.read_text()[-4000:]}"
                )

            # Part 2: Trigger KV event + load Report via inference and /clear_cache.
            long_prefix = ("The quick brown fox jumps over the lazy dog. " * 12).strip()
            for q in ("Question 1: say ok.", "Question 2: say yes."):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{http_port}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": served_model,
                            "messages": [{"role": "user", "content": f"{long_prefix} {q}"}],
                            "max_tokens": 8,
                            "temperature": 0.0,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    assert resp.status == 200

            clear_req = urllib.request.Request(
                f"http://127.0.0.1:{http_port}/clear_cache",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(clear_req, timeout=30) as resp:
                assert resp.status == 200

            time.sleep(1.5)
            agent_proc.send_signal(signal.SIGTERM)
            rc = agent_proc.wait(timeout=15)
            assert rc == 0, f"mock_router_agent assertions failed (rc={rc}):\n{agent_log.read_text()}"

            summary = json.loads(summary_file.read_text())
            assert summary["register"]["valid"] is True
            assert summary["register"]["endpoints"]["grpc_reachable"] is True
            assert summary["register"]["endpoints"]["http_health_ok"] is True
            assert summary["register"]["endpoints"]["http_models_ok"] is True
            assert summary["report"]["seq_gaps"] == 0
            assert summary["report"]["all_load_invariants_valid"] is True
            assert summary["report"]["counts"]["block_stored"] >= 1
            assert summary["report"]["counts"]["block_removed"] >= 1
            assert summary["report"]["counts"]["load_records"] >= 1
            assert summary["report"]["counts"]["ping_pongs"] >= 1
            assert summary["block_stored_events"][0]["block_size"] == 16
            assert len(summary["block_stored_events"][0]["block_hashes"]) >= 1

            # Part 3: Multimodal resource pool registration (KSANA_AGENT_ENABLE_MULTIMODAL="true").
            mm_summary = tmp_path / "mm_summary.json"
            mm_env = dict(env, KSANA_AGENT_ENABLE_MULTIMODAL="true")
            mm_proc = subprocess.run(
                [
                    sys.executable,
                    str(MOCK_AGENT),
                    "--cache-event-dir",
                    str(ce_dir),
                    "--ranks",
                    "1",
                    "--duration",
                    "0.5",
                    "--ping-interval",
                    "0.5",
                    "--output-json",
                    str(mm_summary),
                    "--assert-register",
                    "--verify-endpoints",
                    "--expect-engine",
                    "ksanallm",
                    "--expect-http-port",
                    str(http_port),
                    "--expect-request-endpoint",
                    f"127.0.0.1:{grpc_port}",
                    "--expect-model-id",
                    served_model,
                ],
                cwd=str(REPO_ROOT),
                env=mm_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert mm_proc.returncode == 0, f"Multimodal register failed: {mm_proc.stderr}\n{mm_proc.stdout}"
            mm_data = json.loads(mm_summary.read_text())
            assert mm_data["register"]["valid"] is True
            assert mm_data["register"]["enable_multimodal"] is True
            assert mm_data["register"]["resource_pools"] == ["multimodal_http"]
            assert mm_data["register"]["endpoints"]["http_models_ok"] is True

            # Part 4: Large-input resource pool registration (KSANA_AGENT_ENABLE_LARGE_INPUT="true").
            li_summary = tmp_path / "li_summary.json"
            li_env = dict(env, KSANA_AGENT_ENABLE_LARGE_INPUT="true")
            li_proc = subprocess.run(
                [
                    sys.executable,
                    str(MOCK_AGENT),
                    "--cache-event-dir",
                    str(ce_dir),
                    "--ranks",
                    "1",
                    "--duration",
                    "0.5",
                    "--ping-interval",
                    "0.5",
                    "--output-json",
                    str(li_summary),
                    "--assert-register",
                    "--verify-endpoints",
                    "--expect-engine",
                    "ksanallm",
                    "--expect-http-port",
                    str(http_port),
                    "--expect-request-endpoint",
                    f"127.0.0.1:{grpc_port}",
                    "--expect-model-id",
                    served_model,
                ],
                cwd=str(REPO_ROOT),
                env=li_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert li_proc.returncode == 0, f"Large-input register failed: {li_proc.stderr}\n{li_proc.stdout}"
            li_data = json.loads(li_summary.read_text())
            assert li_data["register"]["valid"] is True
            assert li_data["register"]["enable_large_input"] is True
            assert li_data["register"]["resource_pools"] == ["ordinary", "large_input"]
            assert li_data["register"]["endpoints"]["grpc_reachable"] is True
        finally:
            if agent_proc is not None and agent_proc.poll() is None:
                agent_proc.terminate()
                agent_proc.wait(timeout=5)
            if worker_proc is not None and worker_proc.poll() is None:
                worker_proc.terminate()
                try:
                    worker_proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    worker_proc.kill()
                    worker_proc.wait(timeout=5)
