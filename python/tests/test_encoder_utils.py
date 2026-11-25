# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Tests for the embedded-encoder device/env bootstrap (ksana_encoder.utils).

Covers the two failure modes that made `encoder_gpu` look incompatible with
`llm_gpu`:

1. A stale ENCODER_GPU exported while starting encoders by hand used to pin the
   LLM serving process to a single device, which surfaces later as
   "CUDA error 101: invalid device ordinal".
2. XPU_VISIBLE_DEVICES used to be exported on NVIDIA hosts, making child
   processes take the Kunlun env path.
"""
import os
import sys
from types import SimpleNamespace

import pytest
import yaml

from ksana_encoder import utils


def write_config(tmp_path, llm_gpu="0,1,2,3,4,5,6,7"):
    config = tmp_path / "config.yaml"
    payload = {"setting": {"multimodal": {}}}
    if llm_gpu is not None:
        payload["setting"]["multimodal"]["llm_gpu"] = llm_gpu
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (
        "ENCODER_GPU",
        "CUDA_VISIBLE_DEVICES",
        "XPU_VISIBLE_DEVICES",
        utils._ENCODER_PROCESS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def test_stale_encoder_gpu_is_ignored_in_serving_process(monkeypatch, tmp_path):
    config = write_config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["serving_server.py", "--config_file", str(config)])
    monkeypatch.setenv("ENCODER_GPU", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    utils.pre_configure_cuda()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert "ENCODER_GPU" not in os.environ


def test_stale_encoder_gpu_is_ignored_for_executor_children(monkeypatch, tmp_path):
    """mp.spawn children re-import serving_server; they must see every LLM GPU."""
    config = write_config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["serving_server.py", "--config_file", str(config)])
    monkeypatch.setenv("ENCODER_GPU", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    utils.pre_configure_cuda()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"


def test_encoder_gpu_is_honored_in_encoder_process(monkeypatch, tmp_path):
    config = write_config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["encoder_server.py", "--config_file", str(config)])
    monkeypatch.setenv("ENCODER_GPU", "6")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")

    utils.pre_configure_cuda()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "6"


def test_encoder_gpu_is_honored_with_process_marker(monkeypatch, tmp_path):
    """A wrapper may rename argv; the subprocess marker keeps encoder mode."""
    config = write_config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["nsys", "--config_file", str(config)])
    monkeypatch.setenv(utils._ENCODER_PROCESS_ENV, "1")
    monkeypatch.setenv("ENCODER_GPU", "7")

    utils.pre_configure_cuda()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"


def test_xpu_visible_devices_not_exported_on_nvidia(monkeypatch, tmp_path):
    if utils._is_xpu_platform():
        pytest.skip("torch_xmlir is available: this is an XPU host")
    config = write_config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["serving_server.py", "--config_file", str(config)])

    utils.pre_configure_cuda()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert "XPU_VISIBLE_DEVICES" not in os.environ


def test_xpu_visible_devices_kept_in_sync_when_already_set(monkeypatch, tmp_path):
    config = write_config(tmp_path, llm_gpu="2")
    monkeypatch.setattr(sys, "argv", ["serving_server.py", "--config_file", str(config)])
    monkeypatch.setenv("XPU_VISIBLE_DEVICES", "0")

    utils.pre_configure_cuda()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"
    assert os.environ["XPU_VISIBLE_DEVICES"] == "2"


def test_overlapping_encoder_and_llm_gpus_is_allowed():
    utils._validate_encoder_gpus(["0", "1", "2"], llm_gpu="0,1,2")


def test_duplicate_encoder_gpus_are_rejected():
    with pytest.raises(ValueError, match="Duplicate encoder_gpu"):
        utils._validate_encoder_gpus(["0", "0"], llm_gpu="0,1")


def test_non_numeric_encoder_gpu_is_rejected():
    with pytest.raises(ValueError, match="physical GPU ids"):
        utils._validate_encoder_gpus(["cuda:0"], llm_gpu="0")


def test_empty_encoder_gpu_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        utils._validate_encoder_gpus([], llm_gpu="0")


def test_start_encoder_processes_shares_gpus_with_llm(monkeypatch, tmp_path):
    """llm_gpu == encoder_gpu must spawn one encoder per GPU on distinct ports."""
    config = write_config(tmp_path, llm_gpu="0,1,2,3,4,5,6,7")
    for i in range(8):
        monkeypatch.setenv(f"KSANA_ENCODER_PORT_{i}", str(30000 + i * 2))
    captured = []

    class FakeProc:
        returncode = None
        pid = 4321

        def poll(self):
            return None

    def fake_popen(cmd, env=None, preexec_fn=None):
        captured.append((cmd, env))
        return FakeProc()

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)

    args = type("Args", (), {
        "encoder_gpu": "0,1,2,3,4,5,6,7",
        "llm_gpu": "0,1,2,3,4,5,6,7",
        "host": "0.0.0.0",
        "encoder_base_port": 30000,
        "config_file": str(config),
    })()

    procs = utils.start_encoder_processes(args)

    assert len(procs) == 8
    for i, (cmd, env) in enumerate(captured):
        assert env["CUDA_VISIBLE_DEVICES"] == str(i)
        assert env["ENCODER_GPU"] == str(i)
        assert env[utils._ENCODER_PROCESS_ENV] == "1"
        assert cmd[cmd.index("--config_file") + 1] == str(config)
        assert cmd[cmd.index("--port") + 1] == str(30000 + i * 2)


def test_start_encoder_processes_rejects_duplicate_gpus(monkeypatch, tmp_path):
    config = write_config(tmp_path)
    monkeypatch.setattr(
        utils.subprocess, "Popen",
        lambda *a, **kw: pytest.fail("must not spawn on invalid config"),
    )
    args = type("Args", (), {
        "encoder_gpu": "6,6",
        "llm_gpu": "0,1",
        "host": "0.0.0.0",
        "encoder_base_port": 30000,
        "config_file": str(config),
    })()

    with pytest.raises(ValueError, match="Duplicate encoder_gpu"):
        utils.start_encoder_processes(args)


def test_encoder_endpoints_follow_physical_gpu_ids(monkeypatch):
    monkeypatch.setenv("KSANA_ENCODER_PORT_7", "33007")
    monkeypatch.setenv("KSANA_ENCODER_PORT_2", "31002")
    args = type("Args", (), {
        "encoder_gpu": "7,2",
        "host": "0.0.0.0",
        "encoder_base_port": 30000,
    })()

    encoder_gpus, host, ports = utils._parse_encoder_endpoints(args)
    urls = utils.build_encoder_urls(args)

    assert encoder_gpus == ["7", "2"]
    assert host == "0.0.0.0"
    assert ports == [33007, 31002]
    assert urls == ["tcp://127.0.0.1:33007", "tcp://127.0.0.1:31002"]


@pytest.mark.parametrize("value", [None, "", "abc", "0", "65536", "-1", "1.0"])
def test_invalid_encoder_port_fails_before_spawning(monkeypatch, tmp_path, value):
    if value is None:
        monkeypatch.delenv("KSANA_ENCODER_PORT_2", raising=False)
    else:
        monkeypatch.setenv("KSANA_ENCODER_PORT_2", value)
    monkeypatch.setenv("KSANA_ENCODER_PORT_7", "33007")
    monkeypatch.setattr(utils.subprocess, "Popen", lambda *a, **kw: pytest.fail("must not spawn"))
    args = type("Args", (), {
        "encoder_gpu": "7,2", "host": "localhost", "config_file": str(write_config(tmp_path)),
    })()
    with pytest.raises(ValueError, match="KSANA_ENCODER_PORT_2"):
        utils.start_encoder_processes(args)


def test_process_startup_clue_reads_this_process_without_touching_a_device():
    # /proc/pid/environ 是进程启动时的环境，运行中 setenv 不会改它。
    clue = utils.process_startup_clue(os.getpid())
    assert clue.startswith('state=') and 'state=?' not in clue
    assert 'devices=' in clue and 'bdf=' in clue
    assert utils.process_startup_clue(-1) == ''
    parsed = utils._parse_environ(
        b'CUDA_VISIBLE_DEVICES=3\0XPU_VISIBLE_DEVICES=3\0SECRET=no\0CUDA_DEVICE_ORDER=OAM_ID\0')
    assert parsed == {'CUDA_VISIBLE_DEVICES': '3', 'XPU_VISIBLE_DEVICES': '3', 'CUDA_DEVICE_ORDER': 'OAM_ID'}


def test_describe_selected_device_reports_bus_id():
    runtime = SimpleNamespace(cuda=SimpleNamespace(
        device_count=lambda: 1,
        current_device=lambda: 0,
        get_device_properties=lambda _index: SimpleNamespace(name='P800', pci_bus_id='0000:2E:00.0'),
    ))
    text = utils.describe_selected_device(runtime)
    assert 'current_device=0' in text
    assert "name='P800'" in text
    assert 'bus_id=0000:2E:00.0' in text

    def raise_driver_lost():
        raise RuntimeError('driver lost')

    broken = SimpleNamespace(cuda=SimpleNamespace(device_count=raise_driver_lost))
    assert utils.describe_selected_device(broken) == 'device_unavailable=RuntimeError: driver lost'
    assert utils.describe_selected_device(object()) == 'cuda=missing'
    assert utils.describe_selected_device(SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 0))) \
        == 'device_count=0'


def test_process_logging_writes_the_yaml_log_file(tmp_path, monkeypatch):
    from utilize import logger as logmod
    previous = logmod.KSANA_LOG_DIR
    log_dir = tmp_path / 'logs'
    config = tmp_path / 'ksana.yaml'
    config.write_text(yaml.safe_dump({'setting': {'log': {'log_dir': str(log_dir)}, 'multimodal': {}}}))
    monkeypatch.setenv('KSANA_ENCODER_CONFIG_FILE', str(config))
    try:
        utils.configure_process_logging()
        utils.emit_startup_clue('native encoder file log')
        text = (log_dir / 'ksana_llm_python.log').read_text(encoding='utf-8')
        assert 'native encoder file log' in text
    finally:
        logmod.update_log_config(log_dir=previous)


def test_configure_process_logging_ignores_missing_file(tmp_path, capsys):
    missing = tmp_path / 'missing.yaml'
    utils.configure_process_logging(str(missing))
    assert 'Failed to configure encoder log' in capsys.readouterr().err


def test_emit_startup_clue_reaches_stderr(capsys):
    utils.emit_startup_clue('encoder clue visible')
    assert 'encoder clue visible' in capsys.readouterr().err


def test_duplicate_encoder_ports_fail_before_spawning(monkeypatch, tmp_path):
    monkeypatch.setenv("KSANA_ENCODER_PORT_7", "33007")
    monkeypatch.setenv("KSANA_ENCODER_PORT_2", "33007")
    monkeypatch.setattr(utils.subprocess, "Popen", lambda *a, **kw: pytest.fail("must not spawn"))
    args = type("Args", (), {
        "encoder_gpu": "7,2", "host": "localhost", "config_file": str(write_config(tmp_path)),
    })()
    with pytest.raises(ValueError, match="duplicates"):
        utils.start_encoder_processes(args)
