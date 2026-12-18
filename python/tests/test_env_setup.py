# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Unit tests for the Python-side platform env setup (utilize.env_setup).

Covers:
  * setup_platform_env() dispatch (Kunlun vs NVIDIA).
  * _detect_kunlun() platform detection heuristics.
  * kunlun.sync_kunlun_visible_devices() XPU/CUDA device sync.
  * kunlun.setup_kunlun_env() PyTorch-level defaults + setdefault semantics.
  * nvidia.setup_nvidia_env() YAML-only injection + logging parity.
  * ascend.setup_ascend_env() no-op placeholder.

These modules only depend on os/sys (no torch), so the tests run on any
platform. os.environ is isolated per-test via monkeypatch, which restores the
original environment on teardown.
"""

import importlib

import pytest

import utilize.env_setup as env_setup
from utilize.env_setup import kunlun, nvidia, ascend


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def clean_env(monkeypatch):
    """Remove all env vars touched by the env_setup modules.

    monkeypatch.delenv/setenv changes are automatically rolled back after the
    test, so the real process environment is never polluted.
    """
    for name in (
        "XPU_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "PYTORCH_CUDA_ALLOC_CONF",
        "KSANA_HYBRID_ATTN_MULTISTREAM",
        "KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH",
        "XPU_DUAL_LAUNCH_RESERVE_HWQ",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "CUSTOM_YAML_VAR",
        "NVIDIA_VAR_A",
        "NVIDIA_VAR_B",
        "EXTRA_VAR",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_kunlun_dual_launch_defaults_precede_runtime_initialization(clean_env):
    kunlun.setup_kunlun_env()
    import os
    assert os.environ["XPU_DUAL_LAUNCH_RESERVE_HWQ"] == "1"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"
    assert "KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH" not in os.environ


def test_kunlun_dual_launch_honors_yaml_and_shell_priority(clean_env):
    import os
    clean_env.setenv("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", "1")
    clean_env.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "4")
    kunlun.setup_kunlun_env(yaml_kunlun={"XPU_DUAL_LAUNCH_RESERVE_HWQ": "0",
                                       "CUDA_DEVICE_MAX_CONNECTIONS": "8"})
    assert os.environ["XPU_DUAL_LAUNCH_RESERVE_HWQ"] == "0"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "4"


def test_kunlun_dual_launch_rejects_incompatible_queue_count(clean_env):
    clean_env.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "4")
    with pytest.raises(ValueError, match="CUDA_DEVICE_MAX_CONNECTIONS=8"):
        kunlun.setup_kunlun_env()


def test_kunlun_single_stream_keeps_existing_queue_configuration(clean_env):
    import os
    clean_env.setenv("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", "1")
    clean_env.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "12")
    kunlun.setup_kunlun_env()
    assert "XPU_DUAL_LAUNCH_RESERVE_HWQ" not in os.environ
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "12"


def test_kunlun_single_stream_keeps_explicit_reservation_and_queue_configuration(clean_env):
    import os
    clean_env.setenv("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", "1")
    clean_env.setenv("XPU_DUAL_LAUNCH_RESERVE_HWQ", "1")
    clean_env.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "12")
    kunlun.setup_kunlun_env()
    assert os.environ["KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH"] == "1"
    assert os.environ["XPU_DUAL_LAUNCH_RESERVE_HWQ"] == "1"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "12"


@pytest.mark.parametrize("section", ["common", "kunlun"])
def test_kunlun_dual_launch_yaml_disable_is_applied_before_runtime(clean_env, section):
    import os
    kunlun.setup_kunlun_env(**{f"yaml_{section}": {"KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH": "yes"}})
    assert os.environ["KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH"] == "yes"
    assert "XPU_DUAL_LAUNCH_RESERVE_HWQ" not in os.environ
    assert "CUDA_DEVICE_MAX_CONNECTIONS" not in os.environ


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "Y"])
def test_kunlun_dual_launch_disable_spellings(clean_env, value):
    import os
    clean_env.setenv("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", value)
    kunlun.setup_kunlun_env()
    assert "XPU_DUAL_LAUNCH_RESERVE_HWQ" not in os.environ


@pytest.mark.parametrize("value", ["0", "false", "no", ""])
def test_kunlun_dual_launch_false_disable_keeps_default_enabled(clean_env, value):
    import os
    clean_env.setenv("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", value)
    kunlun.setup_kunlun_env()
    assert os.environ["XPU_DUAL_LAUNCH_RESERVE_HWQ"] == "1"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"


def test_kunlun_dual_launch_disable_shell_overrides_yaml(clean_env):
    import os
    clean_env.setenv("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", "1")
    clean_env.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "12")
    kunlun.setup_kunlun_env(yaml_kunlun={"KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH": "0"})
    assert "XPU_DUAL_LAUNCH_RESERVE_HWQ" not in os.environ
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "12"


def test_kunlun_dual_launch_disable_shell_false_overrides_yaml(clean_env):
    import os
    clean_env.setenv("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", "0")
    kunlun.setup_kunlun_env(yaml_kunlun={"KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH": "1"})
    assert os.environ["XPU_DUAL_LAUNCH_RESERVE_HWQ"] == "1"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"


def test_kunlun_dual_launch_kunlun_yaml_overrides_common_disable(clean_env):
    import os
    kunlun.setup_kunlun_env(yaml_common={"KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH": "1"},
                           yaml_kunlun={"KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH": "0"})
    assert os.environ["XPU_DUAL_LAUNCH_RESERVE_HWQ"] == "1"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"


def test_kunlun_dual_launch_rejects_missing_queue_reservation_by_default(clean_env):
    clean_env.setenv("XPU_DUAL_LAUNCH_RESERVE_HWQ", "0")
    with pytest.raises(ValueError, match="XPU_DUAL_LAUNCH_RESERVE_HWQ=1"):
        kunlun.setup_kunlun_env()


def test_kunlun_dual_launch_disabled_explicit_reservation_defaults_to_eight_connections(clean_env):
    import os
    clean_env.setenv("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", "1")
    clean_env.setenv("XPU_DUAL_LAUNCH_RESERVE_HWQ", "1")
    kunlun.setup_kunlun_env()
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"


def test_kunlun_old_multistream_switch_no_longer_controls_dual_launch(clean_env):
    import os
    clean_env.setenv("KSANA_HYBRID_ATTN_MULTISTREAM", "0")
    kunlun.setup_kunlun_env()
    assert os.environ["XPU_DUAL_LAUNCH_RESERVE_HWQ"] == "1"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"


# ---------------------------------------------------------------------------
# _detect_kunlun
# ---------------------------------------------------------------------------
def test_detect_kunlun_true_when_xpu_visible_devices_set(clean_env):
    clean_env.setenv("XPU_VISIBLE_DEVICES", "0,1")
    assert env_setup._detect_kunlun() is True


def test_detect_kunlun_empty_xpu_visible_devices_still_true(clean_env):
    # An empty string is "set" (not None), so it counts as Kunlun.
    clean_env.setenv("XPU_VISIBLE_DEVICES", "")
    assert env_setup._detect_kunlun() is True


def test_detect_kunlun_uses_find_spec_when_no_xpu_env(clean_env):
    # No XPU_VISIBLE_DEVICES -> falls back to torch_xmlir find_spec.
    called = {}

    def fake_find_spec(name):
        called["name"] = name
        return object()  # non-None -> importable

    clean_env.setattr(importlib.util, "find_spec", fake_find_spec)
    assert env_setup._detect_kunlun() is True
    assert called["name"] == "torch_xmlir"


def test_detect_kunlun_false_when_torch_xmlir_missing(clean_env):
    clean_env.setattr(importlib.util, "find_spec", lambda name: None)
    assert env_setup._detect_kunlun() is False


def test_detect_kunlun_false_when_find_spec_raises(clean_env):
    def raising_find_spec(name):
        raise ModuleNotFoundError(name)

    clean_env.setattr(importlib.util, "find_spec", raising_find_spec)
    assert env_setup._detect_kunlun() is False


def test_detect_kunlun_false_when_find_spec_value_error(clean_env):
    # find_spec can raise ValueError for a package with __spec__ = None.
    def raising_find_spec(name):
        raise ValueError(name)

    clean_env.setattr(importlib.util, "find_spec", raising_find_spec)
    assert env_setup._detect_kunlun() is False


# ---------------------------------------------------------------------------
# setup_platform_env dispatch
# ---------------------------------------------------------------------------
def test_setup_platform_env_dispatches_to_kunlun(clean_env):
    calls = []
    clean_env.setattr(env_setup, "_detect_kunlun", lambda: True)
    clean_env.setattr(kunlun, "setup_kunlun_env", lambda **kwargs: calls.append("kunlun"))
    clean_env.setattr(nvidia, "setup_nvidia_env", lambda **kwargs: calls.append("nvidia"))

    env_setup.setup_platform_env()
    assert calls == ["kunlun"]


def test_setup_platform_env_dispatches_to_nvidia(clean_env):
    calls = []
    clean_env.setattr(env_setup, "_detect_kunlun", lambda: False)
    clean_env.setattr(kunlun, "setup_kunlun_env", lambda **kwargs: calls.append("kunlun"))
    clean_env.setattr(nvidia, "setup_nvidia_env", lambda **kwargs: calls.append("nvidia"))

    env_setup.setup_platform_env()
    assert calls == ["nvidia"]


# ---------------------------------------------------------------------------
# kunlun.sync_kunlun_visible_devices
# ---------------------------------------------------------------------------
def test_sync_devices_xpu_set_forces_cuda_to_match(clean_env):
    clean_env.setenv("XPU_VISIBLE_DEVICES", "2,3")
    kunlun.sync_kunlun_visible_devices()
    import os

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert os.environ["XPU_VISIBLE_DEVICES"] == "2,3"


def test_sync_devices_xpu_overrides_conflicting_cuda(clean_env):
    clean_env.setenv("XPU_VISIBLE_DEVICES", "0")
    clean_env.setenv("CUDA_VISIBLE_DEVICES", "5")
    kunlun.sync_kunlun_visible_devices()
    import os

    # XPU takes priority: CUDA is forced to match XPU.
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_sync_devices_only_cuda_set_copies_to_xpu(clean_env):
    clean_env.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    kunlun.sync_kunlun_visible_devices()
    import os

    assert os.environ["XPU_VISIBLE_DEVICES"] == "1,2"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,2"


def test_sync_devices_neither_set_is_noop(clean_env):
    kunlun.sync_kunlun_visible_devices()
    import os

    assert "XPU_VISIBLE_DEVICES" not in os.environ
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_sync_devices_matching_values_no_warning(clean_env, capsys):
    clean_env.setenv("XPU_VISIBLE_DEVICES", "3")
    clean_env.setenv("CUDA_VISIBLE_DEVICES", "3")
    kunlun.sync_kunlun_visible_devices()
    captured = capsys.readouterr()
    assert "WARNING" not in captured.err


def test_sync_devices_conflict_emits_warning(clean_env, capsys):
    clean_env.setenv("XPU_VISIBLE_DEVICES", "0")
    clean_env.setenv("CUDA_VISIBLE_DEVICES", "7")
    kunlun.sync_kunlun_visible_devices()
    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    assert "XPU takes priority" in captured.err


# ---------------------------------------------------------------------------
# kunlun.setup_kunlun_env
#
# setup_kunlun_env calls sync_kunlun_visible_devices as step 1, then injects
# the PyTorch-level defaults (CUDA_DEVICE_ORDER / PYTORCH_CUDA_ALLOC_CONF).
# ---------------------------------------------------------------------------
def test_setup_kunlun_env_injects_defaults(clean_env):
    clean_env.setenv("XPU_VISIBLE_DEVICES", "0")
    kunlun.setup_kunlun_env()
    import os

    assert os.environ["CUDA_DEVICE_ORDER"] == "OAM_ID"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    # sync_kunlun_visible_devices ran as step 1.
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_setup_kunlun_env_respects_user_values(clean_env):
    clean_env.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    clean_env.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    kunlun.setup_kunlun_env()
    import os

    # setdefault must not clobber user-exported values.
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"


def test_setup_kunlun_env_yaml_override_wins_over_default(clean_env):
    # YAML override should win over the platform default when shell is unset.
    kunlun.setup_kunlun_env(
        yaml_common={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
    )
    import os

    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_setup_kunlun_env_logs_recommended_yaml_actual(clean_env, capsys):
    kunlun.setup_kunlun_env(yaml_common={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    captured = capsys.readouterr()
    # Each injected var must log recommended / yaml / actual in one line.
    cuda_order_line = [l for l in captured.err.splitlines() if "CUDA_DEVICE_ORDER" in l]
    assert cuda_order_line
    line = cuda_order_line[0]
    assert "recommended=" in line
    assert "yaml=" in line
    assert "actual=" in line


def test_setup_kunlun_env_yaml_only_var_injected(clean_env):
    # YAML-only var (not in _DEFAULT_ENVS) should be injected via Pass A.
    kunlun.setup_kunlun_env(yaml_common={"CUSTOM_YAML_VAR": "custom_val"})
    import os

    assert os.environ["CUSTOM_YAML_VAR"] == "custom_val"


def test_setup_kunlun_env_yaml_only_var_shell_wins(clean_env):
    clean_env.setenv("CUSTOM_YAML_VAR", "shell_val")
    kunlun.setup_kunlun_env(yaml_common={"CUSTOM_YAML_VAR": "yaml_val"})
    import os

    # Shell export must win over YAML-only var.
    assert os.environ["CUSTOM_YAML_VAR"] == "shell_val"


def test_setup_kunlun_env_summary_line(clean_env, capsys):
    kunlun.setup_kunlun_env(yaml_common={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "EXTRA_VAR": "extra"})
    captured = capsys.readouterr()
    summary_lines = [l for l in captured.err.splitlines() if "env vars processed" in l]
    assert summary_lines
    line = summary_lines[0]
    # 4 defaults + 1 yaml-only = 5 total; yaml-overrides=1 (CUDA_DEVICE_ORDER)
    assert "defaults=4" in line
    assert "yaml-only=1" in line
    assert "yaml-overrides=1" in line


def test_setup_kunlun_env_shell_override_warns(clean_env, capsys):
    clean_env.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # shell overrides default
    kunlun.setup_kunlun_env()
    captured = capsys.readouterr()
    cuda_order_lines = [l for l in captured.err.splitlines() if "CUDA_DEVICE_ORDER" in l]
    assert cuda_order_lines
    assert "WARNING" in cuda_order_lines[0]
    assert "performance regression" in cuda_order_lines[0]


# ---------------------------------------------------------------------------
# nvidia.setup_nvidia_env
#
# NVIDIA side has no platform defaults (see nvidia.py docstring). Only YAML
# overrides are injected, with the same logging parity as Kunlun.
# ---------------------------------------------------------------------------
def test_setup_nvidia_env_injects_yaml_override(clean_env):
    nvidia.setup_nvidia_env(yaml_common={"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"})
    import os

    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "backend:cudaMallocAsync"


def test_setup_nvidia_env_respects_user_value(clean_env):
    clean_env.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:native")
    nvidia.setup_nvidia_env(yaml_common={"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"})
    import os

    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "backend:native"


def test_setup_nvidia_env_no_yaml_is_noop(clean_env):
    # With no YAML overrides and no platform defaults, nothing should be
    # injected on NVIDIA.
    nvidia.setup_nvidia_env()
    import os

    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    assert "CUDA_DEVICE_ORDER" not in os.environ
    assert "XPU_VISIBLE_DEVICES" not in os.environ


def test_setup_nvidia_env_logs_recommended_yaml_actual(clean_env, capsys):
    nvidia.setup_nvidia_env(yaml_common={"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"})
    captured = capsys.readouterr()
    line = [l for l in captured.err.splitlines() if "PYTORCH_CUDA_ALLOC_CONF" in l]
    assert line
    assert "recommended=" in line[0]
    assert "yaml=" in line[0]
    assert "actual=" in line[0]


def test_setup_nvidia_env_warns_on_shell_override(clean_env):
    clean_env.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:native")
    nvidia.setup_nvidia_env(yaml_common={"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"})
    import os

    # Shell wins; the var reflects the shell value.
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "backend:native"


def test_setup_nvidia_env_shell_override_warns_content(clean_env, capsys):
    clean_env.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:native")
    nvidia.setup_nvidia_env(yaml_common={"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"})
    captured = capsys.readouterr()
    lines = [l for l in captured.err.splitlines() if "PYTORCH_CUDA_ALLOC_CONF" in l]
    assert lines
    assert "WARNING" in lines[0]
    assert "performance regression" in lines[0]


def test_setup_nvidia_env_summary_line(clean_env, capsys):
    nvidia.setup_nvidia_env(yaml_common={"NVIDIA_VAR_A": "a", "NVIDIA_VAR_B": "b"})
    captured = capsys.readouterr()
    summary_lines = [l for l in captured.err.splitlines() if "env vars processed" in l]
    assert summary_lines
    line = summary_lines[0]
    # No platform defaults on NVIDIA.
    assert "defaults=0" in line
    assert "yaml-only=2" in line


# ---------------------------------------------------------------------------
# ascend.setup_ascend_env
# ---------------------------------------------------------------------------
def test_setup_ascend_env_is_noop(clean_env):
    # Placeholder: must not raise and must not inject any env vars.
    ascend.setup_ascend_env()
    import os

    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    assert "CUDA_DEVICE_ORDER" not in os.environ
