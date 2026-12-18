"""Kunlun XPU platform environment variables (Python-side).

These are read by PyTorch before/during import. Variables read by the
Kunlun底层算子库 (XMLIR, XPUAPI, BKCL, xflash-attention, XInfer) at XPU
runtime init time are handled C++ side (configure/kunlun/env_setup.cpp).

Priority: shell export > YAML environment_variable_config > platform defaults.
"""

import os
import sys
from typing import Dict

from ._common import DefaultEnv, inject_envs


# Platform default vector for PyTorch-level env vars, mirroring the C++ side's
# kPlatformGenericEnvs pattern. Each entry is (name, default_value, description).
# YAML overrides win over default; shell export wins over both.
_DEFAULT_ENVS = [
    DefaultEnv(
        name="XPU_DUAL_LAUNCH_RESERVE_HWQ",
        default_value="1",
        description="Reserve the cluster/SDNN queue pair before XRE context creation.",
    ),
    DefaultEnv(
        name="CUDA_DEVICE_MAX_CONNECTIONS",
        default_value="8",
        description="XRE dual launch requires eight hardware queues.",
    ),
    DefaultEnv(
        name="CUDA_DEVICE_ORDER",
        default_value="OAM_ID",
        description="PyTorch device ordering; OAM_ID is Kunlun-specific (torch_xmlir).",
    ),
    DefaultEnv(
        name="PYTORCH_CUDA_ALLOC_CONF",
        default_value="expandable_segments:True",
        description="PyTorch caching allocator: expandable segments reduce fragmentation.",
    ),
]


def sync_kunlun_visible_devices():
    """Force-sync XPU_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES on Kunlun.

    On Kunlun P800, torch_xmlir rewrites torch.cuda.* to XPU hardware, but
    torch.cuda.device_count() reads CUDA_VISIBLE_DEVICES while the C++ XPU
    runtime reads XPU_VISIBLE_DEVICES.  This function forces both into sync.

    Strategy (XPU takes priority):
      1. XPU_VISIBLE_DEVICES set -> force CUDA_VISIBLE_DEVICES to match.
      2. Only CUDA_VISIBLE_DEVICES set -> copy to XPU_VISIBLE_DEVICES.
      3. Neither set -> no-op.

    Must be called BEFORE `import torch`.

    NOTE: This is a FORCE-OVERWRITE operation, not a setdefault — the priority
    contract "shell > YAML > default" does NOT apply to this pair of vars.
    XPU_VISIBLE_DEVICES always wins. The function is Kunlun-specific (hence
    the kunlun_ prefix) — callers must ensure they are on Kunlun before
    invoking. On an NVIDIA box, case 2 would copy CUDA->XPU and cause
    _detect_kunlun() to misfire.
    """
    xpu_val = os.environ.get("XPU_VISIBLE_DEVICES")
    cuda_val = os.environ.get("CUDA_VISIBLE_DEVICES")

    if xpu_val is not None:
        if cuda_val is not None and cuda_val != xpu_val:
            print(
                f"[WARNING] CUDA_VISIBLE_DEVICES={cuda_val!r} conflicts with "
                f"XPU_VISIBLE_DEVICES={xpu_val!r}. "
                f"Forcing CUDA_VISIBLE_DEVICES={xpu_val!r} (XPU takes priority).",
                file=sys.stderr,
                flush=True,
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = xpu_val
    elif cuda_val is not None:
        os.environ["XPU_VISIBLE_DEVICES"] = cuda_val


def setup_kunlun_env(yaml_common: Dict[str, str] = None, yaml_kunlun: Dict[str, str] = None):
    """Set up Kunlun XPU environment.

    Priority: shell export > YAML config > platform defaults.
    setdefault semantics: shell-exported values always win.

    Args:
        yaml_common: overrides from environment_variable_config.common
        yaml_kunlun: overrides from environment_variable_config.kunlun
                     (consumed C++ side for XMLIR_*/XPUAPI_*/BKCL_* vars)
    """
    yaml_common = yaml_common or {}
    yaml_kunlun = yaml_kunlun or {}

    # Step 1: sync XPU_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES (must be first).
    sync_kunlun_visible_devices()

    # Step 2: Inject PyTorch-level env vars (defaults + YAML overrides + YAML-only).
    early_overrides = dict(yaml_common)
    for name in ("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", "XPU_DUAL_LAUNCH_RESERVE_HWQ",
                 "CUDA_DEVICE_MAX_CONNECTIONS"):
        if name in yaml_kunlun:
            early_overrides[name] = yaml_kunlun[name]
    disable_value = os.environ.get(
        "KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH",
        early_overrides.get("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH", "0"),
    )
    dual_enabled = disable_value[:1] not in ("1", "t", "T", "y", "Y")
    reserve_hint = os.environ.get("XPU_DUAL_LAUNCH_RESERVE_HWQ",
                                  early_overrides.get("XPU_DUAL_LAUNCH_RESERVE_HWQ", "0"))
    queue_names = ("XPU_DUAL_LAUNCH_RESERVE_HWQ", "CUDA_DEVICE_MAX_CONNECTIONS")
    defaults = _DEFAULT_ENVS if dual_enabled or reserve_hint == "1" else [
        value for value in _DEFAULT_ENVS if value.name not in queue_names
    ]
    inject_envs(defaults, early_overrides)
    reserve = os.environ.get("XPU_DUAL_LAUNCH_RESERVE_HWQ", "0")
    connections = os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    if reserve not in ("0", "1") or not connections.isdecimal() or int(connections) < 1:
        raise ValueError("Kunlun requires reserve=0/1 and a positive CUDA_DEVICE_MAX_CONNECTIONS")
    if dual_enabled and reserve == "1" and connections != "8":
        raise ValueError("Kunlun dual launch requires CUDA_DEVICE_MAX_CONNECTIONS=8 before runtime initialization")
    if dual_enabled and reserve != "1":
        raise ValueError("Kunlun dual launch requires XPU_DUAL_LAUNCH_RESERVE_HWQ=1 before runtime initialization")

    # Note: Kunlun-specific env vars (XMLIR_*, XPUAPI_*, BKCL_*, etc.) are
    # handled C++ side in configure/kunlun/env_setup.cpp, which also reads
    # the YAML environment_variable_config.kunlun section.
