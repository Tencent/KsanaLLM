"""Kunlun XPU platform environment variables (Python-side).

These are read by PyTorch before/during import. Variables read by the
Kunlun底层算子库 (XMLIR, XPUAPI, BKCL, xflash-attention, XInfer) at XPU
runtime init time are handled C++ side (configure/kunlun/env_setup.cpp).

Priority: shell export > YAML environment_variable_config > platform defaults.
"""

import os
import sys
from typing import Dict

from utilize.env_setup._common import DefaultEnv, inject_envs


# Platform default vector for PyTorch-level env vars, mirroring the C++ side's
# kPlatformGenericEnvs pattern. Each entry is (name, default_value, description).
# YAML overrides win over default; shell export wins over both.
_DEFAULT_ENVS = [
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
    yaml_kunlun = yaml_kunlun or {}  # noqa: F841 — consumed C++ side

    # Step 1: sync XPU_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES (must be first).
    sync_kunlun_visible_devices()

    # Step 2: Inject PyTorch-level env vars (defaults + YAML overrides + YAML-only).
    inject_envs(_DEFAULT_ENVS, yaml_common)

    # Note: Kunlun-specific env vars (XMLIR_*, XPUAPI_*, BKCL_*, etc.) are
    # handled C++ side in configure/kunlun/env_setup.cpp, which also reads
    # the YAML environment_variable_config.kunlun section.
