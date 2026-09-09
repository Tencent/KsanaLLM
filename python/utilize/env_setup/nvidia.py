"""NVIDIA CUDA platform environment variables (Python-side).

Priority: shell export > YAML environment_variable_config > platform defaults.

No NVIDIA-specific defaults are injected here. Two reasons:
  1. PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync could reduce memory
     fragmentation, but it has known compatibility issues with CUDA Graph
     capture, torch.compile, and custom memory pools. Enabling it as a
     default would silently change behavior for existing NVIDIA workloads.
     TODO(zhongzhicao): validate (especially CUDA Graph cases) before
     flipping the default on.
  2. CUDA_DEVICE_ORDER is best left to the user / shell for NVIDIA.

When YAML overrides are configured, they are injected via inject_envs with
an empty default vector — equivalent to the C++ side's YAML-only path.
"""

from typing import Dict

from utilize.env_setup._common import inject_envs


def setup_nvidia_env(yaml_common: Dict[str, str] = None):
    """Inject NVIDIA CUDA env defaults.

    Priority: shell export > YAML config > platform defaults.
    Currently no platform defaults for NVIDIA; only YAML overrides are applied.
    Each var is logged with recommended=<no default>, yaml, actual — matching
    the C++ side's YAML-only logging in env_setup_helper.cpp:4b.
    """
    yaml_common = yaml_common or {}
    inject_envs([], yaml_common)
