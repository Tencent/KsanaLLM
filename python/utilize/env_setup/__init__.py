"""Platform-specific environment variable setup.

Called from serving_server.py before `import torch`. Detects the active
platform (Kunlun XPU / NVIDIA CUDA) and dispatches to the corresponding
platform module.

Priority: shell export > YAML environment_variable_config > platform defaults.
YAML overrides are parsed from the config_file and passed to platform modules;
vars not configured in YAML fall back to platform defaults.

Controlled by setting.environment_variable_config.enable_env_setup (default true).
When disabled, framework injects nothing; user must export all vars manually.
"""

import importlib.util
import os
import sys
from typing import Dict, Optional


def setup_platform_env(config_file: Optional[str] = None):
    """Inject platform-specific default env vars.

    Priority: shell export > YAML config > platform defaults.
    Safe to call before `import torch`.

    If config_file is None, the function scans sys.argv for --config_file
    (both `--config_file path` and `--config_file=path` forms). This avoids
    requiring the caller to pre-parse argv — mirroring
    ksana_encoder.utils.pre_configure_cuda()'s approach.

    Args:
        config_file: path to the YAML config file. If None, only platform
                      defaults are applied (no YAML overrides).
    """
    if config_file is None:
        config_file = _parse_config_file_from_argv()

    enabled = _parse_yaml_env_enabled(config_file)
    if not enabled:
        print(
            "[WARNING][Env Setup] environment_variable_config.enable_env_setup=false; "
            "framework will NOT inject any env vars. Ensure all required env "
            "vars are exported manually.",
            file=sys.stderr, flush=True,
        )
        return

    yaml_common = _parse_yaml_env_config(config_file, "common")

    if _detect_kunlun():
        from .kunlun import setup_kunlun_env
        yaml_kunlun = _parse_yaml_env_config(config_file, "kunlun")
        setup_kunlun_env(yaml_common=yaml_common, yaml_kunlun=yaml_kunlun)
    else:
        from .nvidia import setup_nvidia_env
        setup_nvidia_env(yaml_common=yaml_common)


def _parse_config_file_from_argv(argv=None) -> Optional[str]:
    """Scan argv for --config_file (space or = form). Returns None if absent.

    Inlined here (not in utilize.utils) because this module must be importable
    before `import torch`, and utilize.utils has heavier import side effects.
    The same 6-line scan also lives in ksana_encoder/utils.py:pre_configure_cuda
    for the same reason — keep the two copies in sync.
    """
    if argv is None:
        argv = sys.argv
    for i, arg in enumerate(argv):
        if arg == "--config_file" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--config_file="):
            return arg.split("=", 1)[1]
    return None


def _detect_kunlun() -> bool:
    """Detect if running on Kunlun XPU platform.

    Strategy (all before `import torch`):
      1. XPU_VISIBLE_DEVICES set -> Kunlun.
      2. torch_xmlir importable (find_spec, no import hook) -> Kunlun.
      3. Otherwise -> NVIDIA fallback.
    """
    if os.environ.get("XPU_VISIBLE_DEVICES") is not None:
        return True
    try:
        return importlib.util.find_spec("torch_xmlir") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def is_kunlun_platform() -> bool:
    """Public alias of the Kunlun platform probe.

    平台探测是这个项目的关键分支点，framework 的其它模块（如
    `utilize.xpu_noc_idle_monitor`）需要同一份判定口径。对外暴露公开名字，
    把"探测逻辑怎么实现"留在本模块内部；内部改名/合并时只需维护这一层别名。
    """
    return _detect_kunlun()


def _parse_yaml_env_enabled(config_file: Optional[str]) -> bool:
    """Parse environment_variable_config.enable_env_setup from YAML.

    Returns True (default) if config_file is None or the field is absent.
    """
    if not config_file:
        return True
    try:
        import yaml
        with open(config_file, "r") as f:
            cfg = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return True

    setting = cfg.get("setting") if cfg else None
    if not setting:
        return True
    env_cfg = setting.get("environment_variable_config")
    if not env_cfg:
        return True
    return env_cfg.get("enable_env_setup", True)


def _parse_yaml_env_config(config_file: Optional[str], section: str) -> Dict[str, str]:
    """Parse the environment_variable_config.<section> from YAML config.

    Returns an empty dict if config_file is None or the section is absent.
    """
    if not config_file:
        return {}

    try:
        import yaml
        with open(config_file, "r") as f:
            cfg = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return {}

    setting = cfg.get("setting") if cfg else None
    if not setting:
        return {}

    env_cfg = setting.get("environment_variable_config")
    if not env_cfg:
        return {}

    section_cfg = env_cfg.get(section)
    if not section_cfg or not isinstance(section_cfg, dict):
        return {}

    return {k: str(v) for k, v in section_cfg.items()}
