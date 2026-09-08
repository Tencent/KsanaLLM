# Copyright 2026 Tencent Inc.  All rights reserved.

"""Lightweight ModelPerf CLI resolution shared by serving and unit tests."""

import json
import os
import shutil
import sys
from typing import Dict, Optional


def resolve_model_perf_args(
    cli_config: Optional[str],
    cli_output_dir: Optional[str],
    env: Optional[Dict[str, str]] = None,
) -> tuple:
    """Activate only when ENABLE_MODEL_PERF=1 and --model-perf-config are both set."""
    source_env = os.environ if env is None else env
    env_enabled = source_env.get("ENABLE_MODEL_PERF") == "1"
    if not env_enabled or not cli_config:
        if cli_config and not env_enabled:
            print(
                "Warning: --model-perf-config is ignored because ENABLE_MODEL_PERF is not 1; keeping serving",
                file=sys.stderr,
                flush=True,
            )
        return None, None, "none", False

    config_path = os.path.abspath(cli_config)
    if not os.path.isfile(config_path):
        raise ValueError(f"model-perf config does not exist: {config_path}")
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    profile_tool = config.get("profile_tool", "none")
    if profile_tool not in ("none", "nsys"):
        raise ValueError(
            f"invalid model-perf profile_tool {profile_tool!r}; expected 'none' or 'nsys'"
        )
    capture_stat_range = (
        profile_tool == "nsys" and bool(config.get("capture_stat_range", False))
    )
    output_dir = os.path.abspath(cli_output_dir) if cli_output_dir else None

    if profile_tool == "nsys":
        if not output_dir:
            raise ValueError(
                "--model-perf-output-dir is required when profile_tool=nsys"
            )
        if shutil.which("nsys") is None:
            raise ValueError("profile_tool=nsys requires 'nsys' in PATH")
        nsys_dir = os.path.join(output_dir, "nsys")
        if os.path.isdir(nsys_dir) and os.listdir(nsys_dir):
            raise ValueError(f"model-perf nsys output directory is not empty: {nsys_dir}")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    return config_path, output_dir, profile_tool, capture_stat_range
