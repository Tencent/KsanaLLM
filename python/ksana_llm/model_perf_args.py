# Copyright 2026 Tencent Inc.  All rights reserved.

"""Lightweight ModelPerf CLI resolution shared by serving and unit tests."""

import json
import os
import shutil
import sys
from typing import Dict, Optional


def _load_json(path: str, description: str):
    try:
        with open(path, "r", encoding="utf-8") as input_file:
            return json.load(input_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {description} '{path}': {exc}") from exc


def _validate_entry_config(config_path: str, config: dict) -> None:
    """Validate all file-backed inputs before output_dir can be destroyed.

    The C++ backend remains the authority for model-dependent validation.  This
    preflight deliberately covers every failure that can otherwise make the
    destructive output cleanup happen before configuration loading finishes.
    """
    if not isinstance(config, dict):
        raise ValueError("model-perf config must contain a JSON object")

    profile_tool = config.get("profile_tool", "none")
    if profile_tool not in ("none", "nsys"):
        raise ValueError(
            f"invalid model-perf profile_tool {profile_tool!r}; expected 'none' or 'nsys'"
        )
    if "batch_config" not in config or not isinstance(config["batch_config"], str) or not config["batch_config"]:
        raise ValueError("model-perf config batch_config must be a non-empty string")

    config_dir = os.path.dirname(config_path)
    batch_path = config["batch_config"]
    if not os.path.isabs(batch_path):
        batch_path = os.path.join(config_dir, batch_path)
    batch_path = os.path.realpath(batch_path)
    batch_config = _load_json(batch_path, "batch_config")
    if not isinstance(batch_config, dict) or not isinstance(batch_config.get("batches"), list):
        raise ValueError(f"batch_config '{batch_path}' must contain a 'batches' array")
    if not batch_config["batches"]:
        raise ValueError(f"batch_config '{batch_path}' has an empty 'batches' list")

    input_generator = config.get("input_token_generator", "auto")
    if not isinstance(input_generator, str) or input_generator not in ("auto", "file"):
        raise ValueError(
            f"invalid input_token_generator {input_generator!r}; expected 'auto' or 'file'"
        )
    input_file = config.get("input_token_file", "")
    if not isinstance(input_file, str):
        raise ValueError("model-perf input_token_file must be a string")
    if input_generator == "file":
        if not input_file:
            raise ValueError("input_token_generator=file requires input_token_file")
        input_path = input_file if os.path.isabs(input_file) else os.path.join(config_dir, input_file)
        if not os.path.isfile(input_path):
            raise ValueError(f"input_token_file does not exist: {os.path.realpath(input_path)}")


def _validate_safe_output_dir(output_dir: str) -> None:
    resolved = os.path.realpath(output_dir)
    forbidden = {os.path.abspath(os.sep), os.path.realpath(os.path.expanduser("~")), os.path.realpath(os.getcwd())}
    if resolved in forbidden:
        raise ValueError(f"refusing to recursively clean dangerous model-perf output directory: {resolved}")
    if ".git" in os.path.normpath(resolved).split(os.sep):
        raise ValueError(f"refusing to clean a directory inside a git worktree: {resolved}")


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
    config = _load_json(config_path, "model-perf config")
    _validate_entry_config(config_path, config)

    profile_tool = config.get("profile_tool", "none")
    if profile_tool not in ("none", "nsys"):
        raise ValueError(
            f"invalid model-perf profile_tool {profile_tool!r}; expected 'none' or 'nsys'"
        )
    capture_stat_range = (
        profile_tool == "nsys" and bool(config.get("capture_stat_range", False))
    )
    output_dir = os.path.abspath(cli_output_dir) if cli_output_dir else None
    config_dir = os.path.realpath(os.path.dirname(config_path))
    if output_dir:
        output_dir = os.path.realpath(output_dir)
        _validate_safe_output_dir(output_dir)
        try:
            output_is_parent = os.path.commonpath((config_dir, output_dir)) == output_dir
        except ValueError:
            output_is_parent = False
        if output_is_parent:
            raise ValueError(
                "model-perf config_dir must not be the same as or inside output_dir: "
                f"config_dir={config_dir}, output_dir={output_dir}"
            )

    if profile_tool == "nsys":
        if not output_dir:
            raise ValueError(
                "--model-perf-output-dir is required when profile_tool=nsys"
            )
        if shutil.which("nsys") is None:
            raise ValueError("profile_tool=nsys requires 'nsys' in PATH")
    if output_dir:
        if os.path.exists(output_dir) and not os.path.isdir(output_dir):
            raise ValueError(f"model-perf output path is not a directory: {output_dir}")
        # Destructive cleanup is performed by ModelPerfBackend only after the
        # C++ loader has completed its full model-dependent validation.
        print(
            f"[model-perf] config preflight passed; cleanup deferred to the writer: {output_dir}",
            file=sys.stderr,
            flush=True,
        )
    return config_path, output_dir, profile_tool, capture_stat_range
