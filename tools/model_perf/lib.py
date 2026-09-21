#!/usr/bin/env python3
"""Spec helpers for ModelPerf launch and artifact checks (no GPU required)."""

from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
from typing import Any, List, Optional


LEGAL_PROFILE_TOOLS = ("none", "nsys")
LEGAL_OUTPUT_LEVELS = ("summary", "detail")


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def first_yaml_value(path: str, key: str) -> str:
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            prefix = key + ":"
            if line.startswith(prefix):
                return line[len(prefix) :].strip().strip("\"'")
    return ""


def compute_batch_query_token_sum(batch: dict) -> int:
    total = 0
    for dp in batch.get("dp_batches", []):
        for req in dp.get("requests", []):
            total += int(req.get("query_token_num", 0)) * int(req.get("req_num", 1))
    return total


def count_executed_stat_ranges(batch_config: dict, max_step_tokens: int) -> int:
    """Nsys capture-range segments: executed batches with stat_rounds>=1."""
    n = 0
    for batch in batch_config.get("batches", []):
        if compute_batch_query_token_sum(batch) > max_step_tokens:
            continue
        if int(batch.get("stat_rounds", 1)) < 1:
            continue
        n += 1
    return n


def load_model_perf_config(path: str) -> dict:
    cfg = load_json(path)
    if not cfg.get("batch_config"):
        raise ValueError("model_perf_config missing required field batch_config")
    profile_tool = cfg.get("profile_tool", "none")
    if profile_tool not in LEGAL_PROFILE_TOOLS:
        raise ValueError(
            "invalid profile_tool %r; expected 'none' or 'nsys'" % (profile_tool,)
        )
    output_level = cfg.get("output_level", "detail")
    if output_level not in LEGAL_OUTPUT_LEVELS:
        raise ValueError("invalid output_level %r" % (output_level,))
    return cfg


def profile_tool_of(config: dict) -> str:
    return config.get("profile_tool", "none") or "none"


def capture_stat_range_effective(config: dict) -> bool:
    return profile_tool_of(config) == "nsys" and bool(
        config.get("capture_stat_range", False)
    )


def result_json_path(config: dict, output_dir: str = "") -> str:
    output_file = config.get("output_file", "model_perf_result.json")
    if os.path.isabs(output_file):
        return output_file
    if output_dir:
        return os.path.join(os.path.abspath(output_dir), output_file)
    return os.path.abspath(output_file)


def snapshot_path(config: dict, output_dir: str = "") -> str:
    if output_dir:
        return os.path.join(os.path.abspath(output_dir), "model_perf_config.json")
    result = result_json_path(config, "")
    parent = os.path.dirname(result)
    return os.path.join(parent if parent else os.getcwd(), "model_perf_config.json")


def input_tokens_path(config: dict, output_dir: str = "") -> str:
    """Return the mandatory request-token snapshot path."""
    if output_dir:
        return os.path.join(os.path.abspath(output_dir), "input_tokens.json")
    result = result_json_path(config, "")
    parent = os.path.dirname(result)
    return os.path.join(parent if parent else os.getcwd(), "input_tokens.json")


def expected_nsys_ranges(
    config: dict, batch_config: dict, max_step_tokens: int
) -> Optional[int]:
    if profile_tool_of(config) != "nsys":
        return None
    if capture_stat_range_effective(config):
        return count_executed_stat_ranges(batch_config, max_step_tokens)
    return 1


def build_serving_cmd(
    serving_server: str,
    config_file: str,
    model_perf_config: str,
    output_dir: str = "",
) -> list:
    cmd = [
        sys.executable,
        os.path.abspath(serving_server),
        "--config_file",
        os.path.abspath(config_file),
        "--model-perf-config",
        os.path.abspath(model_perf_config),
    ]
    if output_dir:
        cmd.extend(["--model-perf-output-dir", os.path.abspath(output_dir)])
    return cmd


def serving_env(profile_tool: str, output_dir: str = "") -> dict:
    """Dual-gate: require ENABLE_MODEL_PERF=1; config path comes from CLI."""
    env = os.environ.copy()
    env["ENABLE_MODEL_PERF"] = "1"
    env.pop("MODEL_PERF_CONFIG", None)
    env.pop("KSANA_MODEL_PERF_CAPTURE_STAT", None)
    env.pop("KSANA_NSYS_EXECUTOR_DIR", None)
    if profile_tool == "nsys":
        env["ENABLE_PROFILE_EVENT"] = "1"
    else:
        env.pop("ENABLE_PROFILE_EVENT", None)
    if output_dir:
        abs_out = os.path.abspath(output_dir)
        env["KSANA_PERF_RUN_DIR"] = abs_out
        env["KSANA_EXECUTOR_MAP"] = os.path.join(abs_out, "executor_map.json")
    return env


def require_nsys_output_dir(config: dict, output_dir: str) -> None:
    if profile_tool_of(config) == "nsys" and not output_dir:
        raise ValueError("--model-perf-output-dir is required when profile_tool=nsys")


def count_kernel_global_pids(sqlite_path: str) -> int:
    conn = sqlite3.connect(sqlite_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='CUPTI_ACTIVITY_KIND_KERNEL'"
        )
        if cur.fetchone() is None:
            raise ValueError("%s has no CUPTI_ACTIVITY_KIND_KERNEL table" % sqlite_path)
        cur.execute(
            "SELECT COUNT(DISTINCT globalPid) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid IS NOT NULL"
        )
        row = cur.fetchone()
        return int(row[0] or 0)
    finally:
        conn.close()


def validate_kernel_pid_count(sqlite_path: str, executor_count: int) -> None:
    n = count_kernel_global_pids(sqlite_path)
    if n < executor_count:
        raise ValueError(
            "CUPTI kernel globalPid count %s < executor_count %s" % (n, executor_count)
        )


def export_nsys_sqlite(rep_path: str, sqlite_path: str) -> None:
    subprocess.check_call(
        [
            "nsys",
            "export",
            "-t",
            "sqlite",
            "-o",
            sqlite_path,
            "--force-overwrite",
            "true",
            rep_path,
        ]
    )


_RANK_REPORT_RE = re.compile(r"^rank(\d+)(?:\.(\d+))?\.(sqlite|nsys-rep)$")


def _rank_report_paths(nsys_dir: str, rank_id: int, suffix: str) -> List[str]:
    if not os.path.isdir(nsys_dir):
        return []
    hits = []
    for name in os.listdir(nsys_dir):
        match = _RANK_REPORT_RE.match(name)
        if not match or int(match.group(1)) != rank_id or match.group(3) != suffix:
            continue
        hits.append(os.path.join(nsys_dir, name))
    hits.sort()
    return hits


def collect_rank_sqlites(
    nsys_dir: str, executor_count: int, export_missing: bool = True
) -> List[str]:
    paths = []
    missing = []
    for i in range(executor_count):
        if export_missing:
            for rep in _rank_report_paths(nsys_dir, i, "nsys-rep"):
                sqlite = rep[: -len(".nsys-rep")] + ".sqlite"
                if not os.path.isfile(sqlite):
                    export_nsys_sqlite(rep, sqlite)
        sqlites = _rank_report_paths(nsys_dir, i, "sqlite")
        if sqlites:
            paths.extend(sqlites)
        else:
            missing.append(os.path.join(nsys_dir, "rank%d.sqlite" % i))
    if missing:
        raise FileNotFoundError(
            "missing executor nsys sqlite (%s of %s ranks): %s"
            % (len(missing), executor_count, ", ".join(missing))
        )
    return paths


def validate_executor_nsys_dir(
    nsys_dir: str, executor_count: int, expected_ranges: Optional[int] = None
) -> List[str]:
    paths = collect_rank_sqlites(nsys_dir, executor_count)
    for path in paths:
        validate_kernel_pid_count(path, 1)
    if expected_ranges is not None:
        for i in range(executor_count):
            n = len(_rank_report_paths(nsys_dir, i, "sqlite"))
            if n != expected_ranges:
                raise ValueError(
                    "rank %s nsys ranges=%s expected %s" % (i, n, expected_ranges)
                )
    return paths


def _proc_cmdlines_containing(marker: str) -> List[tuple]:
    hits = []
    proc = "/proc"
    if not os.path.isdir(proc):
        return hits
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc, name, "cmdline"), "rb") as f:
                cmdline = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if marker in cmdline:
            hits.append((int(name), cmdline))
    return hits


def iter_nsys_entry_pids(nsys_dir: str) -> List[int]:
    marker = os.path.abspath(nsys_dir)
    pids = []
    for pid, cmd in _proc_cmdlines_containing(marker):
        if "--ksana-executor-entry" not in cmd:
            continue
        first = cmd.split()[0] if cmd.split() else ""
        if os.path.basename(first).startswith("python"):
            pids.append(pid)
    return pids


def stop_nsys_wrapped_executors(nsys_dir: str) -> List[int]:
    pids = iter_nsys_entry_pids(nsys_dir)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    return pids


def wait_rank_sqlites(
    nsys_dir: str, executor_count: int, timeout_s: float = 180.0, poll_s: float = 2.0
) -> List[str]:
    deadline = time.time() + timeout_s
    last_err: Optional[Exception] = None
    while time.time() < deadline:
        try:
            return collect_rank_sqlites(nsys_dir, executor_count, export_missing=True)
        except FileNotFoundError as exc:
            last_err = exc
            time.sleep(poll_s)
    raise FileNotFoundError(
        "timed out waiting for executor nsys sqlite: %s" % last_err
    )


def validate_model_perf_artifacts(
    config: dict,
    output_dir: str,
    batch_config: Optional[dict] = None,
    max_step_tokens: Optional[int] = None,
    executor_count: Optional[int] = None,
    require_nsys: bool = True,
) -> None:
    snap = snapshot_path(config, output_dir)
    if not os.path.isfile(snap):
        raise FileNotFoundError("missing config snapshot: %s" % snap)
    result = result_json_path(config, output_dir)
    if not os.path.isfile(result):
        raise FileNotFoundError("missing result JSON: %s" % result)
    result_data = load_json(result)
    config_path = result_data.get("model_perf_config_path")
    if not isinstance(config_path, str) or not os.path.isabs(config_path):
        raise ValueError("result JSON must contain an absolute model_perf_config_path")
    token_snapshot = input_tokens_path(config, output_dir)
    if not os.path.isfile(token_snapshot):
        raise FileNotFoundError("missing input token snapshot: %s" % token_snapshot)
    if profile_tool_of(config) != "nsys":
        nsys_dir = os.path.join(os.path.abspath(output_dir), "nsys") if output_dir else ""
        if nsys_dir and os.path.isdir(nsys_dir) and os.listdir(nsys_dir):
            raise ValueError("profile_tool=none must not leave nsys reports in %s" % nsys_dir)
        return
    if not require_nsys:
        return
    if not output_dir:
        raise ValueError("profile_tool=nsys requires output_dir for artifact check")
    if executor_count is None:
        raise ValueError("executor_count is required to validate nsys reports")
    nsys_dir = os.path.join(os.path.abspath(output_dir), "nsys")
    ranges = None
    if batch_config is not None and max_step_tokens is not None:
        ranges = expected_nsys_ranges(config, batch_config, max_step_tokens)
    wait_rank_sqlites(nsys_dir, executor_count)
    validate_executor_nsys_dir(nsys_dir, executor_count, expected_ranges=ranges)
