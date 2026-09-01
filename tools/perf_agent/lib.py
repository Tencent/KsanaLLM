#!/usr/bin/env python3
"""Shared helpers for ModelPerf / nsys orchestration (no GPU required)."""

from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import subprocess
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple


def compute_batch_query_token_sum(batch: dict) -> int:
    total = 0
    for dp in batch.get("dp_batches", []):
        for req in dp.get("requests", []):
            total += int(req.get("query_token_num", 0)) * int(req.get("req_num", 1))
    return total


def load_batch_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_batch(batch_config: dict, batch_id: str) -> dict:
    for batch in batch_config.get("batches", []):
        if batch.get("batch_id") == batch_id:
            return batch
    raise KeyError("batch_id not found: %s" % batch_id)


def validate_batches_max_step_tokens(batch_config: dict, max_step_tokens: int) -> None:
    """Fail if any batch exceeds max_step_tokens (orchestrator, not silent skip)."""
    for batch in batch_config.get("batches", []):
        qsum = compute_batch_query_token_sum(batch)
        if qsum > max_step_tokens:
            raise ValueError(
                "batch %s query_token_sum=%s exceeds max_step_tokens=%s"
                % (batch.get("batch_id"), qsum, max_step_tokens)
            )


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


def collect_rank_sqlites(nsys_dir: str, executor_count: int, export_missing: bool = True) -> List[str]:
    """Return sqlite reports per rank. nsys repeat writes rank{N}.{k}.sqlite."""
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
    """Each rank sqlite must contain at least one CUPTI kernel process."""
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
    """Python --ksana-executor-entry only; nsys cmdline also contains that flag."""
    marker = os.path.abspath(nsys_dir)
    pids = []
    for pid, cmd in _proc_cmdlines_containing(marker):
        if "--ksana-executor-entry" not in cmd:
            continue
        first = cmd.split()[0] if cmd.split() else ""
        if os.path.basename(first).startswith("python"):
            pids.append(pid)
    return pids


def iter_nsys_profile_pids(nsys_dir: str) -> List[int]:
    marker = os.path.abspath(nsys_dir)
    pids = []
    for pid, cmd in _proc_cmdlines_containing(marker):
        if "profile" in cmd and "nsys" in cmd and "--start-agent" not in cmd:
            pids.append(pid)
    return pids


def stop_nsys_wrapped_executors(nsys_dir: str) -> List[int]:
    """SIGTERM nsys-wrapped python so nsys can flush CUPTI and write sqlite."""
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


def write_json(path: str, data: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def write_yaml_like(path: str, data: dict) -> None:
    """Minimal YAML dump without PyYAML (identity files)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    lines = []

    def emit(obj, indent=0):
        prefix = "  " * indent
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    lines.append("%s%s:" % (prefix, k))
                    emit(v, indent + 1)
                else:
                    lines.append("%s%s: %s" % (prefix, k, _yaml_scalar(v)))
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, (dict, list)):
                    lines.append("%s-" % prefix)
                    emit(item, indent + 1)
                else:
                    lines.append("%s- %s" % (prefix, _yaml_scalar(item)))

    emit(data)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _yaml_scalar(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        if any(c in v for c in ":#{}[]&*?|>!%@`'\" \t"):
            return json.dumps(v)
        return v
    return str(v)


def main_forward_ops(model_perf: dict, batch_id: str) -> Tuple[dict, float, float]:
    """Return (ops mean map, forward_time mean, schedule_forward_interval mean)."""
    for batch in model_perf.get("batches", []):
        if batch.get("batch_id") != batch_id:
            continue
        summary = batch.get("stat_summary", {})
        interval = float(summary.get("schedule_forward_interval_ns", {}).get("mean", 0) or 0)
        main = summary.get("forward_metrics", {}).get("main", {})
        fwd = float(main.get("forward_time_ns", {}).get("mean", 0) or 0)
        ops = {}
        for name, metrics in main.get("ops", {}).items():
            ops[name] = float(metrics.get("cumulative_time_ns", {}).get("mean", 0) or 0)
        return ops, fwd, interval
    raise KeyError("batch_id not found in model_perf: %s" % batch_id)


def op_fractions(ops: Dict[str, float], forward_time: float) -> Dict[str, float]:
    denom = forward_time if forward_time > 0 else sum(ops.values()) or 1.0
    return {k: v / denom for k, v in ops.items()}


def ranking_keys(fracs: Dict[str, float], keys: Iterable[str]) -> List[str]:
    subset = {k: fracs.get(k, 0.0) for k in keys}
    return sorted(subset, key=lambda k: subset[k], reverse=True)
