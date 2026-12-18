# Copyright 2026 Tencent Inc.  All rights reserved.
#
# Optional per-executor nsys wrap. Default off (KSANA_NSYS_EXECUTOR_DIR unset).
# mp.spawn is not covered by parent nsys --trace-fork-before-exec; wrap here
# before torch.cuda.set_device so CUPTI sees the executor CUDA context.

from __future__ import annotations

import os
import pickle
import signal
import shutil
import sys
import time
from typing import Any, List, Sequence

KSANA_EXECUTOR_ENTRY_FLAG = "--ksana-executor-entry"


def capture_stat_range_enabled(env: dict | None = None) -> bool:
    """Legacy env fallback for per-batch ModelPerf capture."""
    src = os.environ if env is None else env
    return bool(src.get("KSANA_MODEL_PERF_CAPTURE_STAT"))


def model_perf_capture_end(engine_args: Any) -> str | None:
    """Return nsys capture-range-end for the effective ModelPerf config."""
    if getattr(engine_args, "model_perf_profile_tool", "none") != "nsys":
        return None
    return (
        "repeat"
        if getattr(engine_args, "model_perf_capture_stat_range", False)
        else "stop"
    )


def build_executor_nsys_argv(
    nsys_dir: str,
    rank_id: int,
    python_exe: str,
    serving_script: str,
    payload_path: str,
    capture_stat_range: bool = False,
    capture_range_end: str | None = None,
) -> List[str]:
    out_prefix = os.path.join(nsys_dir, "rank%d" % rank_id)
    argv = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--trace-fork-before-exec=true",
    ]
    if capture_range_end is None and capture_stat_range:
        capture_range_end = "repeat"
    if capture_range_end is not None:
        if capture_range_end not in ("repeat", "stop"):
            raise ValueError("capture_range_end must be 'repeat' or 'stop'")
        # Wait for ModelPerf cudaProfilerStart; otherwise nsys records the whole process.
        argv.extend(
            [
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=%s" % capture_range_end,
            ]
        )
    argv.extend(
        [
            "--sample=none",
            "--export=sqlite",
            "--force-overwrite=true",
            "--wait=all",
            "-o",
            out_prefix,
            python_exe,
            serving_script,
            KSANA_EXECUTOR_ENTRY_FLAG,
            payload_path,
        ]
    )
    return argv


def payload_path_for_rank(nsys_dir: str, rank_id: int) -> str:
    return os.path.join(nsys_dir, "rank%d.pkl" % rank_id)


def resolve_ipc_name(env: dict, engine_pid: int) -> str:
    """Keep executor shm name pointing at the engine after nsys re-parenting."""
    existing = env.get("KSANA_IPC_NAME")
    if existing:
        return existing
    return "ksana_llm_shm_%d" % engine_pid


def consume_executor_entry_argv(argv: Sequence[str]) -> str | None:
    if KSANA_EXECUTOR_ENTRY_FLAG not in argv:
        return None
    idx = list(argv).index(KSANA_EXECUTOR_ENTRY_FLAG)
    if idx + 1 >= len(argv):
        raise ValueError("%s requires a payload path" % KSANA_EXECUTOR_ENTRY_FLAG)
    return argv[idx + 1]


def maybe_reexec_executor_under_nsys(
    i: int,
    engine_args: Any,
    rank_id: int,
    serving_script: str,
    python_exe: str | None = None,
) -> None:
    """Replace this process with nsys+python if KSANA_NSYS_EXECUTOR_DIR is set."""
    if os.environ.get("KSANA_NSYS_WRAPPED") == "1":
        return
    capture_range_end = model_perf_capture_end(engine_args)
    output_dir = getattr(engine_args, "model_perf_output_dir", None)
    if capture_range_end is not None:
        if not output_dir:
            raise RuntimeError("profile_tool=nsys requires model_perf_output_dir")
        nsys_dir = os.path.join(output_dir, "nsys")
    elif getattr(engine_args, "model_perf_config", None):
        # An effective ModelPerf config with profile_tool=none overrides stale
        # manual nsys environment variables.
        return
    else:
        # Backward compatibility for non-ModelPerf/manual nsys wrapping.
        nsys_dir = os.environ.get("KSANA_NSYS_EXECUTOR_DIR")
    if not nsys_dir:
        return
    if not shutil.which("nsys"):
        raise RuntimeError(
            "KSANA_NSYS_EXECUTOR_DIR is set but nsys is not in PATH"
        )
    os.makedirs(nsys_dir, exist_ok=True)
    payload_path = payload_path_for_rank(nsys_dir, rank_id)
    with open(payload_path, "wb") as f:
        pickle.dump((i, engine_args, rank_id), f)
    py = python_exe or sys.executable
    argv = build_executor_nsys_argv(
        nsys_dir,
        rank_id,
        py,
        os.path.abspath(serving_script),
        payload_path,
        capture_stat_range=capture_stat_range_enabled(),
        capture_range_end=capture_range_end,
    )
    env = os.environ.copy()
    env["KSANA_NSYS_WRAPPED"] = "1"
    # nsys becomes the parent; C++ otherwise uses getppid() as the shm suffix.
    env["KSANA_IPC_NAME"] = resolve_ipc_name(env, os.getppid())
    print(
        "[executor rank %s] re-exec under nsys -o %s"
        % (rank_id, os.path.join(nsys_dir, "rank%d" % rank_id)),
        flush=True,
    )
    os.execvpe(argv[0], argv, env)


def load_executor_entry_payload(payload_path: str):
    with open(payload_path, "rb") as f:
        return pickle.load(f)


def iter_nsys_entry_pids(nsys_dir: str) -> List[int]:
    """Find profiled Python targets, excluding their nsys parents."""
    marker = os.path.abspath(nsys_dir)
    pids = []
    if not os.path.isdir("/proc"):
        return pids
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(os.path.join("/proc", name, "cmdline"), "rb") as f:
                cmdline = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        parts = cmdline.split()
        if (
            marker in cmdline
            and KSANA_EXECUTOR_ENTRY_FLAG in cmdline
            and parts
            and os.path.basename(parts[0]).startswith("python")
        ):
            pids.append(int(name))
    return pids


def _collect_rank_sqlites(nsys_dir: str, executor_count: int) -> List[str]:
    reports = []
    names = os.listdir(nsys_dir) if os.path.isdir(nsys_dir) else []
    for rank_id in range(executor_count):
        prefix = "rank%d" % rank_id
        rank_reports = sorted(
            os.path.join(nsys_dir, name)
            for name in names
            if name.startswith(prefix) and name.endswith(".sqlite")
        )
        if not rank_reports:
            raise FileNotFoundError(
                "missing nsys sqlite report for rank %d in %s"
                % (rank_id, nsys_dir)
            )
        reports.extend(rank_reports)
    return reports


def _nsys_exit_ok(exitcode: int | None) -> bool:
    # We SIGTERM the Python target; nsys may surface that as 143 or -SIGTERM.
    return exitcode in (0, None, -signal.SIGTERM, 128 + signal.SIGTERM)


def finalize_nsys_executors(
    nsys_dir: str,
    spawn_contexts: Sequence[Any],
    executor_count: int,
    timeout_s: float = 180.0,
) -> List[str]:
    """Stop profiled Python targets, wait for nsys parents, and require reports."""
    target_pids = iter_nsys_entry_pids(nsys_dir)
    print(
        "[engine] signaling nsys Python targets for flush: %s" % target_pids,
        flush=True,
    )
    for pid in target_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + timeout_s
    for ctx in spawn_contexts:
        for proc in getattr(ctx, "processes", None) or []:
            remaining = max(0.0, deadline - time.monotonic())
            print(
                "[engine] waiting for nsys pid %s (%.0fs left)..."
                % (getattr(proc, "pid", None), remaining),
                flush=True,
            )
            proc.join(timeout=remaining)
            if proc.is_alive():
                raise TimeoutError(
                    "timed out waiting for nsys process pid %s" % proc.pid
                )
            if not _nsys_exit_ok(proc.exitcode):
                raise RuntimeError(
                    "nsys process pid %s exited with code %s"
                    % (proc.pid, proc.exitcode)
                )

    return _collect_rank_sqlites(nsys_dir, executor_count)
