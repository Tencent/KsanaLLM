# Copyright 2026 Tencent Inc.  All rights reserved.
#
# Optional per-executor nsys wrap. Default off (KSANA_NSYS_EXECUTOR_DIR unset).
# mp.spawn is not covered by parent nsys --trace-fork-before-exec; wrap here
# before torch.cuda.set_device so CUPTI sees the executor CUDA context.

from __future__ import annotations

import os
import pickle
import shutil
import sys
from typing import Any, List, Sequence

KSANA_EXECUTOR_ENTRY_FLAG = "--ksana-executor-entry"


def capture_stat_range_enabled(env: dict | None = None) -> bool:
    """True when ModelPerf will call cudaProfilerStart/Stop for the stat window."""
    src = os.environ if env is None else env
    return bool(src.get("KSANA_MODEL_PERF_CAPTURE_STAT"))


def build_executor_nsys_argv(
    nsys_dir: str,
    rank_id: int,
    python_exe: str,
    serving_script: str,
    payload_path: str,
    capture_stat_range: bool = False,
) -> List[str]:
    out_prefix = os.path.join(nsys_dir, "rank%d" % rank_id)
    argv = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--trace-fork-before-exec=true",
    ]
    if capture_stat_range:
        # Wait for ModelPerf cudaProfilerStart; otherwise nsys records the whole process.
        argv.extend(
            [
                "--capture-range=cudaProfilerApi",
                # One range per ModelPerf batch stat window; warmup between batches is skipped.
                "--capture-range-end=repeat",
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
