#!/usr/bin/env python3
"""Run M (ModelPerf) / Run N (nsys) orchestration. Phase A of TAPD 1070131059137740069."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone

from lib import (
    load_batch_config,
    stop_nsys_wrapped_executors,
    validate_batches_max_step_tokens,
    validate_executor_nsys_dir,
    validate_kernel_pid_count,
    wait_rank_sqlites,
    write_json,
    write_yaml_like,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_dir(args) -> str:
    return os.path.abspath(args.run_dir)


def cmd_run_m(args) -> int:
    run_dir = _run_dir(args)
    os.makedirs(run_dir, exist_ok=True)
    batch_config = load_batch_config(args.batch_config)
    validate_batches_max_step_tokens(batch_config, args.max_step_tokens)

    identity = {
        "git_commit": args.git_commit or os.environ.get("GIT_COMMIT", ""),
        "runtime_yaml": args.config_file,
        "model_perf_config": args.model_perf_config,
        "batch_config": args.batch_config,
        "timing_mode": "sync",
        "token_seed": args.token_seed,
        "max_step_tokens": args.max_step_tokens,
        "produced_at": _utc_now(),
        "batches": [b.get("batch_id") for b in batch_config.get("batches", [])],
    }
    write_yaml_like(os.path.join(run_dir, "identity.yaml"), identity)
    write_json(os.path.join(run_dir, "contract.json"), {"kind": "run-m", "identity": identity})
    write_json(os.path.join(run_dir, "env.json"), {"ENABLE_MODEL_PERF": "1", "ENABLE_PROFILE_EVENT": None})

    if args.dry_run:
        return 0

    env = os.environ.copy()
    env["ENABLE_MODEL_PERF"] = "1"
    env.pop("ENABLE_PROFILE_EVENT", None)
    env.pop("KSANA_MODEL_PERF_CAPTURE_STAT", None)
    env["MODEL_PERF_CONFIG"] = os.path.abspath(args.model_perf_config)
    env["KSANA_PERF_RUN_DIR"] = run_dir
    env["KSANA_EXECUTOR_MAP"] = os.path.join(run_dir, "executor_map.json")
    cmd = [sys.executable, args.serving_server, "--config_file", args.config_file]
    return subprocess.call(cmd, env=env)


def cmd_run_n(args) -> int:
    run_dir = _run_dir(args)
    os.makedirs(run_dir, exist_ok=True)
    batch_config = load_batch_config(args.batch_config)
    validate_batches_max_step_tokens(batch_config, args.max_step_tokens)

    identity = {
        "git_commit": args.git_commit or os.environ.get("GIT_COMMIT", ""),
        "runtime_yaml": args.config_file,
        "batch_id": args.batch_id,
        "timing_mode": "unsync",
        "token_seed": args.token_seed,
        "max_step_tokens": args.max_step_tokens,
        "produced_at": _utc_now(),
    }
    nsys_dir = os.path.join(run_dir, "nsys")
    # cudaProfilerApi capture-range only when ModelPerf will Start/Stop the stat window.
    # Otherwise nsys records the whole executor (F9); setting CAPTURE_STAT hangs nsys.
    capture_stat = bool(args.enable_model_perf)
    write_yaml_like(os.path.join(run_dir, "identity.yaml"), identity)
    write_json(os.path.join(run_dir, "contract.json"), {"kind": "run-n", "identity": identity})
    write_json(
        os.path.join(run_dir, "env.json"),
        {
            "ENABLE_PROFILE_EVENT": "1",
            "ENABLE_MODEL_PERF": args.enable_model_perf,
            "KSANA_NSYS_EXECUTOR_DIR": nsys_dir,
            "KSANA_MODEL_PERF_CAPTURE_STAT": "1" if capture_stat else None,
            "nsys_mode": "per-executor",
        },
    )

    if args.dry_run:
        return 0

    env = os.environ.copy()
    env["ENABLE_PROFILE_EVENT"] = "1"
    if capture_stat:
        env["ENABLE_MODEL_PERF"] = "1"
        env["MODEL_PERF_CONFIG"] = os.path.abspath(args.model_perf_config)
        env["KSANA_MODEL_PERF_CAPTURE_STAT"] = "1"
    else:
        env.pop("ENABLE_MODEL_PERF", None)
        env.pop("KSANA_MODEL_PERF_CAPTURE_STAT", None)
    env["KSANA_PERF_RUN_DIR"] = run_dir
    env["KSANA_EXECUTOR_MAP"] = os.path.join(run_dir, "executor_map.json")
    os.makedirs(nsys_dir, exist_ok=True)
    env["KSANA_NSYS_EXECUTOR_DIR"] = nsys_dir
    # Do not nsys-wrap the engine: mp.spawn children are not reliably traced.
    # Each executor re-execs under nsys in start_executor (see nsys_executor_wrap).
    cmd = [sys.executable, args.serving_server, "--config_file", args.config_file]
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        stop_nsys_wrapped_executors(nsys_dir)
        return rc
    if args.sqlite:
        validate_kernel_pid_count(args.sqlite, args.executor_count)
        return 0
    stopped = stop_nsys_wrapped_executors(nsys_dir)
    if stopped:
        print("stopped nsys sessions: %s" % stopped, flush=True)
    try:
        wait_rank_sqlites(nsys_dir, args.executor_count)
        validate_executor_nsys_dir(
            nsys_dir,
            args.executor_count,
            expected_ranges=(
                len(batch_config.get("batches", [])) if capture_stat else None
            ),
        )
    except (FileNotFoundError, ValueError):
        if args.require_sqlite:
            raise
    return 0


def cmd_check_kernels(args) -> int:
    validate_kernel_pid_count(args.sqlite, args.executor_count)
    return 0


def cmd_validate_batch(args) -> int:
    batch_config = load_batch_config(args.batch_config)
    validate_batches_max_step_tokens(batch_config, args.max_step_tokens)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ModelPerf L1/L2 orchestrator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--run-dir", required=True)
        p.add_argument("--config-file", default="")
        p.add_argument("--batch-config", required=True)
        p.add_argument("--max-step-tokens", type=int, required=True)
        p.add_argument("--token-seed", type=int, default=42)
        p.add_argument("--git-commit", default="")
        p.add_argument("--serving-server", default="python/serving_server.py")
        p.add_argument("--dry-run", action="store_true")

    p_m = sub.add_parser("run-m")
    add_common(p_m)
    p_m.add_argument("--model-perf-config", required=True)
    p_m.set_defaults(func=cmd_run_m)

    p_n = sub.add_parser("run-n")
    add_common(p_n)
    p_n.add_argument("--batch-id", required=True)
    p_n.add_argument("--model-perf-config", default="")
    p_n.add_argument("--enable-model-perf", action="store_true")
    p_n.add_argument("--executor-count", type=int, required=True)
    p_n.add_argument("--sqlite", default="")
    p_n.add_argument("--require-sqlite", action="store_true")
    p_n.set_defaults(func=cmd_run_n)

    p_k = sub.add_parser("check-kernels")
    p_k.add_argument("--sqlite", required=True)
    p_k.add_argument("--executor-count", type=int, required=True)
    p_k.set_defaults(func=cmd_check_kernels)

    p_v = sub.add_parser("validate-batch")
    p_v.add_argument("--batch-config", required=True)
    p_v.add_argument("--max-step-tokens", type=int, required=True)
    p_v.set_defaults(func=cmd_validate_batch)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print("orchestrate error: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
