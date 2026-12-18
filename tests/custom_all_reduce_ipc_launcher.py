#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
"""Coordinate four isolated AllReduce workers and cancel the cohort on failure."""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

SKIP_RETURN_CODE = 77
RANKS = 4
GTEST_PASSED = re.compile(r"^\[[ \t]*PASSED[ \t]*\][ \t]+1 test\.$", re.MULTILINE)
GTEST_SKIPPED = re.compile(r"^\[[ \t]*SKIPPED[ \t]*\][ \t]+1 test(?:\.|, listed below:)$", re.MULTILINE)


def visible_devices(environment):
    mask = environment.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        ids = [item.strip() for item in mask.split(",") if item.strip()]
        return 0 if not ids or ids[0] == "-1" else len(ids)
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=10)
        return len(result.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        return 0


def signal_workers(processes, signum):
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass


def stop_workers(processes):
    signal_workers(processes, signal.SIGTERM)
    deadline = time.monotonic() + 2
    while any(p.poll() is None for p in processes) and time.monotonic() < deadline:
        time.sleep(0.02)
    signal_workers(processes, signal.SIGKILL)
    for process in processes:
        process.wait()


def run_workers(binary, output_dir, timeout, environment=None):
    """Run already-built workers; also usable with CPU-only test executables."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Worker timeout must be finite and positive")
    binary = Path(binary).absolute()
    output_dir = Path(output_dir).absolute()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=output_dir))
    base_env = dict(os.environ if environment is None else environment)
    for key in ["GTEST_SHARD_INDEX", "GTEST_TOTAL_SHARDS", "GTEST_SHARD_STATUS_FILE"]:
        base_env.pop(key, None)
    base_env.update(PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync",
                    SKIP_TEST_IF_MODEL_NOT_FOUND="1", SKIP_TEST_IF_INVALID_TRITON_VERSION="1")
    coverage_dir = Path(base_env.get("GCOV_PREFIX", run_dir / "gcov")).absolute()
    processes = []
    error = None
    start = time.monotonic()
    try:
        for rank in range(RANKS):
            env = dict(base_env)
            env.update(KSANA_CUSTOM_ALL_REDUCE_TEST_RANK=str(rank),
                       KSANA_CUSTOM_ALL_REDUCE_TEST_DIR=str(run_dir),
                       KLLM_LOG_FILE=f"application_rank{rank}.log",
                       GCOV_PREFIX=str(coverage_dir / f"rank{rank}"))
            with (run_dir / f"stdout_rank{rank}.log").open("w") as stream:
                process = subprocess.Popen([str(binary), "--gtest_filter=CustomAllReduceIpcTest.RankWorker",
                                            "--gtest_color=no"], env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, cwd=run_dir, start_new_session=True)
            processes.append(process)
        while True:
            codes = [process.poll() for process in processes]
            if any(code not in (None, 0) for code in codes):
                error = "A worker exited with an error"
            elif any(run_dir.glob("abort*")):
                error = "A worker reported failure before exiting"
            else:
                completed = [(run_dir / f"stdout_rank{rank}.log").read_text(errors="replace")
                             for rank, code in enumerate(codes) if code == 0]
                if any(not (GTEST_PASSED.search(log) or GTEST_SKIPPED.search(log)) for log in completed):
                    error = "A worker exited without running the requested test"
                elif any(GTEST_SKIPPED.search(log) for log in completed) or None not in codes:
                    break
                elif time.monotonic() - start > timeout:
                    error = "AllReduce worker cohort timed out"
            if error:
                (run_dir / "abort").write_text(error + "\n")
                break
            time.sleep(0.05)
    except (OSError, subprocess.SubprocessError) as exception:
        error = str(exception)
    finally:
        stop_workers(processes)
    logs = [(run_dir / f"stdout_rank{rank}.log").read_text(errors="replace")
            for rank in range(len(processes))]
    skipped = [bool(GTEST_SKIPPED.search(log)) for log in logs]
    passed = [bool(GTEST_PASSED.search(log)) for log in logs]
    failed = any(re.search(r"\[\s*FAILED\s*\]", log) for log in logs)
    codes = [process.returncode for process in processes]
    unexpected_exit = any(code not in (0, -signal.SIGTERM, -signal.SIGKILL) for code in codes)
    has_skipped = any(code == 0 and skip for code, skip in zip(codes, skipped))
    missing_result = any(code == 0 and not (ok or skip) for code, ok, skip in zip(codes, passed, skipped))
    if not error and len(codes) == RANKS and not unexpected_exit and has_skipped and not missing_result and not failed:
        code = SKIP_RETURN_CODE
    elif (not error and len(codes) == RANKS and all(code == 0 for code in codes)
          and all(passed) and not any(skipped) and not failed):
        code = 0
    else:
        code = 1
    result = {"copyright": "Copyright 2026 Tencent Inc. All rights reserved.", "returncode": code,
              "passed": code == 0, "skipped": code == SKIP_RETURN_CODE, "error": error,
              "exit_codes": codes, "elapsed_seconds": time.monotonic() - start, "run_dir": str(run_dir)}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return code, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if visible_devices(os.environ) < RANKS:
        print("SKIP: four visible CUDA devices are required", flush=True)
        return SKIP_RETURN_CODE

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous_handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        code, result = run_workers(args.binary.absolute(), args.output_dir, args.timeout)
    except KeyboardInterrupt:
        print("AllReduce coordinator interrupted; owned workers stopped", flush=True)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    print(json.dumps(result, indent=2), flush=True)
    if code == 1:
        for path in sorted(Path(result["run_dir"]).glob("stdout_rank*.log")):
            print(f"{path.name}:\n{path.read_text(errors='replace')[-5000:]}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
