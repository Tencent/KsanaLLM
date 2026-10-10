# Copyright 2026 Tencent Inc.  All rights reserved.
"""Generate six MHC operator families, with at most one process per visible GPU.

The outer Triton scheduler owns artifact validation, stamps and promotion. This
launcher succeeds only after all six children succeed, and keeps their logs and
private TileLang caches outside the artifact directory.
"""

import argparse
from collections import deque
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


OPERATORS = (
    "pre_big_fuse",
    "pre_big_fuse_with_norm",
    "head_big_fuse",
    "reduce_sinkhorn",
    "apply_pre",
    "apply_pre_with_norm",
)


def generate(output_dir):
    # The CMake scheduler passes GPU indices, UUIDs or MIG identifiers verbatim.
    # Without an explicit pool, use one GPU to preserve standalone behavior.
    spec = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    gpus = list(dict.fromkeys(gpu.strip() for gpu in spec.split(",") if gpu.strip()))
    if not gpus or "-1" in gpus:
        raise ValueError("MHC generation requires at least one visible GPU")
    free = deque(gpus[:len(OPERATORS)])
    pending = deque(OPERATORS)
    running = {}
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_root = os.environ.get("KSANA_TRITON_GEN_LOG_DIR")
    log_dir = Path(log_root) / "mhc" if log_root else output_dir.parent / "mhc_build_log"
    log_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("mhc_compile.py")
    print(f"[mhc-gen] {len(OPERATORS)} operators, GPUs={','.join(free)}, logs={log_dir}", flush=True)

    # Children stay in the launcher's process group so the outer scheduler can
    # also stop the complete tree when another kernel generation fails.
    with tempfile.TemporaryDirectory(prefix="mhc-tilelang-") as cache_root:
        try:
            while pending or running:
                while pending and free:
                    operator, gpu = pending.popleft(), free.popleft()
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = gpu
                    env["TILELANG_CACHE_DIR"] = str(Path(cache_root) / operator)
                    env["PYTHONUNBUFFERED"] = "1"
                    log_path = log_dir / f"{operator}.log"
                    command = [sys.executable, str(script), str(output_dir), "--operator", operator]
                    with log_path.open("w") as log:
                        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                    running[operator] = (proc, gpu, time.monotonic(), log_path)
                    print(f"[mhc-gen] START {operator} GPU={gpu} log={log_path}", flush=True)

                for operator, (proc, gpu, started, log_path) in list(running.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del running[operator]
                    elapsed = time.monotonic() - started
                    if rc:
                        print(f"[mhc-gen] FAIL {operator} GPU={gpu} rc={rc} log={log_path}", flush=True)
                        return 1
                    free.append(gpu)
                    print(f"[mhc-gen] OK {operator} GPU={gpu} {elapsed:.1f}s", flush=True)
                if running:
                    time.sleep(0.1)
            return 0
        finally:
            # Failure or interruption must stop and reap children before their
            # caches are removed or the parent reports completion.
            for proc, *_ in running.values():
                if proc.poll() is None:
                    proc.terminate()
            deadline = time.monotonic() + 5
            for proc, *_ in running.values():
                try:
                    proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    args = parser.parse_args()

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    return generate(args.output_dir)


if __name__ == "__main__":
    sys.exit(main())
