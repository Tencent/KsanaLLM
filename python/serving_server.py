# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================

import atexit
import json
import os
import signal
import sys

from utilize.env_setup import setup_platform_env

# Detect platform, sync XPU_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES (Kunlun),
# and inject platform-specific default env vars — all before `import torch`.
# Priority: shell export > YAML environment_variable_config > platform defaults.
setup_platform_env()

from ksana_encoder.utils import pre_configure_cuda
pre_configure_cuda()

import torch
import torch.multiprocessing as mp

from ksana_llm.arg_utils import EngineArgs
from ksana_llm import KsanaService
from ksana_llm import KsanaExecutor
from ksana_llm.nsys_executor_wrap import (
    consume_executor_entry_argv,
    finalize_nsys_executors,
    load_executor_entry_payload,
    maybe_reexec_executor_under_nsys,
)
from ksana_encoder.utils import (
    start_encoder_processes,
    wait_encoders_ready,
    build_encoder_urls,
    cleanup_encoder_processes,
)

_encoder_processes = []


def start_executor(i, engine_args: EngineArgs, rank_id: int):
    """ Start executor processes.
    """
    # Set the writer identity in the child that owns this executor.  Setting it
    # in the parent spawn loop races with multiprocessing's environment
    # snapshot and can make every child observe the last rank.
    os.environ['KSANA_EXECUTOR_ID'] = str(rank_id)
    maybe_reexec_executor_under_nsys(
        i, engine_args, rank_id, os.path.abspath(__file__)
    )
    torch.cuda.set_device(rank_id)
    executor = KsanaExecutor(engine_args, rank_id)
    executor.init_ipc()
    executor.start()


def _signal_handler(signum, frame):
    print(f"[Embedded Encoder] Received signal {signum}, shutting down...",
          flush=True)
    cleanup_encoder_processes(_encoder_processes)
    os._exit(0)


if __name__ == '__main__':
    payload_path = consume_executor_entry_argv(sys.argv)
    if payload_path:
        os.environ['KSANA_NSYS_WRAPPED'] = '1'
        i, engine_args, rank_id = load_executor_entry_payload(payload_path)
        start_executor(i, engine_args, rank_id)
        sys.exit(0)

    # Mooncake master 须在 Ksana Engine / Executor 之前拉起
    from ksana_llm.global_cache_bootstrap import ensure_mooncake_master
    ensure_mooncake_master()

    engine_args = EngineArgs.from_command_line()

    embedded_encoder = (
        engine_args.encoder_gpu is not None
        and engine_args.encoder_url is None
    )

    if embedded_encoder:
        if engine_args.llm_gpu is None or engine_args.encoder_base_port is None:
            raise ValueError(
                "llm_gpu and encoder_base_port must both be configured "
                "when encoder_gpu is set"
            )

        print(f"[Embedded Encoder] LLM GPUs: {engine_args.llm_gpu}, "
              f"Encoder GPUs: {engine_args.encoder_gpu}", flush=True)

        _encoder_processes.extend(start_encoder_processes(engine_args))

        atexit.register(cleanup_encoder_processes, _encoder_processes)
        signal.signal(signal.SIGTERM, _signal_handler)
        signal.signal(signal.SIGINT, _signal_handler)

        wait_encoders_ready(engine_args, _encoder_processes)

        engine_args.encoder_url = build_encoder_urls(engine_args)
        print(f"[Embedded Encoder] Encoder URLs: {engine_args.encoder_url}",
              flush=True)

    # Stable shm name so nsys-wrapped executors (ppid=nsys) still attach to engine.
    os.environ.setdefault("KSANA_IPC_NAME", "ksana_llm_shm_%d" % os.getpid())

    # The engine must always be the designated ModelPerf writer.  A stale
    # value inherited from a wrapper shell or a previous executor run would
    # otherwise make the engine silently skip all output files.
    stale_executor_id = os.environ.pop("KSANA_EXECUTOR_ID", None)
    if stale_executor_id is not None:
        print(
            "[engine] cleared inherited KSANA_EXECUTOR_ID=%s; engine owns ModelPerf output"
            % stale_executor_id,
            flush=True,
        )

    # Note: create ipc resource before executors started.
    service = KsanaService(engine_args)
    service.init_ipc()

    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass  # context already set (e.g. by XPU runtime or test harness)
    num_gpus = torch.cuda.device_count()
    # On XPU/Kunlun, cuda.device_count() returns 0; fall back to xpu device count.
    if num_gpus == 0 and hasattr(torch, 'xpu') and callable(getattr(torch.xpu, 'device_count', None)):
        num_gpus = torch.xpu.device_count()
    # Respect tensor_para_size from config: only spawn that many executors
    if hasattr(engine_args, 'tensor_para_size') and engine_args.tensor_para_size is not None:
        num_gpus = min(num_gpus, engine_args.tensor_para_size)
    elif num_gpus > 1:
        # Fallback: read from config file
        import yaml
        with open(engine_args.config_file, 'r') as f:
            cfg = yaml.safe_load(f)
        tp = cfg.get('setting', {}).get('global', {}).get('tensor_para_size', num_gpus)
        num_gpus = min(num_gpus, tp)
    # Final safety: if still 0, default to tensor_para_size=1 from config.
    if num_gpus == 0:
        import yaml
        with open(engine_args.config_file, 'r') as f:
            cfg = yaml.safe_load(f)
        num_gpus = cfg.get('setting', {}).get('global', {}).get('tensor_para_size', 1)

    print(f"[engine] num_gpus={num_gpus}, spawning executors...", flush=True)
    processes_list = []
    for rank_id in range(num_gpus):
        processes_list.append(
            mp.spawn(
                start_executor,
                nprocs=1,
                args=(
                    engine_args,
                    rank_id
                ),
                join=False))

    def _write_executor_map(spawn_ctxs):
        """Record child pids. Do not use the parent process KSANA_EXECUTOR_ID."""
        map_path = os.environ.get('KSANA_EXECUTOR_MAP')
        if not map_path:
            run_dir = os.environ.get('KSANA_PERF_RUN_DIR')
            if not run_dir:
                return
            map_path = os.path.join(run_dir, 'executor_map.json')
        executors = []
        for rank_id, ctx in enumerate(spawn_ctxs):
            pid = None
            processes = getattr(ctx, 'processes', None)
            if processes:
                pid = getattr(processes[0], 'pid', None)
            executors.append({
                'rank': rank_id,
                'pid': pid,
                'KSANA_EXECUTOR_ID': str(rank_id),
            })
        parent = os.path.dirname(os.path.abspath(map_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(map_path, 'w', encoding='utf-8') as f:
            json.dump({'executors': executors}, f, indent=2)
        print(f"[engine] wrote executor_map {map_path}", flush=True)

    _write_executor_map(processes_list)

    # Start service process.
    print("[engine] all executors spawned, starting service...", flush=True)
    service.start()

    if getattr(engine_args, "model_perf_profile_tool", "none") == "nsys":
        nsys_dir = os.path.join(engine_args.model_perf_output_dir, "nsys")
        reports = finalize_nsys_executors(
            nsys_dir, processes_list, num_gpus
        )
        print("[engine] nsys reports ready: %s" % reports, flush=True)
        print("Ksana ModelPerf finished.", flush=True)
        # Skip Python/C++ teardown (CUDA/IPC destructors can hang).
        # Reports are already flushed; match JSON-only's abrupt exit semantics.
        os._exit(0)

    # Wait child processes.
    for ctx in processes_list:
        ctx.join()

    if embedded_encoder:
        cleanup_encoder_processes(_encoder_processes)

    print("Ksana serving finished.", flush=True)
