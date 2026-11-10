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

# 平台变量和设备配置必须在导入 torch 与 LLM 模块前生效。
from ksana_encoder.utils import pre_configure_cuda  # noqa: E402
pre_configure_cuda()

import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from ksana_llm.arg_utils import EngineArgs  # noqa: E402
from ksana_llm import KsanaService  # noqa: E402
from ksana_llm import KsanaExecutor  # noqa: E402
from ksana_llm.nsys_executor_wrap import (  # noqa: E402
    consume_executor_entry_argv,
    finalize_nsys_executors,
    load_executor_entry_payload,
    maybe_reexec_executor_under_nsys,
)
from ksana_encoder.utils import (  # noqa: E402
    start_encoder_processes,
    wait_encoders_ready,
    build_encoder_urls,
    cleanup_encoder_processes,
)

_encoder_processes = []


def _maybe_reexec_executor_under_csan(i, engine_args, rank_id):
    """TEMP debug helper: re-exec this executor under compute-sanitizer when
    KSANA_CSAN_DIR is set. Mirrors maybe_reexec_executor_under_nsys's payload
    re-exec pattern. Not for permanent use -- remove after DSpark DCP crash
    root-causing is done."""
    if os.environ.get('KSANA_CSAN_WRAPPED') == '1':
        return
    csan_dir = os.environ.get('KSANA_CSAN_DIR')
    if not csan_dir:
        return
    import pickle
    import shutil
    csan = shutil.which('compute-sanitizer')
    if not csan:
        raise RuntimeError('KSANA_CSAN_DIR is set but compute-sanitizer is not in PATH')
    os.makedirs(csan_dir, exist_ok=True)
    payload_path = os.path.join(csan_dir, 'rank%d.pkl' % rank_id)
    with open(payload_path, 'wb') as payload_file:
        pickle.dump((i, engine_args, rank_id), payload_file)
    log_file = os.path.join(csan_dir, 'rank%d.csan.log' % rank_id)
    argv = [
        csan, '--tool=memcheck', '--target-processes=all',
        '--log-file', log_file,
        sys.executable, os.path.abspath(__file__),
        '--ksana-executor-entry', payload_path,
    ]
    env = os.environ.copy()
    env['KSANA_CSAN_WRAPPED'] = '1'
    env['KSANA_IPC_NAME'] = env.get('KSANA_IPC_NAME') or ('ksana_llm_shm_%d' % os.getppid())
    print('[executor rank %s] re-exec under compute-sanitizer -> %s' % (rank_id, log_file), flush=True)
    os.execvpe(argv[0], argv, env)


def start_executor(i, engine_args: EngineArgs, rank_id: int):
    """ Start executor processes.
    """
    # Set the writer identity in the child that owns this executor.  Setting it
    # in the parent spawn loop races with multiprocessing's environment
    # snapshot and can make every child observe the last rank.
    os.environ['KSANA_EXECUTOR_ID'] = str(rank_id)
    _maybe_reexec_executor_under_csan(i, engine_args, rank_id)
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
    from ksana_llm.global_cache_bootstrap import ensure_mooncake_master, ensure_mooncake_client
    ensure_mooncake_master()
    # 独立 mooncake_client 持段（段大小 MOONCAKE_CLIENT_SEGMENT_SIZE_GB）；
    # GLOBAL_CACHE_SKIP_LOCAL_MASTER=1 时整体跳过，由外部部署管理。
    ensure_mooncake_client()

    engine_args = EngineArgs.from_command_line()

    from ksana_encoder.config import selected as native_encoder_selected
    embedded_encoder = (
        not native_encoder_selected(engine_args.config_file)
        and engine_args.encoder_gpu is not None
        and engine_args.encoder_url is None
    )

    if embedded_encoder:
        # encoder_base_port is the only mandatory field: it is what assigns each
        # encoder child its ZMQ port (base + index); there is nothing to derive it
        # from.
        if engine_args.encoder_base_port is None:
            raise ValueError(
                "encoder_base_port must be configured when encoder_gpu is set: "
                "encoder i is served on port encoder_base_port + i"
            )

        # llm_gpu is optional. It pins CUDA_VISIBLE_DEVICES (and therefore the
        # executor rank -> device mapping) to the LLM devices. Leave it unset when
        # the encoders share every GPU with the LLM: the serving process then keeps
        # the inherited (all) device list.
        if engine_args.llm_gpu is None:
            print("[Embedded Encoder] llm_gpu is not configured: the LLM will use every "
                  "visible device, i.e. it shares GPUs with the encoders. Configure "
                  "model_spec.plugin_model.encoder.llm_gpu to pin the LLM to a subset.",
                  flush=True)

        print(f"[Embedded Encoder] LLM GPUs: {engine_args.llm_gpu or '<all visible>'}, "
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
    visible_devices = num_gpus

    # Respect tensor_para_size from config: only spawn that many executors
    TP_SIZE = None
    if hasattr(engine_args, 'tensor_para_size') and engine_args.tensor_para_size is not None:
        TP_SIZE = int(engine_args.tensor_para_size)
    else:
        # Fallback: read from config file
        import yaml
        with open(engine_args.config_file, 'r') as payload_file:
            cfg = yaml.safe_load(payload_file)
        TP_SIZE = int(cfg.get('setting', {}).get('global', {}).get('tensor_para_size', num_gpus or 1))
    num_gpus = min(num_gpus, TP_SIZE)
    # Final safety: if still 0, default to tensor_para_size from config.
    if num_gpus == 0:
        num_gpus = TP_SIZE

    # A visible device count below tensor_para_size cannot work: the engine would
    # later hit "CUDA error 101: invalid device ordinal". Fail early with the env
    # that caused it (typically a stale ENCODER_GPU / CUDA_VISIBLE_DEVICES left in
    # the shell after starting encoders manually).
    if 0 < visible_devices < TP_SIZE:
        raise RuntimeError(
            f"tensor_para_size={TP_SIZE} but only {visible_devices} device(s) are visible "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
            f"XPU_VISIBLE_DEVICES={os.environ.get('XPU_VISIBLE_DEVICES')!r}). "
            "Check that the container exposes every GPU listed in "
            "model_spec.plugin_model.encoder.llm_gpu, and make sure no stale "
            "ENCODER_GPU / CUDA_VISIBLE_DEVICES from a manual encoder run is exported "
            "in this shell."
        )

    print(f"[engine] visible_devices={visible_devices}, tensor_para_size={TP_SIZE}, "
          f"num_gpus={num_gpus}, spawning executors...", flush=True)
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
        with open(map_path, 'w', encoding='utf-8') as payload_file:
            json.dump({'executors': executors}, payload_file, indent=2)
        print(f"[engine] wrote executor_map {map_path}", flush=True)

    _write_executor_map(processes_list)

    # Start service process.
    print("[engine] all executors spawned, starting service...", flush=True)
    try:
        service.start()
    except Exception:
        # A failed model/Graph startup must not leave Python's exit handler
        # waiting for executor children that are still serving their IPC loop.
        for ctx in processes_list:
            for process in ctx.processes:
                if process.is_alive():
                    process.terminate()
        for ctx in processes_list:
            for process in ctx.processes:
                process.join()
        raise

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
