# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================

import torch
import torch.multiprocessing as mp

from ksana_llm.arg_utils import EngineArgs
from ksana_llm import KsanaService
from ksana_llm import KsanaExecutor


def start_executor(rank, engine_args: EngineArgs):
    """ Start executor processes.
    """
    torch.cuda.set_device(rank)
    executor = KsanaExecutor(engine_args, rank)
    executor.init_ipc()
    executor.start()


if __name__ == '__main__':
    # Note: create ipc resource before executors started.
    engine_args = EngineArgs.from_command_line()
    service = KsanaService(engine_args)
    service.init_ipc()

    mp.set_start_method('spawn')
    num_gpus = torch.cuda.device_count()

    processes = mp.spawn(
        start_executor,
        nprocs=num_gpus,
        args=(
            engine_args,
        ),
        join=False)

    # Start service process.
    service.start()

    # Wait child processes.
    for p in processes:
        p.join
    print("Ksana serving finished.", flush=True)
