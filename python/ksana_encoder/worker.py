# Copyright 2026 Tencent Inc. All rights reserved.
"""GPU worker、输出传输和 TENT 私有绑定；由 CPU 服务监督其生命周期。"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import importlib.machinery
import importlib.util
import mmap
import os
import signal
import sys
import time
import traceback
import uuid
from collections import defaultdict
from datetime import timedelta
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path

from .model import load_adapter
from .status import RET_ENCODER_UNAVAILABLE, RET_INVALID_ARGUMENT, RET_SUCCESS


_SHMEM_REGISTRATION_CHUNK_BYTES = 128 << 20


def _binding_in(directory):
    return next((directory / ('tent' + suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES
                 if (directory / ('tent' + suffix)).is_file()), None)


def load_tent():
    name = __package__ + '.tent'
    if name in sys.modules:
        return sys.modules[name]
    path = _binding_in(Path(__file__).resolve().parents[1] / 'lib')
    if path is None:
        native = importlib.util.find_spec('libtorch_serving')
        if native is not None and native.origin:
            path = _binding_in(Path(native.origin).parent)
    if path is None:
        raise ImportError('TENT output requires a binding built for this Python with WITH_ENCODER_TENT=ON')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


class UnknownWrite(RuntimeError):
    """A submitted RMA is not fenced. Exit the actor without ordinary cleanup."""


class OutputWriters:
    def __init__(self, source_bytes=128 << 20):
        self.source_bytes = source_bytes
        self.arenas = {}
        self.mappings = {}
        self.engine = None
        self.module = None
        self.peers = {}
        self.stage = None
        self.stage_mapping = None
        self.stage_name = None
        self.pending = None
        self._runtime = None
        self.payloads = []
        from .utils import _is_xpu_platform
        self._kunlun = _is_xpu_platform()

    def _cuda(self):
        if self._runtime is None:
            self._runtime = ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.12')
            for name, args in (
                ('cudaHostRegister', [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]),
                ('cudaHostUnregister', [ctypes.c_void_p]),
                ('cudaGetLastError', []),
                ('cudaMemcpyAsync', [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                     ctypes.c_int, ctypes.c_void_p])):
                function = getattr(self._runtime, name)
                function.argtypes, function.restype = args, ctypes.c_int
        return self._runtime

    @staticmethod
    def _check(code, operation):
        if code:
            raise RuntimeError(f'{operation} failed with CUDA status {code}')

    def _register_shmem(self, address, size):
        cuda = self._cuda()
        forced = os.environ.get('KSANA_EMBEDDING_STORE_FORCE_SEGMENTED_REGISTRATION') == '1'
        status = 1 if forced else cuda.cudaHostRegister(address, size, 0)
        if status == 0:
            return 1
        cuda.cudaGetLastError()
        # cudaErrorInvalidValue and cudaErrorMemoryAllocation can occur when the driver cannot pin the full range.
        if status not in (1, 2):
            self._check(status, 'cudaHostRegister')
        chunk = _SHMEM_REGISTRATION_CHUNK_BYTES
        reason = 'forced' if forced else f'CUDA status {status}'
        print(f'EmbeddingStore using segmented CUDA registration, bytes={size}, chunk_bytes={chunk}, '
              f'reason={reason}', file=sys.stderr, flush=True)
        registered = 0
        try:
            for offset in range(0, size, chunk):
                self._check(cuda.cudaHostRegister(address + offset, min(chunk, size - offset), 0),
                            f'Segmented cudaHostRegister at offset {offset}')
                registered += 1
        except BaseException:
            cuda.cudaGetLastError()
            self._unregister_shmem(address, registered)
            raise
        return registered

    def _unregister_shmem(self, address, registered):
        for index in reversed(range(registered)):
            self._check(self._cuda().cudaHostUnregister(address + index * _SHMEM_REGISTRATION_CHUNK_BYTES),
                        'cudaHostUnregister')

    def register(self, arena):
        identity = arena['id']
        if identity in self.arenas:
            if self.arenas[identity] != arena:
                raise ValueError('An arena identity cannot change its immutable metadata')
            return
        if arena['transport'] == 'shmem':
            name, size = arena['name'], int(arena['bytes'])
            if Path(name).name != name or size <= 0:
                raise ValueError('Invalid shared output arena')
            descriptor = os.open(Path('/dev/shm') / name, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
            try:
                if os.fstat(descriptor).st_size != size:
                    raise ValueError('Shared output arena size changed')
                mapping = mmap.mmap(descriptor, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(descriptor)
            address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping))
            try:
                registered = 0 if self._kunlun else self._register_shmem(address, size)
            except BaseException:
                mapping.close()
                raise
            self.mappings[identity] = mapping, address, registered
        elif arena['transport'] == 'tent':
            if self._kunlun:
                raise ValueError('Kunlun Encoder currently requires shmem output transport')
            if self.engine is None:
                import torch
                module = load_tent()
                engine = module.TransferEngine()
                if not engine.available():
                    raise RuntimeError('TENT Encoder sender is unavailable')
                name = f'ksana-tent-source-{os.getpid()}-{uuid.uuid4().hex}'
                path = Path('/dev/shm') / name
                mapping, stage = None, None
                address, pinned = 0, False
                descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
                try:
                    os.ftruncate(descriptor, self.source_bytes)
                    mapping = mmap.mmap(descriptor, self.source_bytes, flags=mmap.MAP_SHARED,
                                        prot=mmap.PROT_READ | mmap.PROT_WRITE)
                    stage = torch.frombuffer(mapping, dtype=torch.uint8)
                    address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping))
                    self._check(self._cuda().cudaHostRegister(address, self.source_bytes, 0), 'cudaHostRegister')
                    pinned = True
                    options = module.MemoryOptions()
                    options.shm_path = '/' + name
                    engine.register_local_memory_ex(address, self.source_bytes, options)
                except BaseException:
                    engine = None
                    if pinned:
                        self._check(self._cuda().cudaHostUnregister(address), 'cudaHostUnregister')
                    stage = None
                    if mapping is not None:
                        mapping.close()
                    path.unlink(missing_ok=True)
                    raise
                finally:
                    os.close(descriptor)
                self.stage, self.stage_mapping, self.stage_name = stage, mapping, name
                self.engine, self.module = engine, module
            self.peers[identity] = self.engine.open_segment(arena['agent'])
        elif arena['transport'] == 'zmq':
            pass
        else:
            raise ValueError('Output transport must be shmem/zmq/tent')
        self.arenas[identity] = dict(arena)

    def retire(self, identity):
        arena = self.arenas.get(identity)
        if arena is None:
            return
        if self.pending is not None:
            raise UnknownWrite('Cannot retire target with an unconfirmed WRITE')
        if arena['transport'] == 'shmem':
            mapping, address, registered = self.mappings[identity]
            self._unregister_shmem(address, registered)
            mapping.close()
            del self.mappings[identity]
        elif arena['transport'] == 'tent':
            self.engine.close_segment(self.peers[identity])
            del self.peers[identity]
        del self.arenas[identity]

    def _target(self, item, span):
        target = item['target']
        arena = self.arenas[target['arena']]
        length, offset = int(target['length']), int(target['offset'])
        if target['dtype'] != 'bf16' or list(span.shape) != target['shape'] or span.element_size() != 2 \
                or length != span.numel() * 2 or offset < 0 or offset + length > arena['bytes']:
            raise ValueError('Visual span differs from its admitted client target')
        return arena, target

    def _write_tent(self, identity, entries, token):
        module, engine = self.module, self.engine
        arena = self.arenas[identity]
        requests = [module.Request(module.OpCode.WRITE, self.stage.data_ptr() + source,
                                   self.peers[identity], arena['address'] + target, length)
                    for source, target, length, _ in entries]
        peer = engine.get_segment_name()
        batch = engine.allocate_transfer_batch(len(requests))
        if not batch:
            raise RuntimeError('TENT output batch allocation failed')
        self.pending = batch
        try:
            engine.submit_transfer(batch, requests)
            deadline = time.monotonic() + 60
            while True:
                status = engine.get_transfer_status_overall(batch)
                if status.state not in (module.TransferStatusEnum.INITIAL, module.TransferStatusEnum.PENDING):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError('TENT visual span WRITE')
                time.sleep(0)
            if status.state != module.TransferStatusEnum.COMPLETED \
                    or status.bytes != sum(entry[2] for entry in entries):
                raise RuntimeError(f'TENT visual span WRITE failed: {status.state}, bytes={status.bytes}')
            # Attached SDK notifications only log send failures. Explicit send
            # keeps a failed notification from being reported as fenced output.
            engine.send_notifi(self.peers[identity], module.Notification(peer, token))
            engine.free_transfer_batch(batch)
        except BaseException as error:
            raise UnknownWrite(str(error)) from error
        self.pending = None
        return peer

    def write(self, spans, items, batch_id, stream):
        if self.pending is not None:
            raise UnknownWrite('Cannot reuse the output stage with an unconfirmed WRITE')
        import torch
        notifications = []
        self.payloads = []
        timing = {'output_stage_gpu_ms': 0.0, 'output_write_ms': 0.0, 'output_write_count': 0,
                  'output_write_bytes': 0, 'output_bytes': sum(span.numel() * 2 for span in spans)}
        groups = defaultdict(list)
        used = 0
        stage_begin = torch.cuda.Event(enable_timing=True)
        stage_end = torch.cuda.Event(enable_timing=True)
        stage_begin.record(stream)

        def flush():
            nonlocal used
            if not groups:
                return
            stage_end.record(stream)
            stream.synchronize()
            timing['output_stage_gpu_ms'] += stage_begin.elapsed_time(stage_end)
            with torch.cuda.nvtx.range('encoder_service.tent_write'):
                for identity, entries in groups.items():
                    token = f'{batch_id}:{uuid.uuid4().hex}'
                    started = time.perf_counter_ns()
                    peer = self._write_tent(identity, entries, token)
                    timing['output_write_ms'] += (time.perf_counter_ns() - started) / 1e6
                    timing['output_write_count'] += 1
                    timing['output_write_bytes'] += sum(entry[2] for entry in entries)
                    notifications.append({'arena': identity, 'peer': peer, 'token': token,
                                          'users': sorted({entry[3] for entry in entries})})
            groups.clear()
            used = 0
            stage_begin.record(stream)

        with torch.cuda.stream(stream):
            for span, item in zip(spans, items):
                arena, target = self._target(item, span)
                if arena['transport'] == 'shmem':
                    if self._kunlun:
                        # 同步复制确认设备读取和 SHM 写入完成后，服务才能发送 done 并复用输出区间。
                        host = torch.frombuffer(self.mappings[target['arena']][0], dtype=torch.bfloat16,
                                                count=span.numel(), offset=target['offset']).view(span.shape)
                        host.copy_(span, non_blocking=False)
                        continue
                    _, base, registered = self.mappings[target['arena']]
                    address = base + target['offset']
                    source, length = span.data_ptr(), target['length']
                    copy = self._cuda().cudaMemcpyAsync
                    if registered > 1:
                        chunk = _SHMEM_REGISTRATION_CHUNK_BYTES
                        remaining = chunk - target['offset'] % chunk
                        while length > remaining:
                            self._check(copy(address, source, remaining, 2, stream.cuda_stream), 'visual span D2H')
                            address += remaining
                            source += remaining
                            length -= remaining
                            remaining = chunk
                    self._check(copy(address, source, length, 2, stream.cuda_stream), 'visual span D2H')
                    continue
                if arena['transport'] == 'zmq':
                    data = memoryview(span.detach().cpu().contiguous().view(torch.uint8).numpy())
                    self.payloads.append((dict(id=item['id'], client=item['client'],
                                               offset=target['offset'], length=target['length']), data))
                    continue
                payload = span.view(torch.uint8).reshape(-1)
                offset = 0
                while offset < payload.numel():
                    count = min(self.source_bytes - used, payload.numel() - offset)
                    self.stage[used:used + count].copy_(payload[offset:offset + count], non_blocking=True)
                    groups[target['arena']].append((used, target['offset'] + offset, count, item['id']))
                    used += count
                    offset += count
                    if used == self.source_bytes:
                        flush()
            if groups:
                flush()
            else:
                stage_end.record(stream)
                stream.synchronize()
                timing['output_stage_gpu_ms'] += stage_begin.elapsed_time(stage_end)
        return notifications, timing

    def close(self):
        if self.pending is not None:
            raise UnknownWrite('Unconfirmed RMA requires process death')
        for identity in list(self.arenas):
            self.retire(identity)
        if self.engine is not None:
            address = self.stage.data_ptr()
            self.engine.unregister_local_memory(address, self.source_bytes)
            self.engine = None
            self._check(self._cuda().cudaHostUnregister(address), 'cudaHostUnregister')
            self.stage = None
            self.stage_mapping.close()
            self.stage_mapping = None
            (Path('/dev/shm') / self.stage_name).unlink(missing_ok=True)
            self.stage_name = None


def encode(backend, items, writers, batch_id, *, group_size=1):
    import numpy as np
    import torch
    owners, images = [], []
    try:
        for item in items:
            owner = shared_memory.SharedMemory(name=item['shm'])
            resource_tracker.unregister(owner._name, 'shared_memory')
            owners.append(owner)
            images.append(np.ndarray(tuple(item['shape']), dtype=np.dtype(item['dtype']), buffer=owner.buf))
        stream = torch.cuda.current_stream()
        begin, encoded = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record(stream)
        with torch.inference_mode(), torch.cuda.nvtx.range('encoder_service.vit'):
            spans = backend.encode(images, [item['model'] for item in items])
            encoded.record(stream)
            if writers is None:
                # 本 rank 完成 CUDA 读取后，协调进程才能释放像素共享内存。
                stream.synchronize()
                return [], {}
            notifications, timing = writers.write(spans, items, batch_id, stream)
        assembly = backend.last_events.get('assemble_gpu')
        timing.update(encode_gpu_ms=begin.elapsed_time(assembly[0] if assembly else encoded),
                      assemble_gpu_ms=assembly[0].elapsed_time(assembly[1]) if assembly else 0)
        timing.update(backend.last_timing)
        for name, (start, end) in backend.last_events.items():
            timing[name + '_ms'] = start.elapsed_time(end)
        return notifications, timing
    except UnknownWrite:
        traceback.print_exc()
        os._exit(70)
    except Exception:
        if group_size > 1:
            # A failed collective cannot be fenced by another CUDA operation.
            traceback.print_exc()
            os._exit(70)
        try:
            torch.cuda.synchronize()
        # 同步失败时写入完成状态未知，必须退出 worker 而非释放输出内存。
        except Exception:  # pylint: disable=broad-except
            traceback.print_exc()
            os._exit(70)
        raise
    finally:
        images.clear()
        for owner in owners:
            owner.close()


def _warmup_context_parallel(torch, dist, group_size):
    # ECP uses both collectives. Initialize their NCCL connections before READY.
    with torch.inference_mode():
        send = torch.zeros((group_size, 128 * 1024), dtype=torch.bfloat16, device='cuda')
        dist.all_to_all_single(torch.empty_like(send), send)
        dist.all_gather_into_tensor(torch.empty_like(send).flatten(), send[0])
        torch.cuda.current_stream().synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--plugin-name', default='')
    parser.add_argument('--plugin-dir')
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--parent-pid', type=int, required=True)
    parser.add_argument('--local-rank', type=int, default=0)
    parser.add_argument('--tensor-size', type=int, default=1)
    parser.add_argument('--context-size', type=int, default=1)
    parser.add_argument('--init-method')
    args = parser.parse_args()
    group_size = args.tensor_size * args.context_size
    libc = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)
    if libc.prctl(1, signal.SIGTERM) or os.getppid() != args.parent_pid:
        raise RuntimeError('Encoder service disappeared during actor startup')
    from .utils import configure_process_logging, describe_selected_device, emit_startup_clue, process_startup_clue
    # 与插件编码器相同，先按服务 YAML 打开 ksana_llm_python.log，再写启动线索。
    configure_process_logging()
    # import torch 之前先留下掩码。后面的设备查询和 model.to 都可能再也不返回。
    emit_startup_clue(f'Encoder worker starting rank={args.rank} pid={os.getpid()} parent={os.getppid()} '
                      f'local_rank={args.local_rank} tensor={args.tensor_size} context={args.context_size} '
                      f'cuda_visible={os.environ.get("CUDA_VISIBLE_DEVICES", "")!r} '
                      f'xpu_visible={os.environ.get("XPU_VISIBLE_DEVICES", "")!r} '
                      f'cuda_device_order={os.environ.get("CUDA_DEVICE_ORDER", "")!r}')
    import msgpack
    import torch
    import zmq
    adapter = load_adapter(args.model, args.plugin_name, args.plugin_dir)
    torch.set_num_threads(min(8, int(os.environ.get('OMP_NUM_THREADS', '8'))))
    context = zmq.Context()
    socket = context.socket(zmq.DEALER)
    socket.setsockopt(zmq.IDENTITY, str(args.rank).encode())
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(args.endpoint)
    backend, writers = None, None
    try:
        device_text = ''
        started = time.perf_counter()
        try:
            if group_size > 1:
                import torch.distributed as dist
                torch.cuda.set_device(args.local_rank)
                dist.init_process_group('nccl', init_method=args.init_method, rank=args.local_rank,
                                        world_size=group_size, timeout=timedelta(seconds=120),
                                        device_id=torch.device('cuda', args.local_rank))
                if args.context_size > 1:
                    _warmup_context_parallel(torch, dist, group_size)
            emit_startup_clue(f'Encoder worker querying device rank={args.rank} pid={os.getpid()} '
                              f'local_rank={args.local_rank}')
            device_text = describe_selected_device(torch)
            emit_startup_clue(f'Loading encoder rank={args.rank} pid={os.getpid()} local_rank={args.local_rank} '
                              f'{device_text} {process_startup_clue(os.getpid())}')
            backend = adapter.create_backend(local_rank=args.local_rank,
                                             tensor_size=args.tensor_size, context_size=args.context_size)
        except Exception as error:  # pylint: disable=broad-except
            parts = (f'{type(error).__name__}: {error}', device_text)
            detail = ' '.join('; '.join(part for part in parts if part).split())
            if len(detail) > 400:
                detail = detail[:400] + '...'
            emit_startup_clue(f'Failed to initialize encoder rank={args.rank} pid={os.getpid()} '
                              f'local_rank={args.local_rank}: {detail}', error=True)
            try:
                # LINGER 0 且 group_size>1 直接 _exit(70) 时会丢掉这条消息，须 term() 刷出。
                socket.setsockopt(zmq.LINGER, 1000)
                socket.send(msgpack.packb({'kind': 'startup_failed', 'rank': args.rank, 'pid': os.getpid(),
                                           'error': detail}, use_bin_type=True))
                socket.close()
                context.term()
            except Exception:  # pylint: disable=broad-except
                pass
            raise
        emit_startup_clue(f'Encoder rank={args.rank} pid={os.getpid()} initialized successfully, '
                          f'elapsed_s={time.perf_counter() - started:.3f}')
        if args.local_rank == 0:
            writers = OutputWriters()
        socket.send(msgpack.packb({'kind': 'ready', 'rank': args.rank, 'pid': os.getpid()}, use_bin_type=True))
        while True:
            message = msgpack.unpackb(socket.recv(), raw=False)
            kind = message['kind']
            if kind == 'stop':
                break
            if kind in ('register', 'retire'):
                try:
                    for arena in message['arenas']:
                        writers.register(arena) if kind == 'register' else writers.retire(arena['id'])
                    response = {'kind': 'adapter_ready', 'op': message['op'], 'status': RET_SUCCESS}
                # 单进程任务失败返回协议状态，多进程集体操作失败继续抛出。
                except Exception as error:  # pylint: disable=broad-except
                    if group_size > 1:
                        raise
                    response = {'kind': 'adapter_ready', 'op': message['op'],
                                'status': RET_ENCODER_UNAVAILABLE, 'error': str(error)}
            else:
                started = time.perf_counter_ns()
                try:
                    notifications, timing = encode(backend, message['items'], writers, message['batch_id'],
                                                   group_size=group_size)
                    timing['actor_wall_ms'] = (time.perf_counter_ns() - started) / 1e6
                    response = {'kind': 'done', 'batch_id': message['batch_id'], 'status': RET_SUCCESS,
                                'physical_done': True, 'notifications': notifications, 'timing': timing}
                # 单进程任务失败返回协议状态，多进程集体操作失败继续抛出。
                except Exception as error:  # pylint: disable=broad-except
                    if group_size > 1:
                        raise
                    response = {'kind': 'done', 'batch_id': message['batch_id'], 'status': RET_INVALID_ARGUMENT,
                                'error': str(error), 'physical_done': True, 'writer_fenced': True,
                                'notifications': [], 'timing': {}}
            payloads = writers.payloads if writers is not None and response['kind'] == 'done' else []
            if payloads and response['status'] == RET_SUCCESS:
                response['outputs'] = [metadata for metadata, _ in payloads]
                socket.send_multipart([msgpack.packb(response, use_bin_type=True),
                                       *(data for _, data in payloads)], copy=False)
            else:
                socket.send(msgpack.packb(response, use_bin_type=True))
            if writers is not None:
                writers.payloads = []
    except BaseException:
        traceback.print_exc()
        if group_size > 1:
            os._exit(70)
        raise
    finally:
        # Multi-rank failures exit above without entering collective cleanup.
        try:
            if writers is not None:
                writers.close()
            if backend is not None:
                backend.close()
            if group_size > 1:
                dist.destroy_process_group()
        except BaseException:
            if group_size > 1:
                traceback.print_exc()
                os._exit(70)
            raise
        socket.close()
        context.term()


if __name__ == '__main__':
    main()
