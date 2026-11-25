# Copyright 2026 Tencent Inc. All rights reserved.
"""CPU 编码服务，负责请求校验、图片准备、调度和 GPU worker 监督。"""
from __future__ import annotations

import logging
import os
import queue
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path

import msgpack
import zmq
from utilize.logger import get_logger, update_log_config

from .config import EncoderConfig, parse_service_config
from .model import RGBDecoder, load_adapter, processor_digest
from .scheduler import Scheduler
from .status import RET_ENCODER_UNAVAILABLE, RET_INVALID_ARGUMENT, RET_SUCCESS
from .utils import process_startup_clue

LOG = get_logger('multimodal')


class EncoderService:
    def __init__(self, model, endpoint, gpus, **values):
        self.resolved = EncoderConfig.from_values(model, endpoint, gpus, values)
        config = self.resolved
        self.model, self.endpoint = config.model, config.endpoint
        self.adapter = load_adapter(self.model, config.plugin_name, config.plugin_dir)
        self.parallel = config.parallel
        self.adapter.validate_parallel(self.parallel)
        self.gpus = self.parallel.gpus
        self.model_id = config.model_id
        self.digest = processor_digest((Path(self.model) / 'config.json').read_bytes())
        self.cpu = ThreadPoolExecutor(max_workers=config.cpu_workers, thread_name_prefix='encoder-prepare')
        self.decoder = RGBDecoder(fast_decode=config.enable_fast_image_decode)
        self.prepared = queue.SimpleQueue()
        self.wake_read, self.wake_write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        self.scheduler = Scheduler(self.parallel.replicas, config.max_batch_images,
                                   config.max_batch_patches, self._release)
        self.sessions, self.operations, self.processes = {}, {}, []
        self.ready_ranks = set()
        self.ready_processes = set()
        self.stopping = False
        self.failed = False
        # 超过旧插件路径的 120 秒仍未就绪时打一行。这不是超时，真正的上限仍是 startup_timeout_ms。
        self.startup_clue_s = 120
        self.spawned_at = None
        self.slow_startup_reported = False
        self.startup_errors = {}

    def _release(self, job):
        if job.owner is not None:
            job.owner.close()
            job.owner.unlink()

    def _prepare(self, job):
        import numpy as np
        started = time.perf_counter_ns()
        job.cpu_start_ns = started
        try:
            plan = self.adapter.plan(job.raw)
            if plan.tokens != job.image['count'] or plan.content_hash != job.image['content_hash']:
                raise ValueError('Compressed image grid/hash differs from its supplied token plan')
            image = self.adapter.prepare(job.raw, plan, self.decoder.decode)
            job.shape, job.dtype = tuple(image.shape), str(image.dtype)
            owner = shared_memory.SharedMemory(create=True, size=image.nbytes)
            try:
                np.copyto(np.ndarray(image.shape, dtype=image.dtype, buffer=owner.buf), image)
            except BaseException:
                owner.close()
                owner.unlink()
                raise
            return owner, plan, (time.perf_counter_ns() - started) / 1e6
        finally:
            job.cpu_prep_ms = (time.perf_counter_ns() - started) / 1e6

    def _cpu_done(self, key, future):
        self.prepared.put((key, future))
        self.wake()

    def wake(self):
        try:
            os.write(self.wake_write, b'1')
        except OSError:
            pass

    def stop(self):
        self.stopping = True
        self.wake()

    def _send(self, identity, message, frames=()):
        response = dict(message, v=1)
        session = self.sessions.get(identity)
        if session is not None:
            response['client_id'] = session['client_id']
        try:
            self.front.send_multipart([identity, msgpack.packb(response, use_bin_type=True), *frames], copy=False)
        except zmq.ZMQError as error:
            if error.errno != zmq.EHOSTUNREACH:
                raise
            if response['kind'] != 'ready':
                self._close_session(identity, 'Encoder client disconnected')

    def _operation(self, identity, kind, arenas):
        key = uuid.uuid4().hex
        self.operations[key] = {'identity': identity, 'kind': kind, 'arenas': arenas,
                                'pending': set(range(self.parallel.replicas)), 'sent': set()}

    def _dispatch_operations(self):
        for key, operation in list(self.operations.items()):
            for rank in self.ready_ranks - operation['sent']:
                header = {'kind': 'retire' if operation['kind'] == 'bye' else 'register',
                          'op': key, 'arenas': operation['arenas']}
                leader = self.parallel.leader(rank)
                self.back.send_multipart([str(leader).encode(), msgpack.packb(header, use_bin_type=True)])
                operation['sent'].add(rank)

    def _dispatch_batches(self):
        for batch in self.scheduler.batches():
            LOG.info('encoder_batch_dispatch batch=%s rank=%d images=%d patches=%d requests=%d',
                     batch['id'], batch['rank'], len(batch['jobs']), batch['patch_count'],
                     len({job.request for job in batch['jobs']}))
            batch['pending_members'] = set(self.parallel.ranks(batch['rank']))
            batch['leader_done'] = None
            items = [dict(model=dict(job.plan.wire), shape=job.shape, dtype=job.dtype,
                          shm=job.owner.name, id=job.request[1], client=job.request[0], target=job.target)
                     for job in batch['jobs']]
            message = msgpack.packb({'kind': 'encode', 'batch_id': batch['id'], 'items': items}, use_bin_type=True)
            for rank in self.parallel.ranks(batch['rank']):
                self.back.send_multipart([str(rank).encode(), message])

    def _close_session(self, identity, reason='Encoder client closed'):
        session = self.sessions.get(identity)
        if session is None or session['closing']:
            return
        session['closing'] = True
        for key in list(self.scheduler.requests):
            if key[0] == identity:
                self.scheduler.cancel(key, reason)

    def _frontend(self, parts):
        """先校验客户端报文；输入错误只拒绝当前消息，不进入服务故障处理。"""
        if not parts:
            LOG.warning('Encoder control message has no routing identity')
            return
        identity = bytes(parts[0])
        header = None
        try:
            if len(parts) < 2:
                raise ValueError('Encoder control message has no header')
            header = msgpack.unpackb(parts[1].buffer, raw=False)
            self._validate_frontend(identity, header, len(parts) - 2)
        except (KeyError, TypeError, ValueError, msgpack.UnpackException) as error:
            self._reject_frontend(identity, header, str(error))
            return
        self._handle_frontend(identity, header, [frame.buffer for frame in parts[2:]])

    @staticmethod
    def _validate_arena(arena, transport):
        if not isinstance(arena, dict):
            raise ValueError('Encoder arena must be a map')
        if any(not isinstance(arena.get(key), str) or not arena[key] for key in ('id', 'name')):
            raise ValueError('Encoder arena id and name must be nonempty strings')
        if arena.get('transport') != transport or type(arena.get('bytes')) is not int or arena['bytes'] <= 0:
            raise ValueError('Encoder arena transport or size is invalid')
        if transport == 'shmem' and Path(arena['name']).name != arena['name']:
            raise ValueError('Encoder shared arena name must not contain a directory')
        if transport == 'tent' and (not isinstance(arena.get('agent'), str) or not arena['agent']
                                    or type(arena.get('address')) is not int or arena['address'] <= 0):
            raise ValueError('Encoder TENT arena requires a segment name and address')

    def _validate_frontend(self, identity, header, frame_count):
        if not isinstance(header, dict):
            raise ValueError('Encoder control header must be a map')
        if type(header.get('v')) is not int or header['v'] != 1:
            raise ValueError('Unsupported Encoder protocol version')
        kind = header.get('kind')
        if kind not in ('hello', 'arena', 'cancel', 'close_session', 'encode'):
            raise ValueError('Unknown Encoder control kind')
        if not isinstance(header.get('client_id'), str) or not header['client_id']:
            raise ValueError('Encoder client_id must be a nonempty string')
        if kind != 'encode' and frame_count:
            raise ValueError('Encoder control message has unexpected image frames')
        if kind in ('hello', 'encode'):
            if header['model_id'] != self.model_id or header['processor_digest'] != self.digest:
                raise ValueError('Encoder processor/model mismatch')
        session = self.sessions.get(identity)
        if kind == 'hello':
            transport = header['output_transport']
            if transport not in ('shmem', 'zmq', 'tent') or not isinstance(header['arenas'], list):
                raise ValueError('Encoder hello transport or arenas is invalid')
            seen = set()
            for arena in header['arenas']:
                self._validate_arena(arena, transport)
                if arena['id'] in seen:
                    raise ValueError('Duplicate arena identity')
                seen.add(arena['id'])
            if session is not None:
                handshake = {key: header[key] for key in session['hello']}
                if session['closing'] or session['hello'] != handshake:
                    raise ValueError('Repeated hello differs from the live Encoder session')
            return
        if session is None or header['client_id'] != session['client_id']:
            raise ValueError('Encoder client session mismatch')
        if kind == 'arena':
            self._validate_arena(header['arena'], session['transport'])
            if header['arena']['id'] in session['arenas']:
                raise ValueError('Duplicate arena identity')
        elif kind in ('cancel', 'encode'):
            if type(header.get('id')) is not int or not 0 < header['id'] < 1 << 64:
                raise ValueError('Encoder request id must be a positive uint64')
            if kind == 'cancel':
                if not isinstance(header.get('reason', 'cancelled'), str):
                    raise ValueError('Encoder cancel reason must be a string')
                return
            if type(header.get('deadline_unix_ms', 0)) is not int or header.get('deadline_unix_ms', 0) < 0:
                raise ValueError('Encoder deadline_unix_ms must be a nonnegative integer')
            images, targets = header['images'], header['targets']
            if not isinstance(images, list) or not images or not isinstance(targets, list) \
                    or len(images) != len(targets):
                raise ValueError('Image and output target counts differ')
            for image, target in zip(images, targets):
                if not isinstance(image, dict) or not isinstance(target, dict):
                    raise ValueError('Encoder image and output target must be maps')
                if type(image.get('frame')) is not int or not 0 <= image['frame'] < frame_count:
                    raise ValueError('Encoder image frame index is invalid')
                if type(image.get('count')) is not int or image['count'] <= 0 \
                        or type(image.get('content_hash')) is not int or not 0 <= image['content_hash'] < 1 << 64:
                    raise ValueError('Encoder image count or content hash is invalid')
                arena_id = target.get('arena')
                if not isinstance(arena_id, str) or arena_id not in session['ready']:
                    raise ValueError('Output target requires a ready client arena')
                shape = target.get('shape')
                if not isinstance(shape, list) or len(shape) != 2 or any(type(size) is not int for size in shape) \
                        or shape != [image['count'], self.adapter.hidden_size] or target.get('dtype') != 'bf16':
                    raise ValueError('Output target differs from the image token plan')
                offset, length = target.get('offset'), target.get('length')
                if type(offset) is not int or offset < 0 or type(length) is not int \
                        or length != image['count'] * self.adapter.hidden_size * 2 \
                        or offset + length > session['arenas'][arena_id]['bytes']:
                    raise ValueError('Output target is outside a ready client arena')
            if (identity, header['id']) in self.scheduler.requests:
                raise ValueError('Duplicate live Encoder request ID')

    def _reject_frontend(self, identity, header, reason):
        LOG.warning('Rejected Encoder control message: %s', reason)
        if not isinstance(header, dict) or not isinstance(header.get('client_id'), str) or not header['client_id']:
            return
        session = self.sessions.get(identity)
        if session is not None and header['client_id'] != session['client_id']:
            return
        if header.get('kind') == 'hello' and session is None:
            self._send(identity, {'kind': 'ready', 'client_id': header['client_id'],
                                  'status': RET_INVALID_ARGUMENT, 'error': reason})
        elif session is not None and header.get('kind') == 'encode' \
                and type(header.get('id')) is int and 0 < header['id'] < 1 << 64:
            key = identity, header['id']
            if key in self.scheduler.requests:
                # 已登记请求仍走取消流程，等待实际持有者结束后才能回复完成。
                self.scheduler.cancel(key, reason, RET_INVALID_ARGUMENT)
            else:
                self._send(identity, {'kind': 'done', 'id': header['id'], 'status': RET_INVALID_ARGUMENT,
                                      'error': reason, 'physical_done': True, 'writer_fenced': True,
                                      'notifications': [], 'timing': {}})
        elif session is not None and header.get('kind') == 'arena':
            self._send(identity, {'kind': 'arena_ready', 'status': RET_INVALID_ARGUMENT, 'error': reason})

    def _handle_frontend(self, identity, header, frames):
        kind = header['kind']
        if kind == 'hello':
            handshake = {key: header[key] for key in
                         ('client_id', 'model_id', 'processor_digest', 'output_transport', 'arenas')}
            if identity in self.sessions:
                session = self.sessions[identity]
                if session['ready_reply'] is not None:
                    self._send(identity, session['ready_reply'])
                return
            arenas = {arena['id']: arena for arena in header['arenas']}
            self.sessions[identity] = {'client_id': header['client_id'], 'arenas': arenas,
                                       'ready': set(), 'closing': False, 'retiring': False,
                                       'transport': header['output_transport'],
                                       'hello': handshake, 'ready_reply': None}
            self._operation(identity, 'ready', list(arenas.values()))
            return
        session = self.sessions[identity]
        if kind == 'arena':
            arena = header['arena']
            session['arenas'][arena['id']] = arena
            self._operation(identity, 'arena_ready', [arena])
        elif kind == 'cancel':
            self.scheduler.cancel((identity, int(header['id'])), header.get('reason', 'cancelled'))
        elif kind == 'close_session':
            self._close_session(identity)
        elif kind == 'encode':
            if session['closing'] or self.failed:
                self._send(identity, {'kind': 'done', 'id': header['id'], 'status': RET_ENCODER_UNAVAILABLE,
                                      'error': 'Encoder session is closed', 'physical_done': True,
                                      'writer_fenced': True, 'notifications': [], 'timing': {}})
                return
            request = self.scheduler.submit(identity, header, frames)
            for job in request.jobs:
                future = self.cpu.submit(self._prepare, job)
                job.future = future
                future.add_done_callback(lambda done, key=job.key: self._cpu_done(key, done))

    def _backend(self, parts):
        rank = int(bytes(parts[0]))
        if not 0 <= rank < len(self.gpus):
            raise RuntimeError('Unknown Encoder actor rank')
        replica = rank // self.parallel.group_size
        message = msgpack.unpackb(parts[1].buffer, raw=False)
        if message['kind'] == 'startup_failed':
            if message.get('rank', rank) != rank:
                raise RuntimeError('Mismatched Encoder startup failure')
            error = ' '.join(str(message.get('error') or 'unknown startup failure').split())
            self.startup_errors[rank] = error if len(error) <= 400 else error[:400] + '...'
            LOG.error('Failed to initialize encoder rank=%d gpu=%s pid=%s: %s', rank, self.gpus[rank],
                      message.get('pid'), self.startup_errors[rank])
            self._flush_log()
            return
        if message['kind'] == 'ready':
            if rank in self.ready_processes or message.get('rank', rank) != rank:
                raise RuntimeError('Duplicate or mismatched Encoder actor READY')
            self.ready_processes.add(rank)
            if all(member in self.ready_processes for member in self.parallel.ranks(replica)):
                self.ready_ranks.add(replica)
                self.scheduler.idle.add(replica)
            LOG.info('encoder_rank_ready rank=%d gpu=%s pid=%d', rank, self.gpus[rank], message['pid'])
        elif message['kind'] == 'adapter_ready':
            if message['status']:
                raise RuntimeError(message['error'])
            operation = self.operations[message['op']]
            if rank != self.parallel.leader(replica) or replica not in operation['pending']:
                raise RuntimeError('Unexpected Encoder adapter completion')
            operation['pending'].remove(replica)
            if not operation['pending']:
                session = self.sessions[operation['identity']]
                response = {'kind': operation['kind'], 'status': RET_SUCCESS, 'client_id': session['client_id']}
                if operation['kind'] == 'bye':
                    response['physical_done'] = True
                    self.sessions.pop(operation['identity'])
                else:
                    session['ready'].update(arena['id'] for arena in operation['arenas'])
                    response.update(hidden_size=self.adapter.hidden_size,
                                    image_token_id=self.adapter.image_token_id, service_pid=os.getpid(),
                                    ranks=len(self.gpus))
                    if operation['kind'] == 'ready':
                        session['ready_reply'] = dict(response)
                    if operation['kind'] == 'arena_ready':
                        response['arena'] = operation['arenas'][0]['id']
                self.operations.pop(message['op'])
                self._send(operation['identity'], response)
        elif message['kind'] == 'done':
            if message.get('physical_done') is not True:
                raise RuntimeError('GPU actor DONE has no physical completion fence')
            batch = self.scheduler.inflight[message['batch_id']]
            if replica != batch['rank'] or rank not in batch['pending_members']:
                raise RuntimeError('Unexpected or duplicate Encoder batch completion')
            if self.parallel.group_size > 1 and message.get('status', 0):
                raise RuntimeError(f"Encoder rank {rank} failed: {message.get('error', '')}")
            if rank == self.parallel.leader(replica):
                for output, data in zip(message.get('outputs', []), parts[2:]):
                    metadata = dict(output)
                    identity = metadata.pop('client')
                    self._send(identity, dict(metadata, kind='embedding'), [data])
                batch['leader_done'] = message
            elif message.get('notifications'):
                raise RuntimeError('Only the Encoder leader may report output notifications')
            batch['pending_members'].remove(rank)
            if batch['pending_members']:
                return
            message = batch['leader_done']
            if message.get('status', 0):
                LOG.error('encoder_batch_failed batch=%s rank=%d images=%d status=%s error=%s',
                            message['batch_id'], batch['rank'], len(batch['jobs']),
                            message.get('status'), message.get('error', ''))
            if LOG.isEnabledFor(logging.DEBUG):
                timing = message.get('timing', {})
                ready_ms = sum((batch['dispatch_ns'] - job.prep_ready_ns) / 1e6 for job in batch['jobs'])
                LOG.debug('encoder_batch_done rank=%d images=%d patches=%d cpu_prep_ms_total=%.3f '
                          'ready_wait_ms_mean=%.3f encode_gpu_ms=%.3f assemble_gpu_ms=%.3f '
                          'output_stage_gpu_ms=%.3f output_write_ms=%.3f output_bytes=%d '
                          'pack_cpu_ms=%.3f h2d_ms=%.3f pixels_ms=%.3f vit_ms=%.3f',
                          self.parallel.leader(replica), len(batch['jobs']), batch['patch_count'],
                          sum(job.cpu_prep_ms for job in batch['jobs']), ready_ms / len(batch['jobs']),
                          timing.get('encode_gpu_ms', 0), timing.get('assemble_gpu_ms', 0),
                          timing.get('output_stage_gpu_ms', 0), timing.get('output_write_ms', 0),
                          timing.get('output_bytes', 0), timing.get('pack_cpu_ms', 0), timing.get('h2d_ms', 0),
                          timing.get('pixels_ms', 0), timing.get('vit_ms', 0))
            self.scheduler.batch_done(message['batch_id'], replica, status=message.get('status', 0),
                                      error=message.get('error', ''), timing=message.get('timing', {}),
                                      notifications=message.get('notifications', []),
                                      writer_fenced=message.get('writer_fenced', False))
        else:
            raise RuntimeError(f"Unknown Encoder actor message: {message['kind']}")

    def _prepared(self):
        while True:
            try:
                key, future = self.prepared.get_nowait()
            except queue.Empty:
                return
            try:
                owner, plan, elapsed = future.result()
            # 准备任务的任意失败都必须传回调度器，完成对应请求。
            except Exception as error:  # pylint: disable=broad-except
                self.scheduler.prepared(key, error=error)
            else:
                if not self.scheduler.prepared(key, owner, plan, elapsed):
                    owner.close()
                    owner.unlink()

    def _complete(self):
        while self.scheduler.completed:
            request = self.scheduler.completed.popleft()
            if self.failed:
                # Local process death proves a shmem writer stopped. It cannot
                # fence a WRITE already travelling to a remote TENT receiver.
                if self.sessions[request.key[0]]['transport'] == 'tent':
                    continue
                request.writer_fenced = True
            timing = {'version': 1, 'cpu_prep_ms': sum(job.cpu_prep_ms for job in request.jobs),
                      'cpu_queue_wait_ms': sum((job.cpu_start_ns - request.enqueue_ns) / 1e6
                                               for job in request.jobs if job.cpu_start_ns),
                      'ready_queue_wait_ms': sum(job.ready_queue_wait_ms for job in request.jobs),
                      'batches': list(request.batch_timings.values()),
                      'service_wall_ms': (time.perf_counter_ns() - request.enqueue_ns) / 1e6}
            self._send(request.key[0], {'kind': 'done', 'id': request.key[1], 'status': request.status,
                                        'error': request.error, 'physical_done': True,
                                        'writer_fenced': request.writer_fenced,
                                        'notifications': list(request.notifications.values()), 'timing': timing})
        for identity, session in list(self.sessions.items()):
            if session['closing'] and not session['retiring'] \
                    and not any(key[0] == identity for key in self.scheduler.requests):
                session['retiring'] = True
                self._operation(identity, 'bye', list(session['arenas'].values()))

    def _fail_after_reap(self, reason):
        """CPU work and local actors are gone; remote RMA may remain unknown."""
        self.failed = True
        self.scheduler.fail_after_reap(reason)
        self._complete()
        for identity, session in list(self.sessions.items()):
            fenced = session['transport'] != 'tent'
            self._send(identity, {'kind': 'fatal', 'status': RET_ENCODER_UNAVAILABLE, 'error': reason,
                                  'physical_done': fenced, 'writer_fenced': fenced})

    def _reap(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
        for process in self.processes:
            process.wait()

    def run(self):
        context = zmq.Context()
        self.front, self.back = (context.socket(zmq.ROUTER) for _ in range(2))
        for socket in (self.front, self.back):
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDHWM, 0)
            socket.setsockopt(zmq.RCVHWM, 0)
            socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
        back_endpoint = f'ipc://@ksana-encoder-actors-{os.getpid()}-{uuid.uuid4().hex}'
        self.front.bind(self.endpoint)
        self.back.bind(back_endpoint)
        rendezvous = None
        try:
            if self.parallel.group_size > 1:
                rendezvous = tempfile.TemporaryDirectory(prefix='ksana-encoder-group-')
            for rank, _gpu in enumerate(self.gpus):
                replica = rank // self.parallel.group_size
                mask = ','.join(self.gpus[member] for member in self.parallel.ranks(replica))
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES=mask, ENCODER_GPU=mask)
                config_file = getattr(self.resolved, 'config_file', '')
                if config_file:
                    environment['KSANA_ENCODER_CONFIG_FILE'] = config_file
                else:
                    environment.pop('KSANA_ENCODER_CONFIG_FILE', None)
                from .utils import _configure_visible_devices
                _configure_visible_devices(mask, environment)
                if self.parallel.group_size > 1:
                    # Synchronous collectives order buffers on the current stream
                    # via Work.wait(), allowing stream-ordered allocator reuse.
                    environment.setdefault('TORCH_NCCL_AVOID_RECORD_STREAMS', '1')
                environment['PYTHONPATH'] = os.pathsep.join(
                    filter(None, (str(Path(__file__).resolve().parents[1]), environment.get('PYTHONPATH'))))
                command = [sys.executable, '-m', __package__ + '.worker']
                command.extend(('--model', self.model, '--plugin-name', self.resolved.plugin_name,
                                '--endpoint', back_endpoint, '--rank', str(rank),
                                '--parent-pid', str(os.getpid())))
                if self.resolved.plugin_dir:
                    command.extend(('--plugin-dir', self.resolved.plugin_dir))
                if rendezvous is not None:
                    command.extend(('--local-rank', str(self.parallel.local_rank(rank)),
                                    '--tensor-size', str(self.parallel.tensor_size),
                                    '--context-size', str(self.parallel.context_size),
                                    '--init-method', f'file://{rendezvous.name}/group-{replica}'))
                self.processes.append(subprocess.Popen(command, env=environment))
            self.spawned_at = time.monotonic()
            self._log_spawned_workers()
            poller = zmq.Poller()
            for socket in (self.front, self.back):
                poller.register(socket, zmq.POLLIN)
            poller.register(self.wake_read, zmq.POLLIN)
            while True:
                events = dict(poller.poll(100))
                if self.wake_read in events:
                    try:
                        while os.read(self.wake_read, 4096):
                            pass
                    except BlockingIOError:
                        pass
                if self.front in events:
                    while self.front.poll(0):
                        self._frontend(self.front.recv_multipart(copy=False))
                if self.back in events:
                    while self.back.poll(0):
                        self._backend(self.back.recv_multipart(copy=False))
                self._prepared()
                self.scheduler.expire()
                self._report_slow_startup()
                for rank, process in enumerate(self.processes):
                    if process.poll() is not None:
                        while self.back.poll(0):
                            self._backend(self.back.recv_multipart(copy=False))
                        raise RuntimeError(self._worker_failure(rank, process))
                if self.stopping:
                    for identity in list(self.sessions):
                        self._close_session(identity, 'Encoder service stopping')
                self._complete()
                self._dispatch_operations()
                self._dispatch_batches()
                if self.stopping and not self.sessions and not self.scheduler.requests:
                    break
            for rank in self.ready_processes:
                self.back.send_multipart([str(rank).encode(), msgpack.packb({'kind': 'stop'}, use_bin_type=True)])
            for process in self.processes:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        except Exception as error:
            self.failed = True
            self._reap()
            self.cpu.shutdown(wait=True, cancel_futures=True)
            self._prepared()
            self._fail_after_reap(str(error))
            raise
        finally:
            if rendezvous is not None:
                rendezvous.cleanup()
            self.cpu.shutdown(wait=True, cancel_futures=True)
            self._prepared()
            for socket in (self.front, self.back):
                socket.close()
            context.term()
            for descriptor in (self.wake_read, self.wake_write):
                os.close(descriptor)


    def _flush_log(self):
        for handler in LOG.handlers:
            try:
                handler.flush()
            except OSError:
                pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except OSError:
            pass

    def _visible_gpu(self, rank):
        replica = rank // self.parallel.group_size
        return ','.join(self.gpus[member] for member in self.parallel.ranks(replica))

    def _log_spawned_workers(self):
        for rank, process in enumerate(self.processes):
            pid = getattr(process, 'pid', 0)
            LOG.info('Starting encoder rank=%d on GPU %s, pid=%d, %s', rank, self._visible_gpu(rank), pid,
                     process_startup_clue(pid) if pid else 'state=?')
        self._flush_log()

    def _worker_failure(self, rank, process):
        pid = getattr(process, 'pid', 0) or 0
        text = (f'Encoder rank {rank} (gpu {self._visible_gpu(rank)}, pid {pid}) exited prematurely '
                f'with return code {process.returncode}')
        error = self.startup_errors.get(rank, '')
        return f'{text}: {error}' if error else text

    def _report_slow_startup(self):
        if self.slow_startup_reported or self.spawned_at is None or not self.processes:
            return
        if len(self.ready_processes) >= len(self.processes):
            return
        if time.monotonic() - self.spawned_at < self.startup_clue_s:
            return

        def label(rank):
            process = self.processes[rank]
            pid = getattr(process, 'pid', 0) or 0
            text = f'rank={rank} gpu={self._visible_gpu(rank)} pid={pid}'
            proc = process_startup_clue(pid) if pid else ''
            error = self.startup_errors.get(rank, '')
            if proc:
                text = f'{text} {proc}'
            if error:
                text = f'{text} error={error}'
            return text

        missing = [label(rank) for rank in range(len(self.processes)) if rank not in self.ready_processes]
        ready = [label(rank) for rank in sorted(self.ready_processes)]
        message = (f'Encoder ranks not ready after {self.startup_clue_s:g}s: '
                   f'missing=[{"; ".join(missing) or "-"}]; ready=[{"; ".join(ready) or "-"}]')
        LOG.warning('%s', message)
        self._flush_log()
        # 引擎日志只看 C++ 客户端。把同一句送回去，10 分钟的 READY 超时之前就能对上 rank 和设备。
        reported = ' '.join(message.split())
        if len(reported) > 1500:
            reported = reported[:1500] + '...'
        for identity in list(self.sessions):
            self._send(identity, {'kind': 'startup_status', 'error': reported})
        self.slow_startup_reported = True


def run(config):
    """CPU 协调进程入口，会清空本进程可见设备并注册信号；宿主进程应通过 EncoderConfig.command() 启动。"""
    from .utils import _configure_visible_devices
    _configure_visible_devices('')
    os.environ['ENCODER_GPU'] = ''
    if config.config_file:
        from .utils import configure_process_logging
        configure_process_logging(config.config_file)
    if not LOG.handlers:
        update_log_config()
    LOG.info('Starting encoder coordinator pid=%d parent=%d endpoint=%s gpus=%s startup_timeout_ms=%d',
             os.getpid(), os.getppid(), config.endpoint, ','.join(config.encoder_gpu), config.startup_timeout_ms)
    for handler in LOG.handlers:
        handler.flush()
    if config.parent_pid:
        import ctypes
        import ctypes.util
        libc = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)
        if libc.prctl(1, signal.SIGTERM) or os.getppid() != config.parent_pid:
            raise RuntimeError('Managed Encoder parent disappeared during startup')
    values = vars(config).copy()
    for name in ('model', 'endpoint', 'encoder_gpu'):
        values.pop(name)
    service = EncoderService(config.model, config.endpoint, config.encoder_gpu, **values)
    signal.signal(signal.SIGTERM, lambda *_: service.stop())
    signal.signal(signal.SIGINT, lambda *_: service.stop())
    service.run()


def main(argv=None):
    run(parse_service_config(argv))


if __name__ == '__main__':
    main()
