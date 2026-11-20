# Copyright 2026 Tencent Inc. All rights reserved.
"""Output registration, scatter WRITE and ownership with a CPU-only SDK double."""
import ctypes
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# 测试先设置源码搜索路径或导入隔离，再加载被测模块。
from ksana_encoder import worker  # noqa: E402


@pytest.fixture
def writer(monkeypatch):
    class Engine:
        def __init__(self):
            self.events, self.failure, self.requests = [], None, []

        def available(self):
            return True

        def register_local_memory_ex(self, address, length, options):
            self.events.append(('register', address, length, options.shm_path))
            if self.failure == 'register':
                raise RuntimeError('registration failed')

        def unregister_local_memory(self, *args):
            self.events.append(('unregister', *args))

        def open_segment(self, agent):
            return agent

        def close_segment(self, agent):
            self.events.append(('close', agent))

        def allocate_transfer_batch(self, count):
            self.events.append(('allocate', count))
            return 0 if self.failure == 'allocate' else 7

        def get_segment_name(self):
            return 'source'

        def submit_transfer(self, batch, requests):
            self.requests = requests
            self.events.append(('submit', batch))
            if self.failure == 'submit':
                raise RuntimeError('post failed')
            for request in requests:
                ctypes.memmove(request.target, request.source, request.length)

        def get_transfer_status_overall(self, batch):
            if self.failure == 'status':
                raise RuntimeError('status unknown')
            return SimpleNamespace(state='complete', bytes=sum(r.length for r in self.requests)
                                   - int(self.failure == 'bytes'))

        def send_notifi(self, peer, notification):
            self.events.append(('notify', peer, notification))
            if self.failure == 'notify':
                raise RuntimeError('notification failed')

        def free_transfer_batch(self, batch):
            self.events.append(('free', batch))
            if self.failure == 'free':
                raise RuntimeError('free failed')
    engine = Engine()
    module = SimpleNamespace(TransferEngine=lambda: engine, MemoryOptions=SimpleNamespace,
                             Request=lambda op, source, peer, target, length: SimpleNamespace(
                                 op=op, source=source, peer=peer, target=target, length=length),
                             OpCode=SimpleNamespace(WRITE='write'),
                             TransferStatusEnum=SimpleNamespace(INITIAL='initial', PENDING='pending',
                                                                COMPLETED='complete'),
                             Notification=lambda peer, token: (peer, token))
    monkeypatch.setattr(worker, 'load_tent', lambda: module)

    class Event:
        def record(self, *_):
            pass

        def elapsed_time(self, _):
            return 0
    monkeypatch.setattr(torch.cuda, 'Event', lambda **_: Event())
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda.nvtx, 'range', lambda _: nullcontext())
    value = worker.OutputWriters(source_bytes=64)
    value._kunlun = False  # 此测试使用 CUDA/TENT SDK 替身。
    cuda_events = []
    value._runtime = SimpleNamespace(cudaHostRegister=lambda *args: cuda_events.append(('pin', args)) or 0,
                                     cudaHostUnregister=lambda *args: cuda_events.append(('unpin', args)) or 0,
                                     cudaMemcpyAsync=lambda dst, src, length, *_:
                                     ctypes.memmove(dst, src, length) and 0)
    yield value, engine, cuda_events
    # The double performs no asynchronous DMA. Release its simulated unknown
    # batch only in fixture cleanup; production exits the actor instead.
    value.pending = None
    engine.failure = None
    value.close()


def register(writer, identity='target'):
    value, _, _ = writer
    target = ctypes.create_string_buffer(128)
    value.register(dict(id=identity, transport='tent', bytes=128, agent=identity,
                        address=ctypes.addressof(target)))
    return target


def item(identity, span, offset, user):
    return dict(id=user, target=dict(arena=identity, offset=offset, length=span.numel() * 2,
                                     shape=list(span.shape), dtype='bf16'))


def test_scatter_flushes_before_reusing_stage_and_notifies_exact_users(writer):
    value, engine, _ = writer
    first, second = register(writer), register(writer, 'second')
    spans = [torch.arange(24, dtype=torch.bfloat16).reshape(3, 8), torch.ones(2, 8, dtype=torch.bfloat16)]
    notes, timing = value.write(spans, [item('target', spans[0], 8, 10), item('second', spans[1], 16, 20)],
                                'batch', SimpleNamespace(synchronize=lambda: None))
    assert first.raw[8:56] == bytes(spans[0].view(torch.uint8).flatten().tolist())
    assert second.raw[16:48] == bytes(spans[1].view(torch.uint8).flatten().tolist())
    assert [note['users'] for note in notes] == [[10], [20], [20]]
    assert all(note['peer'] == 'source' and note['token'].startswith('batch:') for note in notes)
    assert timing['output_bytes'] == timing['output_write_bytes'] == 80
    assert timing['output_write_count'] == 3 and value.pending is None
    operations = [event[0] for event in engine.events if event[0] in ('submit', 'notify', 'free')]
    assert operations == ['submit', 'notify', 'free'] * 3


@pytest.mark.parametrize('failure', ['submit', 'status', 'bytes', 'notify', 'free'])
def test_uncertain_write_retains_batch_stage_and_registration(writer, failure):
    value, engine, _ = writer
    target = register(writer)
    engine.failure = failure
    stage = value.stage
    with pytest.raises(worker.UnknownWrite):
        value._write_tent('target', [(0, 0, 8, 1)], 'token')
    assert target is not None and value.pending == 7 and value.stage is stage
    for operation in (lambda: value.retire('target'), value.close,
                      lambda: value.write([], [], 'later', None)):
        with pytest.raises(worker.UnknownWrite):
            operation()
    assert not any(event[0] in ('unregister', 'close') for event in engine.events)


def test_allocation_failure_before_post_does_not_claim_unknown_dma(writer):
    value, engine, _ = writer
    target = register(writer)
    engine.failure = 'allocate'
    with pytest.raises(RuntimeError, match='allocation failed'):
        value._write_tent('target', [(0, 0, 8, 1)], 'token')
    assert target is not None and value.pending is None
    value.retire('target')


def test_register_failure_unpins_and_unlinks_named_stage(writer, monkeypatch):
    value, engine, cuda_events = writer
    engine.failure = 'register'
    names = set(Path('/dev/shm').glob('ksana-tent-source-*'))
    with pytest.raises(RuntimeError, match='registration failed'):
        register(writer)
    assert value.stage is None and value.stage_mapping is None and value.engine is None
    assert [event[0] for event in cuda_events] == ['pin', 'unpin']
    assert set(Path('/dev/shm').glob('ksana-tent-source-*')) == names


def test_normal_close_retires_peer_then_registration_and_mapping(writer):
    value, engine, cuda_events = writer
    target = register(writer)
    name, mapping = value.stage_name, value.stage_mapping
    value.close()
    assert target is not None and mapping.closed and not (Path('/dev/shm') / name).exists()
    assert [event[0] for event in engine.events] == ['register', 'close', 'unregister']
    assert [event[0] for event in cuda_events] == ['pin', 'unpin']
    value.close()


@pytest.mark.parametrize('transport', ['invalid', 'mooncake'])
def test_invalid_transports_do_not_import_sdk(writer, monkeypatch, transport):
    value, _, _ = writer
    monkeypatch.setattr(worker, 'load_tent', lambda: pytest.fail('must not import SDK'))
    with pytest.raises(ValueError, match='shmem/zmq/tent'):
        value.register(dict(id='old', transport=transport))


def test_zmq_output_needs_no_shared_mapping_or_tent(writer, monkeypatch):
    value, engine, cuda_events = writer
    monkeypatch.setattr(worker, 'load_tent', lambda: pytest.fail('ZeroMQ must not load TENT'))
    value.register(dict(id='remote', transport='zmq', name='not-on-this-host', bytes=4096))
    span = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    target = dict(arena='remote', offset=64, length=16, shape=[2, 4], dtype='bf16')
    notifications, _ = value.write([span], [dict(id=7, client=b'caller', target=target)], 'batch',
                                    SimpleNamespace(synchronize=lambda: None))
    assert notifications == [] and not engine.events and not cuda_events
    metadata, payload = value.payloads[0]
    assert metadata == dict(id=7, client=b'caller', offset=64, length=16)
    assert bytes(payload) == bytes(span.view(torch.uint8).numpy())
