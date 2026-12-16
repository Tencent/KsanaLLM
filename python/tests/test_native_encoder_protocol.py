# Copyright 2026 Tencent Inc. All rights reserved.
#
# ==============================================================================
"""Wire/lifecycle checks without sockets, CUDA, services or native bindings."""
import ast
import asyncio
import copy
import hashlib
import io
import json
import os
import sys
import threading
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import msgpack
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ksana_encoder  # noqa: E402
# 测试先设置源码搜索路径或导入隔离，再加载被测模块。
from ksana_encoder.caller import EncoderRuntime, NativeResult  # noqa: E402
from ksana_encoder.model import load_model_module  # noqa: E402
from ksana_encoder.model import EncoderError, processor_digest  # noqa: E402
from ksana_encoder.service import EncoderService  # noqa: E402
from ksana_encoder.status import RET_INVALID_ARGUMENT  # noqa: E402

load_vision_module = partial(load_model_module,
                             Path(ksana_encoder.__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41')
plan_image = load_vision_module('encoder_adapter').plan_image


class Socket:
    def __init__(self):
        self.sent = []

    def send_multipart(self, frames, **kwargs):
        self.sent.append((frames[0], msgpack.unpackb(frames[1], raw=False)))


class CPU:
    def __init__(self):
        self.pending = []

    def submit(self, function, job):
        future = Future()
        self.pending.append((job, future))
        return future


def parts(identity, header, frames=()):
    return [identity, SimpleNamespace(buffer=msgpack.packb(header, use_bin_type=True)),
            *(SimpleNamespace(buffer=memoryview(frame)) for frame in frames)]


@pytest.fixture
def service(tmp_path, monkeypatch):
    config = {'model_type': 'deepseek_v41', 'image_token_id': 99, 'vision_config': {
        'num_attention_heads': 16}, 'text_config': {'hidden_size': 8}}
    (tmp_path / 'config.json').write_text(json.dumps(config))
    adapter = load_vision_module('encoder_adapter')
    monkeypatch.setattr(adapter.EncoderAdapter, 'validate_parallel',
                        lambda self, p: adapter.validate_dimensions(self.config['vision_config'], p))
    value = EncoderService(tmp_path, 'not-opened', ['3', '4'], model_id='model')
    value.cpu.shutdown(wait=True)
    value.cpu = CPU()
    value.front, value.back = Socket(), Socket()
    yield value
    os.close(value.wake_read)
    os.close(value.wake_write)


def hello(service):
    arena = {'id': 'arena', 'transport': 'shmem', 'name': 'unused', 'bytes': 1 << 20}
    return {'v': 1, 'kind': 'hello', 'client_id': 'client', 'model_id': service.model_id,
            'processor_digest': service.digest, 'output_transport': 'shmem', 'arenas': [arena]}


def test_startup_failure_is_kept_for_the_fatal_message(service):
    service._backend(parts(b'1', {'kind': 'startup_failed', 'rank': 1, 'pid': 9,
                                  'error': 'RuntimeError: wait for noc idle timeout'}))
    process = SimpleNamespace(pid=99999999, returncode=1)
    service.processes = [SimpleNamespace(pid=os.getpid(), returncode=0), process]
    assert service._worker_failure(1, process) == (
        'Encoder rank 1 (gpu 4, pid 99999999) exited prematurely with return code 1: '
        'RuntimeError: wait for noc idle timeout')
    assert service._worker_failure(0, SimpleNamespace(pid=99999998, returncode=2)) == (
        'Encoder rank 0 (gpu 3, pid 99999998) exited prematurely with return code 2')


def test_slow_startup_names_the_missing_rank_once(service):
    service.processes = [SimpleNamespace(pid=os.getpid()), SimpleNamespace(pid=os.getpid())]
    service.ready_processes.add(0)
    service.spawned_at = 0
    service.sessions[b'identity'] = {'client_id': 'client'}
    service._report_slow_startup()
    assert service.slow_startup_reported
    identity, message = service.front.sent[-1]
    assert identity == b'identity'
    assert message['kind'] == 'startup_status' and message['client_id'] == 'client'
    assert 'not ready after 120s' in message['error']
    assert 'rank=1 gpu=4' in message['error'] and 'rank=0 gpu=3' in message['error']
    service._report_slow_startup()
    assert len(service.front.sent) == 1


def test_mismatched_startup_failure_is_rejected(service):
    with pytest.raises(RuntimeError, match='Mismatched Encoder startup failure'):
        service._backend(parts(b'1', {'kind': 'startup_failed', 'rank': 0, 'pid': 9, 'error': 'no'}))


def acknowledge(service, operation, rank):
    service._backend(parts(str(rank).encode(), {'kind': 'adapter_ready', 'op': operation, 'status': 0}))


def connect(service):
    service._frontend(parts(b'identity', hello(service)))
    operation, = service.operations
    acknowledge(service, operation, 0)
    acknowledge(service, operation, 1)


def test_digest_matches_raw_config_contract():
    raw = b'{"image_token_id": 99}\n'
    assert processor_digest(raw) == 'sha256:' + hashlib.sha256(raw).hexdigest()
    assert processor_digest(raw) != processor_digest(raw.replace(b' ', b''))


def test_hello_requires_every_rank_and_error_has_session_identity(service):
    wrong = dict(hello(service), processor_digest='incorrect')
    service._frontend(parts(b'identity', wrong))
    assert service.front.sent[-1][1] == {'v': 1, 'kind': 'ready', 'client_id': 'client',
                                         'status': 2000, 'error': 'Encoder processor/model mismatch'}
    service._frontend(parts(b'identity', hello(service)))
    operation, = service.operations
    count = len(service.front.sent)
    acknowledge(service, operation, 0)
    assert len(service.front.sent) == count
    acknowledge(service, operation, 1)
    reply = service.front.sent[-1][1]
    assert reply['kind'] == 'ready' and reply['client_id'] == 'client' and reply['ranks'] == 2


def test_normal_done_and_fatal_have_matching_session_id(service):
    connect(service)
    service._send(b'identity', {'kind': 'done', 'id': 17, 'status': 0})
    service._send(b'identity', {'kind': 'fatal', 'status': 2005, 'writer_fenced': True})
    assert all(reply['v'] == 1 and reply['client_id'] == 'client' for _, reply in service.front.sent)


def test_close_session_waits_for_every_rank_retirement(service):
    connect(service)
    service._frontend(parts(b'identity', {'v': 1, 'kind': 'close_session', 'client_id': 'client'}))
    service._complete()
    operation, = service.operations
    count = len(service.front.sent)
    acknowledge(service, operation, 0)
    assert len(service.front.sent) == count and b'identity' in service.sessions
    acknowledge(service, operation, 1)
    assert service.front.sent[-1][1] == {'v': 1, 'kind': 'bye', 'client_id': 'client',
                                         'status': 0, 'physical_done': True}
    assert not service.sessions


def test_cache_partial_miss_uses_original_span_positions(service):
    connect(service)
    # Native cache already has original image 0; only image 1 is sent to E.
    header = {'v': 1, 'kind': 'encode', 'client_id': 'client', 'id': 13, 'model_id': 'model',
              'processor_digest': service.digest, 'images': [{'frame': 0, 'start': 9, 'count': 4, 'content_hash': 123}],
              'targets': [{'arena': 'arena', 'offset': 128, 'length': 64, 'shape': [4, 8], 'dtype': 'bf16'}]}
    service._frontend(parts(b'identity', header, [b'compressed-miss-image']))
    request = service.scheduler.requests[(b'identity', 13)]
    assert request.jobs[0].image['start'] == 9
    assert request.jobs[0].raw == b'compressed-miss-image'
    assert len(service.cpu.pending) == 1


def test_cancel_removes_unstarted_cpu_work_but_waits_for_running_owner(service):
    connect(service)
    images = [{'frame': index, 'start': index * 4, 'count': 4, 'content_hash': index}
              for index in range(2)]
    targets = [{'arena': 'arena', 'offset': index * 64, 'length': 64, 'shape': [4, 8], 'dtype': 'bf16'}
               for index in range(2)]
    header = {'v': 1, 'kind': 'encode', 'client_id': 'client', 'id': 13, 'model_id': 'model',
              'processor_digest': service.digest, 'images': images, 'targets': targets}
    service._frontend(parts(b'identity', header, [b'first', b'second']))
    running, queued = [future for _, future in service.cpu.pending]
    assert running.set_running_or_notify_cancel()
    service.scheduler.cancel((b'identity', 13))
    assert queued.cancelled() and not running.cancelled()
    service._prepared()
    service._complete()
    assert not any(reply['kind'] == 'done' for _, reply in service.front.sent)
    owner = SimpleNamespace(close=lambda: None, unlink=lambda: None)
    running.set_result((owner, SimpleNamespace(work=1), 0.5))
    service._prepared()
    service._complete()
    reply = service.front.sent[-1][1]
    assert reply['kind'] == 'done' and reply['status'] == 2004 and reply['physical_done']
    assert not service.scheduler.jobs and not service.scheduler.requests


@pytest.mark.parametrize('transport,fenced', [('shmem', True), ('tent', False)])
def test_actor_reap_only_fences_local_shmem_writer(service, transport, fenced):
    message = hello(service)
    message['output_transport'] = message['arenas'][0]['transport'] = transport
    if transport == 'tent':
        message['arenas'][0].update(agent='receiver', address=4096)
    service._frontend(parts(b'identity', message))
    operation, = service.operations
    acknowledge(service, operation, 0)
    acknowledge(service, operation, 1)
    request = service.scheduler.submit(b'identity', {'id': 5,
                                                     'images': [{'frame': 0, 'count': 4}],
                                                     'targets': [{'arena': 'arena', 'offset': 0, 'length': 64,
                                                                  'shape': [4, 8], 'dtype': 'bf16'}]}, [b'raw'])
    service.scheduler.prepared(request.jobs[0].key, plan=SimpleNamespace(work=1))
    service.scheduler.idle.add(0)
    service.scheduler.batches()
    service._fail_after_reap('actor lost with unknown write')
    replies = [reply for _, reply in service.front.sent if reply['kind'] in ('done', 'fatal')]
    assert replies[-1]['kind'] == 'fatal'
    assert replies[-1]['physical_done'] is fenced and replies[-1]['writer_fenced'] is fenced
    if not fenced:
        assert [reply['kind'] for reply in replies] == ['fatal']
    assert not service.scheduler.requests and not service.scheduler.jobs


def test_engine_close_failure_still_closes_native_serving():
    # Execute the real method without importing the native extension during this CPU test.
    path = Path(__file__).resolve().parents[1] / 'ksana_llm/ksana_engine.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'KsanaLLMEngine')
    method = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == 'close_engine')
    from ksana_llm.exceptions import KsanaEngineError
    namespace = {'asyncio': asyncio, 'KsanaEngineError': KsanaEngineError}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    events = []

    def fail():
        events.append('encoder')
        raise EncoderError('remote writer unknown', 2005)
    target = SimpleNamespace(_ksana_plugin=SimpleNamespace(close=fail),
                             _serving=SimpleNamespace(close=lambda: events.append('serving') or Status()))
    with pytest.raises(EncoderError, match='remote writer unknown'):
        asyncio.run(namespace['close_engine'](target))
    assert events == ['encoder', 'serving']


class Status:
    def __init__(self, code=0):
        self.code = code

    # 仿真 libtorch_serving.Status 接口。
    def OK(self):  # pylint: disable=invalid-name
        return self.code == 0

    # 仿真 libtorch_serving.Status 接口。
    def GetCode(self):  # pylint: disable=invalid-name
        return SimpleNamespace(value=self.code)

    # 仿真 libtorch_serving.Status 接口。
    def GetMessage(self):  # pylint: disable=invalid-name
        return 'fake failure'


def test_engine_close_reports_native_serving_failure():
    """编码器正常关闭后，C++ serving 的关闭错误仍传给调用方。"""
    from ksana_llm.exceptions import KsanaEngineError
    path = Path(__file__).resolve().parents[1] / 'ksana_llm/ksana_engine.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'KsanaLLMEngine')
    method = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == 'close_engine')
    namespace = {'asyncio': asyncio, 'KsanaEngineError': KsanaEngineError}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    events = []
    target = SimpleNamespace(_ksana_plugin=SimpleNamespace(close=lambda: events.append('encoder')),
                             _serving=SimpleNamespace(close=lambda: events.append('serving') or Status(3004)))
    with pytest.raises(KsanaEngineError, match='fake failure'):
        asyncio.run(namespace['close_engine'](target))
    assert events == ['encoder', 'serving']


class Ticket:
    def __init__(self, input=None):
        self.input = input
        self.cancelled = []

    def wait(self):
        return Status()

    def cancel(self, reason):
        self.cancelled.append(reason)


class Client:
    def __init__(self, options, embedding_store=None):
        self.options = json.loads(options)
        self.submitted = []
        self.closed = 0
        self.close_status = Status()

    def submit(self, header, frames, source, tokens):
        target = SimpleNamespace(**{key: value for key, value in vars(source).items()
                                    if key not in ('input_tokens', 'input_refit_embedding')})
        target.input_tokens = list(tokens)
        target.input_refit_embedding = SimpleNamespace(pos=[], embeddings=[], embedding_bytes=[],
                                                       embedding_tensors=[], additional_tensors=[])
        self.submitted.append((msgpack.unpackb(header, raw=False), frames, target))
        self.ticket = Ticket(target)
        return self.ticket

    def close(self):
        self.closed += 1
        return self.close_status


@pytest.fixture
def runtime(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    raw = json.dumps({'model_type': 'deepseek_v41', 'image_token_id': 99,
                      'vision_config': {'patch_size': 14, 'num_attention_heads': 16,
                                        'downsample_ratio': 3, 'max_image_tokens': 256},
                      'text_config': {'hidden_size': 8}}, indent=2).encode()
    (model / 'config.json').write_bytes(raw)
    config = tmp_path / 'engine.yaml'
    config.write_text(yaml.safe_dump({'setting': {'multimodal': {
        'encoder_client': 'native', 'encoder_service_endpoint': 'unused'}}}))
    plugin = SimpleNamespace(
        config_file=str(config), model_dir=str(model),
        embedding_store_bytes=1 << 28, embedding_store=object())
    value = EncoderRuntime.from_config(plugin, native_class=Client)
    value.results = []
    original_submit = value.submit

    def tracked_submit(*args, **kwargs):
        result = original_submit(*args, **kwargs)
        value.results.append(result)
        return result
    value.submit = tracked_submit
    yield value, plugin
    value.close()


def test_runtime_uses_same_digest_cache_units_and_no_per_request_connections(runtime):
    value, _ = runtime
    assert value.client.options['processor_digest'] == value.digest
    assert 'cache_bytes' not in value.client.options and 'arena_bytes' not in value.client.options
    assert value.process is None
    from PIL import Image
    encoded = io.BytesIO()
    Image.new('RGB', (50, 42), (127, 100, 250)).save(encoded, format='PNG')
    raw = encoded.getvalue()
    plan = plan_image(raw, value.adapter.config)
    image_id = value.adapter.image_token_id
    for _ in range(2):
        target = SimpleNamespace(input_tokens=[])
        result = value.submit(target, [10, image_id, 11], [{'data': raw}], prefix_cache=True,
                              metadata={'request_id': 'external', 'attempt_id': 'a', 'deadline_unix_ms': 1234})
        actual = result.result()
        header, frames, submitted = value.client.submitted[-1]
        assert actual is submitted and actual is not target and frames == [raw]
        assert len(actual.input_tokens) == plan.tokens + 2
        assert target.input_tokens == []
        assert not {'input_tokens', 'original_tokens'} & header.keys()
        assert header['images'] == [{'frame': 0, 'start': 1, 'count': plan.tokens,
                                    'content_hash': plan.content_hash, 'digest': hashlib.sha256(raw).digest()}]
        assert header['request_id'] == 'external' and header['deadline_unix_ms'] == 1234
        assert header['processor_digest'] == value.digest
    assert len(value.client.submitted) == 2


def test_pre_submit_cancel_has_no_native_admission(runtime):
    value, _ = runtime
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(EncoderError, match='before Encoder submit'):
        value.submit(SimpleNamespace(), [], [], cancelled=cancelled)
    assert not value.client.submitted


def test_native_result_abandon_signals_but_does_not_complete_fake_work():
    ticket = Ticket()
    result = NativeResult(ticket)
    del result
    assert ticket.cancelled == ['Native preprocessing result was abandoned']


def test_close_failure_still_reaps_owned_service_and_is_idempotent(runtime):
    value, _ = runtime
    stopped = []
    value._stop_owned = lambda: stopped.append('reaped')
    value.client.close_status = Status(2005)
    with pytest.raises(EncoderError):
        value.close()
    assert stopped == ['reaped'] and value.closed
    value.close()
    assert value.client.closed == 1


def test_adapter_retire_failure_cannot_publish_bye(service):
    connect(service)
    service._close_session(b'identity')
    service._complete()
    operation, = service.operations
    count = len(service.front.sent)
    with pytest.raises(RuntimeError, match='unregister failed'):
        service._backend(parts(b'0', {'kind': 'adapter_ready', 'op': operation,
                                      'status': 2005, 'error': 'unregister failed'}))
    assert len(service.front.sent) == count and b'identity' in service.sessions


def test_failed_async_copy_requires_cuda_fence_before_ordinary_error(monkeypatch):
    from contextlib import nullcontext

    import torch
    from ksana_encoder.worker import UnknownWrite, encode
    events = []

    class Event:
        def record(self, _):
            pass

    class Writers:
        failure = RuntimeError('cudaMemcpyAsync failed')

        def write(self, *_):
            raise self.failure
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: None)
    monkeypatch.setattr(torch.cuda, 'Event', lambda **_: Event())
    monkeypatch.setattr(torch.cuda.nvtx, 'range', lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: events.append('fenced'))
    backend = SimpleNamespace(encode=lambda *_: [], tensor_size=1, context_size=1)
    writers = Writers()
    with pytest.raises(RuntimeError, match='cudaMemcpyAsync failed'):
        encode(backend, [], writers, 'batch')
    assert events == ['fenced']

    def fatal(code):
        raise SystemExit(code)

    def unknown_sync():
        raise RuntimeError('CUDA completion unknown')
    monkeypatch.setattr(os, '_exit', fatal)
    monkeypatch.setattr(torch.cuda, 'synchronize', unknown_sync)
    with pytest.raises(SystemExit) as error:
        encode(backend, [], writers, 'batch')
    assert error.value.code == 70
    # A remote WRITE is not fenced by CUDA synchronization; actor must die directly.
    writers.failure = UnknownWrite('RMA completion unknown')
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: pytest.fail('CUDA cannot fence RMA'))
    with pytest.raises(SystemExit) as error:
        encode(backend, [], writers, 'batch')
    assert error.value.code == 70


def test_identical_hello_reuses_pending_registration_and_cached_ready(service):
    message = hello(service)
    service._frontend(parts(b'identity', message))
    operation, = service.operations
    pending = service.operations[operation]
    acknowledge(service, operation, 0)
    service._frontend(parts(b'identity', message))
    assert service.operations == {operation: pending} and pending['pending'] == {1}
    assert not service.front.sent
    acknowledge(service, operation, 1)
    expected = service.front.sent[-1][1]
    before = service.scheduler.requests.copy()
    service._frontend(parts(b'identity', message))
    assert service.front.sent[-1][1] == expected
    assert not service.operations and service.scheduler.requests == before


def test_lost_ready_routing_retains_session_for_identical_reconnect(service):
    import zmq

    class MissingPeer(Socket):
        def send_multipart(self, _, **kwargs):
            raise zmq.ZMQError(zmq.EHOSTUNREACH)
    message = hello(service)
    service.front = MissingPeer()
    service._frontend(parts(b'identity', message))
    operation, = service.operations
    acknowledge(service, operation, 0)
    acknowledge(service, operation, 1)
    session = service.sessions[b'identity']
    assert not session['closing'] and session['ready_reply']['status'] == 0
    service.front = Socket()
    service._frontend(parts(b'identity', message))
    assert service.front.sent[-1][1] == dict(session['ready_reply'], v=1)
    assert not service.operations


def test_changed_or_closing_hello_is_still_rejected(service):
    message = hello(service)
    service._frontend(parts(b'identity', message))
    operation, = service.operations
    changes = ({'client_id': 'other'}, {'model_id': 'other'}, {'processor_digest': 'other'},
               {'output_transport': 'tent'}, {'arenas': [dict(message['arenas'][0], bytes=4096)]})
    for changed in changes:
        service._frontend(parts(b'identity', dict(message, **changed)))
        assert list(service.operations) == [operation]
        assert service.sessions[b'identity']['hello'] == {
            key: message[key] for key in ('client_id', 'model_id', 'processor_digest', 'output_transport', 'arenas')}
    service._close_session(b'identity')
    count = len(service.front.sent)
    service._frontend(parts(b'identity', message))
    assert len(service.front.sent) == count and list(service.operations) == [operation]


@pytest.mark.parametrize('raw', [None, b'\xc1', b'\x81', msgpack.packb([]), msgpack.packb(None),
                                 msgpack.packb(1), msgpack.packb({}) + b'\x00'])
def test_bad_frontend_header_does_not_prevent_next_hello(service, raw):
    """缺帧、损坏编码或错误类型不创建会话，后续合法消息仍可处理。"""
    message = [b'identity'] if raw is None else [b'identity', SimpleNamespace(buffer=raw)]
    service._frontend(message)
    assert not service.sessions and not service.operations and not service.cpu.pending and not service.failed
    connect(service)
    assert service.front.sent[-1][1]['kind'] == 'ready'


@pytest.mark.parametrize('changed', [dict(v=True), dict(v=2), dict(kind=[]), dict(client_id=1),
                                     dict(arenas=None), dict(arenas=[None]), dict(output_transport='other')])
def test_invalid_hello_does_not_start_registration(service, changed):
    """握手校验失败时，worker 不会收到注册操作。"""
    service._frontend(parts(b'identity', dict(hello(service), **changed)))
    assert not service.sessions and not service.operations and not service.scheduler.requests


@pytest.mark.parametrize('changed', [dict(id=[]), dict(name='/tmp/arena'), dict(bytes=True), dict(bytes=0),
                                     dict(transport='tent'), dict(transport='other')])
def test_invalid_hello_arena_does_not_reach_worker(service, changed):
    """arena 描述在创建会话前校验，不能把坏参数下发给 worker。"""
    header = hello(service)
    header['arenas'][0].update(changed)
    service._frontend(parts(b'identity', header))
    assert not service.sessions and not service.operations
    assert service.front.sent[-1][1]['kind'] == 'ready' and service.front.sent[-1][1]['status'] == 2000


def frontend_encode(service):
    return {'v': 1, 'kind': 'encode', 'client_id': 'client', 'id': 13, 'model_id': service.model_id,
            'processor_digest': service.digest, 'images': [{'frame': 0, 'count': 4, 'content_hash': 123}],
            'targets': [{'arena': 'arena', 'offset': 0, 'length': 64, 'shape': [4, 8], 'dtype': 'bf16'}]}


@pytest.mark.parametrize('field,value', [
    ('id', True), ('id', '13'), ('id', -1), ('id', 0), ('deadline_unix_ms', 'later'),
    ('images', None), ('images', [None]), ('targets', []), ('targets', [None]),
    ('image.frame', -1), ('image.frame', 1), ('image.frame', True), ('image.count', 0), ('image.content_hash', []),
    ('target.arena', []), ('target.arena', 'other'), ('target.offset', -1), ('target.offset', '0'),
    ('target.offset', 1 << 20), ('target.length', 63), ('target.length', None), ('target.shape', [4]),
    ('target.shape', [True, 8]), ('target.shape', [4, 7]), ('target.dtype', 'fp32')])
def test_invalid_encode_is_rejected_before_cpu_work(service, field, value):
    """请求校验失败不会登记任务；合法会话仍能接收下一条请求。"""
    connect(service)
    header = frontend_encode(service)
    if '.' in field:
        section, name = field.split('.')
        header[section + 's'][0][name] = value
    else:
        header[field] = value
    service._frontend(parts(b'identity', header, [b'raw']))
    assert not service.scheduler.requests and not service.scheduler.jobs and not service.cpu.pending
    if type(header['id']) is int and 0 < header['id'] < 1 << 64:
        response = service.front.sent[-1][1]
        assert response['kind'] == 'done' and response['status'] == 2000 and response['writer_fenced']
    service._frontend(parts(b'identity', frontend_encode(service), [b'raw']))
    assert (b'identity', 13) in service.scheduler.requests and len(service.cpu.pending) == 1


def test_bad_control_and_wrong_session_do_not_mutate_live_request(service):
    """未知会话、错误取消和错误注册不能改变已有请求或 arena。"""
    connect(service)
    service._frontend(parts(b'identity', frontend_encode(service), [b'raw']))
    before = copy.deepcopy(service.sessions)
    sent = len(service.front.sent)
    service._frontend(parts(b'other', frontend_encode(service), [b'raw']))
    service._frontend(parts(b'identity', dict(frontend_encode(service), client_id='other'), [b'raw']))
    for changed in ({'id': '13'}, {'id': True}, {'id': 13, 'reason': []}):
        service._frontend(parts(b'identity', dict(v=1, kind='cancel', client_id='client', **changed)))
    service._frontend(parts(b'identity', {'v': 1, 'kind': 'close_session', 'client_id': 'client'}, [b'extra']))
    service._frontend(parts(b'identity', {'v': 1, 'kind': 'arena', 'client_id': 'client', 'arena': None}))
    assert service.sessions == before and not service.operations
    assert service.scheduler.requests[(b'identity', 13)].status == 0 and len(service.cpu.pending) == 1
    assert len(service.front.sent) == sent + 1 and service.front.sent[-1][1]['kind'] == 'arena_ready'


def test_last_invalid_target_does_not_partially_admit_request(service):
    """所有图片都校验成功后才登记请求，后面的坏目标不会留下前面的任务。"""
    connect(service)
    header = frontend_encode(service)
    header['images'].append(dict(header['images'][0], frame=1))
    header['targets'].append(dict(header['targets'][0], length=63))
    service._frontend(parts(b'identity', header, [b'first', b'second']))
    assert not service.scheduler.requests and not service.scheduler.jobs and not service.cpu.pending


def test_duplicate_encode_waits_for_running_owner_before_error_reply(service):
    """重复 ID 走取消流程，读取任务仍运行时不发送完成确认。"""
    connect(service)
    header = frontend_encode(service)
    service._frontend(parts(b'identity', header, [b'raw']))
    _, future = service.cpu.pending[0]
    assert future.set_running_or_notify_cancel()
    count = len(service.front.sent)
    service._frontend(parts(b'identity', header, [b'raw']))
    assert len(service.front.sent) == count and len(service.cpu.pending) == 1
    assert service.scheduler.requests[(b'identity', 13)].status == 2000
    future.set_exception(ValueError('cancelled preparation'))
    service._prepared()
    service._complete()
    response = service.front.sent[-1][1]
    assert response['kind'] == 'done' and response['status'] == 2000 and response['physical_done']


def test_frontend_internal_failure_is_not_swallowed(service, monkeypatch):
    """输入合法后发生的内部错误继续进入服务故障处理。"""
    connect(service)

    def fail(*_args):
        raise ValueError('executor failed')

    monkeypatch.setattr(service.cpu, 'submit', fail)
    with pytest.raises(ValueError, match='executor failed'):
        service._frontend(parts(b'identity', frontend_encode(service), [b'raw']))


def test_frontend_receives_zmq_frames_after_invalid_message(service, monkeypatch):
    """实际 multipart 帧中的坏 header 被拒绝后，同一连接仍能完成握手。"""
    import zmq

    with zmq.Context() as context:
        with context.socket(zmq.ROUTER) as router, context.socket(zmq.DEALER) as client:
            router.setsockopt(zmq.RCVTIMEO, 1000)
            client.setsockopt(zmq.RCVTIMEO, 1000)
            client.setsockopt(zmq.IDENTITY, b'identity')
            router.bind('inproc://frontend-validation')
            client.connect('inproc://frontend-validation')
            monkeypatch.setattr(service, 'front', router)
            client.send(b'\xc1')
            service._frontend(router.recv_multipart(copy=False))
            assert not service.sessions and not service.operations
            client.send(msgpack.packb(hello(service), use_bin_type=True))
            service._frontend(router.recv_multipart(copy=False))
            operation, = service.operations
            acknowledge(service, operation, 0)
            acknowledge(service, operation, 1)
            response = msgpack.unpackb(client.recv(), raw=False)
            assert response['kind'] == 'ready' and response['status'] == 0


def plugin_entry(native):
    # 加载实际入口方法；CPU 测试不初始化 GPU 或原生扩展。
    import functools
    path = Path(__file__).resolve().parents[1] / 'ksana_llm/ksana_plugin.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'KsanaPlugin')
    cls.body = [node for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name in ('preprocess', 'preprocess_async')]
    for method in cls.body:
        for arg in method.args.args:
            arg.annotation = None
    namespace = dict(__name__='ksana_llm.ksana_plugin', __package__='ksana_llm',
                     asyncio=asyncio, functools=functools, threading=threading, time=__import__('time'))
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), namespace)
    plugin = namespace['KsanaPlugin']()
    plugin._native_encoder = native
    plugin._ksana_plugin = None
    return plugin


@pytest.mark.parametrize('multimodal', [None, {}, {'images': []}])
@pytest.mark.parametrize('tokens', [[11, 22], [11, 99, 22]])
def test_native_entry_missing_image_fails_before_llm_enqueue(runtime, multimodal, tokens):
    value, _ = runtime
    target = SimpleNamespace(input_tokens=tokens[:])
    plugin = plugin_entry(value)
    enqueued = []
    if 99 in tokens:
        with pytest.raises(EncoderError, match='placeholder count'):
            plugin.preprocess(target, multimodal_data=multimodal)
            enqueued.append(target)
        assert not enqueued and not value.client.submitted
        assert target.input_tokens == tokens
    else:
        assert plugin.preprocess(target, multimodal_data=multimodal) is target
        enqueued.append(target)
        assert len(enqueued) == 1 and not value.client.submitted


def png_record():
    from PIL import Image
    encoded = io.BytesIO()
    Image.new('RGB', (50, 42)).save(encoded, format='PNG')
    return {'data': encoded.getvalue()}


@pytest.mark.parametrize('tokens,count', [([11, 99, 99, 22], 1), ([11, 99, 22], 2), ([11, 22], 1)])
def test_native_entry_image_count_mismatch_is_not_enqueued(runtime, tokens, count):
    value, _ = runtime
    target = SimpleNamespace(input_tokens=tokens[:])
    with pytest.raises(EncoderError, match='placeholder count'):
        plugin_entry(value).preprocess(target,
                                       multimodal_data={'images': [png_record()] * count})
    assert not value.client.submitted and target.input_tokens == tokens


@pytest.mark.parametrize('record', [{'data': b'not-an-image'}, {'data': b''}, {'url': '/no/such/image'}])
def test_native_entry_bad_image_preserves_target_and_never_submits(runtime, record):
    value, _ = runtime
    target = SimpleNamespace(input_tokens=[11, 99, 22])
    metrics = SimpleNamespace()
    with pytest.raises(Exception):
        plugin_entry(value).preprocess(target,
                                       multimodal_data={'images': [record]}, plugin_timing_metrics=metrics)
    assert not value.client.submitted and target.input_tokens == [11, 99, 22]
    assert metrics.encoder_time_ms >= 0


@pytest.mark.parametrize('count', [1, 2])
@pytest.mark.parametrize('asynchronous', [False, True])
def test_native_entry_valid_images_sync_and_async(runtime, count, asynchronous):
    value, _ = runtime
    original = [11] + [99] * count + [22]
    target = SimpleNamespace(input_tokens=original)
    metrics = SimpleNamespace()
    plugin = plugin_entry(value)
    kwargs = dict(multimodal_data={'images': [png_record()] * count}, plugin_timing_metrics=metrics)
    if asynchronous:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            actual = asyncio.run(plugin.preprocess_async(target, executor=pool, req_ctx={}, **kwargs))
    else:
        actual = plugin.preprocess(target, **kwargs)
    assert len(value.client.submitted) == 1
    assert len(value.client.submitted[0][0]['images']) == count
    assert actual is value.client.submitted[0][2] and actual is not target
    assert len(actual.input_tokens) > len(original)
    assert target.input_tokens == original
    timing = value.results[-1].timing
    assert timing['version'] == 1
    assert all(timing[key] >= 0 for key in ('caller_load_work_ms', 'caller_plan_work_ms',
                                            'caller_prepare_wall_ms', 'caller_expand_ms', 'request_wall_ms'))


@pytest.mark.parametrize('code', [0, 2000, 3004])
def test_native_result_records_wall_time_on_success_error_and_timeout(code):
    calls = []
    ticket = SimpleNamespace(wait=lambda: calls.append('wait') or Status(code), input=object())
    metrics = SimpleNamespace()
    result = NativeResult(ticket, metrics, timing={'caller_load_ms': 0.5})
    if code:
        with pytest.raises(EncoderError):
            result.result()
    else:
        result.result()
    result.wait()
    assert calls == ['wait']
    assert result.timing['caller_load_ms'] == 0.5
    assert metrics.encoder_time_ms == result.timing['request_wall_ms']


def test_shared_batch_timing_survives_service_completion_without_double_count(service):
    connect(service)
    requests = []
    for number in (1, 2):
        request = service.scheduler.submit(b'identity', {'id': number,
                                                         'images': [{'frame': 0, 'count': 4}],
                                                         'targets': [{'arena': 'arena', 'offset': 0, 'length': 64,
                                                                      'shape': [4, 8], 'dtype': 'bf16'}]}, [b'raw'])
        service.scheduler.prepared(request.jobs[0].key, plan=SimpleNamespace(work=1), cpu_ms=0.5)
        requests.append(request)
    service.scheduler.idle = {0}
    batch, = service.scheduler.batches()
    timing = {'vit_ms': 3.5, 'h2d_ms': 0.25, 'output_write_ms': 0.75}
    service.scheduler.batch_done(batch['id'], 0, timing=timing)
    service._complete()
    replies = [reply for _, reply in service.front.sent if reply['kind'] == 'done']
    assert len(replies) == 2
    for reply in replies:
        value = reply['timing']
        assert value['cpu_prep_ms'] == 0.5
        assert value['ready_queue_wait_ms'] >= 0
        assert value['batches'] == [{'batch_id': batch['id'], 'rank': 0, 'image_count': 2,
                                     'patch_count': 2, 'timing': timing}]
        assert 'vit_ms' not in value  # Shared GPU durations are not request sums.


@pytest.mark.parametrize('code', [2000, 3004])
def test_service_error_timing_keeps_completed_phases_and_empty_batches(service, code):
    connect(service)
    request = service.scheduler.submit(b'identity', {'id': 9,
                                                     'images': [{'frame': 0, 'count': 4}],
                                                     'targets': [{'arena': 'arena', 'offset': 0, 'length': 64,
                                                                  'shape': [4, 8], 'dtype': 'bf16'}]}, [b'raw'])
    service.scheduler.cancel(request.key, 'bad image/deadline', code)
    service.scheduler.prepared(request.jobs[0].key, error=ValueError('bad image'))
    service._complete()
    reply = service.front.sent[-1][1]
    assert reply['status'] == code
    assert reply['timing']['batches'] == [] and reply['timing']['service_wall_ms'] >= 0


@pytest.mark.parametrize('case', ['plain', 'missing', 'mismatch', 'bad', 'bad_second', 'valid'])
def test_actual_engine_preprocessing_gate_never_reaches_llm_after_image_failure(runtime, case):
    # Execute the actual generate prefix up to the first LLM enqueue. Replace only
    # model construction and I/O; preprocessing and exception propagation are real.
    import functools
    from concurrent.futures import ThreadPoolExecutor

    from ksana_llm.exceptions import KsanaEngineError
    path = Path(__file__).resolve().parents[1] / 'ksana_llm/ksana_engine.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'KsanaLLMEngine')
    method = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == 'generate')
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    cutoff = next(index for index, node in enumerate(method.body)
                  if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'input_tokens'
                                                          for t in node.targets))
    method.body = method.body[:cutoff] + [ast.Return(value=ast.Name(id='ksana_python_input', ctx=ast.Load()))]
    ast.fix_missing_locations(method)
    value, _ = runtime
    tokens = [11, 22] if case == 'plain' else [11, 99, 22]
    records = [] if case in ('plain', 'missing') else [png_record()] * (2 if case == 'mismatch' else 1)
    if case == 'bad':
        records = [{'data': b'broken'}]
    elif case == 'bad_second':
        tokens.insert(2, 99)
        records = [png_record(), {'data': b'broken'}]

    def build(*args, **kwargs):
        return (SimpleNamespace(input_tokens=tokens[:]), SimpleNamespace(),
                {'multimodal_data': {'images': records}})
    engine = SimpleNamespace(_ksana_plugin=plugin_entry(value),
                             _build_generator_config=lambda _: SimpleNamespace(max_new_tokens=2,
                                                                               temperature=1, top_p=1, top_k=1),
                             _format_access_log_headers=lambda _: '', _build_python_input=build)
    with ThreadPoolExecutor(max_workers=1) as pool:
        namespace = dict(asyncio=asyncio, time=__import__('time'), threading=threading,
                         functools=functools, plugin_executor=pool, KsanaEngineError=KsanaEngineError,
                         logger=SimpleNamespace(debug=lambda *_: None))
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        run = namespace['generate'](engine, {})
        if case in ('missing', 'mismatch', 'bad', 'bad_second'):
            with pytest.raises(KsanaEngineError) as failure:
                asyncio.run(run)
            if case in ('bad', 'bad_second'):
                assert failure.value.error_code == RET_INVALID_ARGUMENT
                assert f'IMAGE data at index {int(case == "bad_second")}' in str(failure.value)
            assert not value.client.submitted
        else:
            actual = asyncio.run(run)
            assert len(value.client.submitted) == (case == 'valid')
            if case == 'valid':
                assert actual is value.client.submitted[0][2]
                assert len(actual.input_tokens) > len(tokens)
            else:
                assert actual.input_tokens == tokens


def test_actual_service_cpu_error_reports_work_without_gpu_dispatch(service):
    from ksana_encoder.scheduler import ImageJob
    job = ImageJob('bad', (b'identity', 1), 0,
                   {'frame': 0, 'count': 4, 'content_hash': 1}, {}, b'not-an-image')
    with pytest.raises(Exception):
        service._prepare(job)
    assert job.cpu_start_ns > 0 and job.cpu_prep_ms >= 0 and job.owner is None


def test_cancelled_before_caller_load_keeps_wall_timing(runtime):
    value, _ = runtime
    cancelled = threading.Event()
    cancelled.set()
    metrics = SimpleNamespace()
    with pytest.raises(EncoderError):
        value.submit(SimpleNamespace(), [], [], cancelled=cancelled, metrics=metrics)
    assert metrics.encoder_time_ms >= 0
    assert not value.client.submitted


@pytest.mark.parametrize('code', [2000, 3004])
def test_async_native_failure_preserves_engine_error_code(runtime, code):
    from concurrent.futures import ThreadPoolExecutor

    from ksana_llm.exceptions import KsanaEngineError
    value, _ = runtime
    submit = value.client.submit

    def failed(*args):
        ticket = submit(*args)
        ticket.wait = lambda: Status(code)
        return ticket
    value.client.submit = failed
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(KsanaEngineError) as caught:
            asyncio.run(plugin_entry(value).preprocess_async(
                SimpleNamespace(input_tokens=[11, 99, 22]), executor=pool, req_ctx={},
                multimodal_data={'images': [png_record()]}))
    assert caught.value.error_code == code


def test_async_legacy_preprocessing_does_not_block_event_loop():
    from concurrent.futures import ThreadPoolExecutor
    started, release = threading.Event(), threading.Event()
    plugin = plugin_entry(None)

    def preprocess(*args, **kwargs):
        started.set()
        assert release.wait(5)
    plugin.preprocess = preprocess

    async def run(pool):
        task = asyncio.create_task(plugin.preprocess_async(object(), executor=pool, req_ctx={}))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        await task
    with ThreadPoolExecutor(max_workers=1) as pool:
        asyncio.run(asyncio.wait_for(run(pool), 10))


@pytest.mark.parametrize('stage', ['prepare', 'submit', 'wait'])
def test_async_native_cancel_stops_preparation_or_inflight_request(runtime, stage):
    from concurrent.futures import ThreadPoolExecutor
    value, _ = runtime
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    target = SimpleNamespace(input_tokens=[11, 99, 22])
    if stage == 'prepare':
        prepare = value.planner.prepare

        def blocked(*args):
            started.set()
            assert release.wait(5)
            try:
                return prepare(*args)
            finally:
                finished.set()
        value.planner.prepare = blocked
    else:
        submit = value.client.submit

        def blocked(*args):
            ticket = submit(*args)
            if stage == 'submit':
                started.set()
                assert release.wait(5)
            else:
                def wait():
                    started.set()
                    assert release.wait(5)
                    finished.set()
                    return Status()
                ticket.wait = wait
            return ticket
        value.client.submit = blocked

    async def run(pool):
        enqueued = []

        async def request():
            await plugin_entry(value).preprocess_async(
                target, executor=pool, req_ctx={}, multimodal_data={'images': [png_record()]})
            enqueued.append(target)
        task = asyncio.create_task(request())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        # 屏障保证提交线程已处理取消，随后再检查客户端状态。
        await asyncio.get_running_loop().run_in_executor(pool, lambda: None)
        if stage == 'wait':
            assert await asyncio.to_thread(finished.wait, 5)
        assert not enqueued
        if stage == 'prepare':
            assert not value.client.submitted and target.input_tokens == [11, 99, 22]
        else:
            assert value.client.ticket.cancelled
    with ThreadPoolExecutor(max_workers=1) as pool:
        asyncio.run(asyncio.wait_for(run(pool), 10))


def test_async_native_wait_releases_preparation_pool_and_preserves_metadata(runtime):
    from concurrent.futures import ThreadPoolExecutor
    value, _ = runtime
    plugin = plugin_entry(value)
    started, release = threading.Event(), threading.Event()
    submit = value.client.submit

    def blocked(*args):
        ticket = submit(*args)
        if len(value.client.submitted) == 1:
            def wait():
                started.set()
                assert release.wait(5)
                return Status()
            ticket.wait = wait
        return ticket
    value.client.submit = blocked

    async def run(pool):
        context = {'request-id': 'caller-id', 'deadline_unix_ms': '123456'}

        def target():
            return SimpleNamespace(input_tokens=[11, 99, 22])
        first = asyncio.create_task(plugin.preprocess_async(
            target(), executor=pool, req_ctx=context, multimodal_data={'images': [png_record()]}))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            await asyncio.wait_for(plugin.preprocess_async(
                target(), executor=pool, req_ctx=context, multimodal_data={'images': [png_record()]}), 5)
            assert not first.done() and len(value.client.submitted) == 2
            for header, _, _ in value.client.submitted:
                assert header['request_id'] == 'caller-id' and header['deadline_unix_ms'] == 123456
        finally:
            release.set()
            await first
    with ThreadPoolExecutor(max_workers=1) as pool:
        asyncio.run(asyncio.wait_for(run(pool), 10))


@pytest.mark.parametrize('tokens,clear', [([11, 22], False), ([11, 99, 22], True)])
def test_input_builder_preserves_options_without_running_encoder(tokens, clear):
    from ksana_llm.exceptions import KsanaEngineError
    path = Path(__file__).resolve().parents[1] / 'ksana_llm/ksana_engine.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'KsanaLLMEngine')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_build_python_input')
    for node in ast.walk(method):
        if isinstance(node, ast.arg):
            node.annotation = None
        elif isinstance(node, ast.AnnAssign):
            node.annotation = ast.Name(id='object', ctx=ast.Load())
    ast.fix_missing_locations(method)

    def input_object():
        return SimpleNamespace(sampling_config=SimpleNamespace(), input_refit_embedding=SimpleNamespace())
    namespace = dict(libtorch_serving=SimpleNamespace(KsanaPythonInput=input_object),
                     PluginTimingMetrics=SimpleNamespace, KsanaEngineError=KsanaEngineError,
                     logger=SimpleNamespace(debug=lambda *_: None))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    metrics_input = {'input_tokens': tokens, 'multimodal_data': {'images': ['image']},
                     'draft_tokens': [7], 'input_refit_embedding': {'pos': [0]}, 'clear': not clear}
    target, metrics, kwargs = namespace['_build_python_input'](
        SimpleNamespace(_enable_mm_prefix_cache=True), metrics_input, SimpleNamespace(), clear_prefix_cache=clear)
    assert target.input_tokens == tokens and target.clear is clear and target.draft_tokens == [7]
    assert target.input_refit_embedding.pos == [0]
    assert kwargs['multimodal_data'] == {'images': ['image']}
    assert kwargs['plugin_timing_metrics'] is metrics and kwargs['enable_mm_prefix_cache']


@pytest.mark.parametrize('asynchronous', [False, True])
def test_native_preprocessing_uses_fresh_input_and_preserves_source(runtime, asynchronous):
    value, _ = runtime
    old_refit = SimpleNamespace(pos=[2], embeddings=[[1.0]], embedding_bytes=[b'old'],
                                embedding_tensors=[object()], additional_tensors=[object()])
    source = SimpleNamespace(input_tokens=[11, 99, 22], input_refit_embedding=old_refit,
                             model_name='model', sampling_config=SimpleNamespace(topk=3),
                             return_cache_stat=True, clear=True, request_target={'logits': object()},
                             structured_output_regex='[0-9]+', draft_tokens=[7, 8])
    plugin = plugin_entry(value)
    kwargs = {'multimodal_data': {'images': [png_record()]}}
    if asynchronous:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            actual = asyncio.run(plugin.preprocess_async(source, executor=pool, req_ctx={}, **kwargs))
    else:
        actual = plugin.preprocess(source, **kwargs)
    assert actual is not source and actual is value.client.submitted[-1][2]
    assert source.input_tokens == [11, 99, 22] and source.input_refit_embedding is old_refit
    assert old_refit.pos == [2] and old_refit.embedding_bytes == [b'old']
    assert all(not values for values in vars(actual.input_refit_embedding).values())
    for field in ('model_name', 'sampling_config', 'return_cache_stat', 'clear',
                  'request_target', 'structured_output_regex', 'draft_tokens'):
        assert getattr(actual, field) == getattr(source, field)


@pytest.mark.parametrize('streamer', [False, True])
def test_engine_submits_fresh_encoded_input_to_serving(runtime, streamer):
    import functools
    from concurrent.futures import ThreadPoolExecutor
    value, _ = runtime
    path = Path(__file__).resolve().parents[1] / 'ksana_llm/ksana_engine.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'KsanaLLMEngine')
    method = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == 'generate')
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    source = SimpleNamespace(input_tokens=[11, 99, 22],
                             input_refit_embedding=SimpleNamespace(pos=[0], embeddings=[[1.0]]))
    metrics = SimpleNamespace()
    plugin = plugin_entry(value)
    plugin.postprocess = lambda *_: None
    submitted = []

    def serving(target, context):
        submitted.append(target)
        return Status(), SimpleNamespace(output_tokens=[[1]])

    async def submit(loop, executor, function, *args):
        return function(*args)
    engine = SimpleNamespace(_ksana_plugin=plugin, _access_log_enabled=False,
                             _build_generator_config=lambda _: SimpleNamespace(max_new_tokens=2,
                                                                               temperature=1, top_p=1, top_k=1),
                             _format_access_log_headers=lambda _: '',
                             _build_python_input=lambda *_args, **_kwargs: (
                                 source, metrics, {'multimodal_data': {'images': [png_record()]}}),
                             _call_serving_generate=serving, _call_serving_generate_streaming=serving)
    with ThreadPoolExecutor(max_workers=1) as pool:
        namespace = dict(asyncio=asyncio, time=__import__('time'), functools=functools,
                         plugin_executor=pool, submit_executor=pool, engine_wait_executor=pool,
                         _submit_with_backpressure=submit, _warn_if_wait_pool_backed_up=lambda: None,
                         PyAsyncStreamingIterator=lambda iterator, plugin, target, **kwargs: target,
                         logger=SimpleNamespace(debug=lambda *_: None))
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        status, output, actual_metrics = asyncio.run(namespace['generate'](engine, {}, streamer=streamer))
    assert status.OK() and actual_metrics is metrics
    assert submitted == [value.client.submitted[-1][2]] and submitted[0] is not source
    assert source.input_tokens == [11, 99, 22] and source.input_refit_embedding.pos == [0]
    assert len(submitted[0].input_tokens) > len(source.input_tokens)
    if streamer:
        assert output is submitted[0]
