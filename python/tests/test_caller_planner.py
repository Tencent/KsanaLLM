# Copyright 2026 Tencent Inc. All rights reserved.
"""CPU admission, source identity, ordering and lifecycle regression checks."""
import base64
import copy
import hashlib
import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import ksana_encoder
import ksana_encoder.caller as module
import msgpack
import pytest
from ksana_encoder import model as image_source
from ksana_encoder.caller import CallerPlanner, EncoderRuntime
from ksana_encoder.config import EncoderConfig
from ksana_encoder.model import EncoderError, load_model_module
from PIL import Image

load_vision_module = partial(load_model_module,
                             Path(ksana_encoder.__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41')
_processing = load_vision_module('encoder_adapter')
expand_tokens, load_raw, plan_image = _processing.expand_tokens, _processing.load_raw, _processing.plan_image


CONFIG = {'model_type': 'deepseek_v41', 'image_token_id': 99, 'text_config': {'hidden_size': 8},
          'vision_config': {'patch_size': 14, 'downsample_ratio': 2, 'max_image_tokens': 128}}


def image(index=0):
    buffer = io.BytesIO()
    Image.new('RGB', (30 + index * 13, 40 + index * 7), (index, 3, 5)).save(buffer, 'PNG')
    return {'data': buffer.getvalue()}


@pytest.fixture
def planner():
    adapter = SimpleNamespace(plan=lambda raw, digest=None: plan_image(raw, CONFIG, content_digest=digest))
    options = vars(EncoderConfig('/unused', 'unused', caller_workers=3))
    value = CallerPlanner(options, adapter)
    yield value
    if value.stop_admission():
        value.finish_close()


def prepare(value, records, config=None, digest='processor', cancelled=None):
    config = CONFIG if config is None else config
    timing = {}
    value.begin(cancelled)
    try:
        value.adapter = SimpleNamespace(plan=lambda raw, digest=None: plan_image(raw, config, content_digest=digest))
        namespace = (digest, json.dumps(config, sort_keys=True))
        result = value.prepare(records, namespace, cancelled, timing)
        return *result[:2], timing
    finally:
        value.end()


@pytest.mark.parametrize('count', [1, 2, 3, 10])
@pytest.mark.parametrize('prefix', [False, True])
def test_preserves_serial_raw_grids_tokens_and_positions(planner, count, prefix):
    records = [image(index) for index in range(count)]
    if count > 1:
        records[-1] = records[0]  # Same image has a separate absolute position.
    raw, plans, timing = prepare(planner, records)
    expected_raw = [load_raw(record) for record in records]
    expected_plans = [plan_image(data, CONFIG) for data in expected_raw]
    assert raw == expected_raw and plans == expected_plans
    input_tokens = [11] + [99, 22] * count
    assert expand_tokens(input_tokens, plans, 99, prefix_cache=prefix) == expand_tokens(
        input_tokens, expected_plans, 99, prefix_cache=prefix)
    _, positions = expand_tokens(input_tokens, plans, 99, prefix_cache=prefix)
    assert len(set(positions)) == count
    if count > 1:
        assert plans[-1] == plans[0]
    assert timing['caller_prepare_wall_ms'] >= 0
    assert 'caller_load_ms' not in timing and 'caller_plan_ms' not in timing


def test_single_inline_and_pool_reused(planner, monkeypatch):
    names = []
    original = module.load_image_bytes

    def load(*args, **kwargs):
        names.append(threading.current_thread().name)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'load_image_bytes', load)
    pool = planner.pool
    prepare(planner, [image()])
    assert names == [threading.current_thread().name]
    prepare(planner, [image(), image(1)])
    prepare(planner, [image(2), image(3)])
    assert planner.pool is pool
    assert all(name.startswith('encoder-caller') for name in names[1:])
    assert len(planner.pool._threads) <= planner.workers


def test_cancelled_request_waiting_for_admission_does_not_load(planner):
    planner.max_requests = 1
    planner.begin()
    cancelled = threading.Event()
    with ThreadPoolExecutor(1) as callers:
        task = callers.submit(prepare, planner, [image()], cancelled=cancelled)
        cancelled.set()
        with pytest.raises(EncoderError, match='Client cancelled'):
            task.result(timeout=5)
    assert planner.active == 1 and not planner.cache
    planner.end()


@pytest.mark.parametrize('values', [{'caller_workers': 0}, {'caller_max_requests': -1},
                                    {'caller_max_image_bytes': 0}, {'caller_max_raw_bytes': -1},
                                    {'caller_plan_cache_entries': -1}])
def test_invalid_limits(values):
    with pytest.raises(ValueError):
        CallerPlanner(vars(EncoderConfig('/unused', 'unused', **values)), None)


def test_full_digest_identity_eviction_and_config_namespace(planner, monkeypatch, tmp_path):
    planner.cache_entries = 2
    path = tmp_path / 'same.png'
    path.write_bytes(image()['data'])
    calls = []
    original = plan_image

    def plan(*args, **kwargs):
        calls.append(kwargs['content_digest'])
        return original(*args, **kwargs)
    monkeypatch.setattr(sys.modules[__name__], 'plan_image', plan)
    record = {'url': str(path)}
    _, first, _ = prepare(planner, [record])
    _, second, timing = prepare(planner, [record])
    assert first[0] is second[0] and timing['caller_plan_cache_hits'] == 1
    key, = planner.cache
    assert key[1] == hashlib.sha256(path.read_bytes()).digest() and len(key[1]) == 32
    with pytest.raises(FrozenInstanceError):
        first[0].tokens = 1
    # Replace contents at exactly the same path; always reload and hash the file.
    path.write_bytes(image(7)['data'])
    _, replaced, _ = prepare(planner, [record])
    assert replaced[0] != first[0]
    changed = copy.deepcopy(CONFIG)
    changed['vision_config']['downsample_ratio'] = 1
    _, replanned, _ = prepare(planner, [record], config=changed)
    assert replanned[0].tokens != replaced[0].tokens
    assert len(planner.cache) == 2
    prepare(planner, [record], digest='new-processor')
    assert len(calls) == 4 and len(planner.cache) == 2
    path.write_bytes(image()['data'])
    prepare(planner, [record])
    assert len(calls) == 5  # Original plan was evicted.


@pytest.mark.parametrize('source', ['bytes', 'base64', 'nested', 'data-url', 'file', 'http'])
def test_source_limits_before_planning(planner, source, tmp_path, monkeypatch):
    raw = image()['data']
    planner.max_image_bytes = len(raw) - 1
    encoded = base64.b64encode(raw).decode()
    path = tmp_path / 'source.png'
    path.write_bytes(raw)
    records = {'bytes': {'data': raw}, 'base64': {'data': encoded},
               'nested': {'source': {'data': encoded}},
               'data-url': {'url': 'data:image/png;base64,' + encoded},
               'file': {'url': 'file://' + str(path)}, 'http': {'url': 'https://example.test/image'}}
    helper = image_source
    read_sizes = []

    class Response(io.BytesIO):
        def read(self, size=-1):
            read_sizes.append(size)
            return super().read(size)
    monkeypatch.setattr(helper, 'urlopen', lambda *args, **kwargs: Response(raw))
    with pytest.raises(ValueError, match='caller_max_image_bytes'):
        prepare(planner, [records[source]])
    assert not planner.cache
    if source == 'http':
        assert read_sizes == [planner.max_image_bytes + 1]


def test_file_growth_is_read_and_still_bounded(planner, monkeypatch, tmp_path):
    path = tmp_path / 'growth.png'
    raw = image()['data']
    path.write_bytes(raw)
    helper = image_source
    original = helper.os.fstat

    def stat(descriptor):
        info = original(descriptor)
        return SimpleNamespace(st_mode=info.st_mode, st_size=1)
    monkeypatch.setattr(helper.os, 'fstat', stat)
    assert prepare(planner, [{'url': str(path)}])[0] == [raw]
    planner.max_image_bytes = len(raw) - 1
    with pytest.raises(ValueError, match='caller_max_image_bytes'):
        prepare(planner, [{'url': str(path)}])


def test_request_bytes_limit_and_cache_disable(planner):
    planner.cache_entries = 0
    planner.max_raw_bytes = len(image()['data'])
    with pytest.raises(EncoderError, match='caller_max_raw_bytes'):
        prepare(planner, [image(), image()])
    assert not planner.cache
    prepare(planner, [image()])


def test_failures_drain_all_started_work(planner, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    original = module.load_image_bytes

    def load(record, **kwargs):
        if record.get('blocked'):
            started.set()
            assert release.wait(5)
            returned.set()
            return original(image(), **kwargs)
        assert started.wait(5)
        return original(record, **kwargs)
    monkeypatch.setattr(module, 'load_image_bytes', load)
    with ThreadPoolExecutor(1) as caller:
        task = caller.submit(prepare, planner, [{'data': b'bad'}, {'blocked': True}])
        assert started.wait(5)
        assert not task.done() and not returned.is_set()
        release.set()
        with pytest.raises(Exception):
            task.result(timeout=5)
        assert returned.is_set()
    assert planner.active == 0


def make_runtime(tmp_path, **values):
    (tmp_path / 'config.json').write_text(json.dumps(CONFIG))
    yaml = tmp_path / 'native.yaml'
    yaml.write_text(json.dumps({'setting': {'multimodal': dict(
        encoder_service_endpoint='tcp://test', **values)}}))

    class Client:
        def __init__(self, options, embedding_store=None):
            self.submitted = []
            self.closes = 0

        def submit(self, header, raw, source, tokens):
            target = SimpleNamespace(input_tokens=list(tokens))
            self.submitted.append((msgpack.unpackb(header, raw=False), raw, target))
            status = SimpleNamespace(OK=lambda: True)
            return SimpleNamespace(wait=lambda: status, cancel=lambda _: None, input=target)

        def close(self):
            self.closes += 1
            return SimpleNamespace(OK=lambda: True)
    return EncoderRuntime(SimpleNamespace(config_file=str(yaml), model_dir=str(tmp_path),
                                          embedding_store_bytes=1 << 30, embedding_store=object()), Client)


def test_cancellation_and_concurrent_close_never_enqueue(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, caller_workers=2)
    original = module.load_image_bytes
    entered = threading.Event()
    release = threading.Event()
    cancelled = threading.Event()

    def load(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'load_image_bytes', load)
    target = SimpleNamespace(input_tokens=[99, 99])
    with ThreadPoolExecutor(3) as callers:
        task = callers.submit(runtime.submit, target, [99, 99], [image(), image(1)], cancelled=cancelled)
        assert entered.wait(5)
        cancelled.set()
        close1 = callers.submit(runtime.close)
        close2 = callers.submit(runtime.close)
        release.set()
        with pytest.raises(EncoderError):
            task.result(timeout=5)
        close1.result(timeout=5)
        close2.result(timeout=5)
    assert runtime.closed and runtime.client.closes == 1
    assert not runtime.client.submitted and target.input_tokens == [99, 99]
    with pytest.raises(EncoderError):
        runtime.submit(target, [99], [image()])
    assert not runtime.planner.cache
    assert all(not thread.is_alive() for thread in runtime.planner.pool._threads)


@pytest.mark.parametrize('workers', [1, 2])
@pytest.mark.parametrize('client_failure', [False, True])
def test_close_reclaims_encoder_resources_before_blocked_preparation(tmp_path, monkeypatch, workers, client_failure):
    """图片读取未返回时先关闭编码资源，读取结束后拒绝提交并排空线程。"""
    runtime = make_runtime(tmp_path, caller_workers=workers)
    original = module.load_image_bytes
    entered, release, reaped = threading.Event(), threading.Event(), threading.Event()
    events = []

    def load(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    def close_client():
        runtime.client.closes += 1
        events.append('client.close')
        return SimpleNamespace(OK=lambda: not client_failure, GetMessage=lambda: 'client close failed',
                               GetCode=lambda: SimpleNamespace(value=2005))

    def terminate():
        events.append('process.terminate')

    def wait(timeout=None):
        assert timeout == 30
        events.append('process.wait')
        reaped.set()

    monkeypatch.setattr(module, 'load_image_bytes', load)
    monkeypatch.setattr(runtime.client, 'close', close_client)
    runtime.process = SimpleNamespace(poll=lambda: None, terminate=terminate, wait=wait)
    target = SimpleNamespace(input_tokens=[99] * workers)
    with ThreadPoolExecutor(3) as callers:
        task = callers.submit(runtime.submit, target, target.input_tokens, [image(index) for index in range(workers)])
        try:
            assert entered.wait(5)
            close1 = callers.submit(runtime.close)
            assert reaped.wait(5)
            close2 = callers.submit(runtime.close)
            assert runtime.planner.closing and runtime.planner.active == 1
            assert runtime.process is None and not runtime.closed
            assert not close1.done() and not close2.done()
            assert events == ['client.close', 'process.terminate', 'process.wait']
            with pytest.raises(EncoderError, match='closing'):
                runtime.submit(target, target.input_tokens, [image()])
        finally:
            release.set()
        with pytest.raises(EncoderError, match='closing'):
            task.result(timeout=5)
        for closing in (close1, close2):
            if closing is close1 and client_failure:
                with pytest.raises(EncoderError, match='client close failed'):
                    closing.result(timeout=5)
            else:
                closing.result(timeout=5)
    runtime.close()
    assert runtime.closed and runtime.planner.closed and runtime.planner.active == 0
    assert runtime.client.closes == 1 and not runtime.client.submitted and not runtime.planner.cache
    assert all(not thread.is_alive() for thread in runtime.planner.pool._threads)


def test_close_does_not_overlap_admitted_native_submit(tmp_path, monkeypatch):
    """关闭标志与提交检查共用锁，已开始的 native submit 结束后才关闭客户端。"""
    runtime = make_runtime(tmp_path)
    entered, release, stopping = threading.Event(), threading.Event(), threading.Event()
    original_submit = runtime.client.submit
    original_stop = runtime.planner.stop_admission

    def submit(*args):
        entered.set()
        assert release.wait(5)
        return original_submit(*args)

    def stop_admission():
        stopping.set()
        return original_stop()

    monkeypatch.setattr(runtime.client, 'submit', submit)
    monkeypatch.setattr(runtime.planner, 'stop_admission', stop_admission)
    with ThreadPoolExecutor(2) as callers:
        task = callers.submit(runtime.submit, SimpleNamespace(), [99], [image()])
        try:
            assert entered.wait(5)
            closing = callers.submit(runtime.close)
            assert stopping.wait(5)
            assert not runtime.client.closes and not closing.done()
        finally:
            release.set()
        task.result(timeout=5)
        closing.result(timeout=5)
    assert runtime.closed and runtime.client.closes == 1 and len(runtime.client.submitted) == 1


def test_concurrent_requests_tasks_and_retained_bytes_are_bounded(planner, monkeypatch):
    planner.max_requests = 2
    entered = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    active = maximum = 0
    original = module.load_image_bytes

    def load(*args, **kwargs):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
            if active == planner.workers:
                entered.set()
        assert release.wait(5)
        try:
            return original(*args, **kwargs)
        finally:
            with lock:
                active -= 1
    monkeypatch.setattr(module, 'load_image_bytes', load)
    with ThreadPoolExecutor(8) as callers:
        tasks = [callers.submit(prepare, planner, [image(index) for index in range(10)]) for _ in range(8)]
        assert entered.wait(5)
        assert planner.active <= 2
        assert planner.pool._work_queue.qsize() <= planner.workers * planner.max_requests
        release.set()
        for task in tasks:
            raw, _, _ = task.result(timeout=5)
            assert sum(map(len, raw)) <= planner.max_raw_bytes
    assert maximum == planner.workers and planner.active == 0


def test_native_digests_keep_caller_frames_and_separate_positions(tmp_path):
    runtime = make_runtime(tmp_path)
    try:
        records = [image(), image(1), image()]
        for _ in range(2):
            target = SimpleNamespace(input_tokens=[11, 99, 22, 99, 23, 99])
            result = runtime.submit(target, target.input_tokens, records, prefix_cache=True)
            result.result()
            header, raw, _ = runtime.client.submitted[-1]
            assert [item['frame'] for item in header['images']] == [0, 1, 2]
            assert len(set(item['start'] for item in header['images'])) == 3
            assert raw[0] == raw[2]
            digests = [item['digest'] for item in header['images']]
            assert digests == [hashlib.sha256(data).digest() for data in raw] and digests[0] != digests[1]
        assert result.timing['caller_plan_cache_hits'] == 3
    finally:
        runtime.close()
