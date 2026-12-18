# Copyright 2026 Tencent Inc. All rights reserved.
"""EDP/ETP/ECP placement, group completion, and token/head layout regressions."""
import copy
import json
import os
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import FrozenInstanceError, fields
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import msgpack
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ksana_encoder  # noqa: E402
# 测试先设置源码搜索路径或导入隔离，再加载被测模块。
from ksana_encoder import worker  # noqa: E402
from ksana_encoder.config import resolve_parallelism  # noqa: E402
from ksana_encoder.model import load_model_module  # noqa: E402
from ksana_encoder.service import EncoderService  # noqa: E402

load_vision_module = partial(load_model_module,
                             Path(ksana_encoder.__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41')
UlyssesSequence = load_vision_module('vision_context').UlyssesSequence


class Socket:
    def __init__(self):
        self.sent = []

    def send_multipart(self, frames):
        self.sent.append((frames[0], msgpack.unpackb(frames[1], raw=False)))


def parts(rank, message):
    return [str(rank).encode(), SimpleNamespace(buffer=msgpack.packb(message, use_bin_type=True))]


@pytest.fixture(params=['context', 'tensor'])
def services(tmp_path, request, monkeypatch):
    (tmp_path / 'config.json').write_text(json.dumps({
        'model_type': 'deepseek_v41',
        'vision_config': {'num_attention_heads': 16, 'hidden_size': 1024, 'intermediate_size': 2816},
        'text_config': {'hidden_size': 8}, 'image_token_id': 99}))
    adapter = load_vision_module('encoder_adapter')
    monkeypatch.setattr(adapter.EncoderAdapter, 'validate_parallel',
                        lambda self, p: adapter.validate_dimensions(self.config['vision_config'], p))
    instances = []

    def create(group_size=2):
        options = {'encoder_' + request.param + '_para_size': group_size}
        value = EncoderService(tmp_path, 'not-opened', ['4', '5', '6', '7'],
                               **options)
        value.cpu.shutdown(wait=True)
        value.front, value.back = Socket(), Socket()
        instances.append(value)
        return value

    yield create
    for value in instances:
        os.close(value.wake_read)
        os.close(value.wake_write)


def ready(service, rank):
    service._backend(parts(rank, {'kind': 'ready', 'rank': rank, 'pid': 100 + rank}))


def batch(service, replica=0):
    images = [{'frame': i, 'count': 4} for i in range(2)]
    targets = [{'arena': 'arena', 'offset': i * 64, 'length': 64, 'shape': [4, 8], 'dtype': 'bf16'}
               for i in range(2)]
    request = service.scheduler.submit(b'client', {'id': 1, 'images': images, 'targets': targets}, [b'0', b'1'])
    released = []
    for i, job in enumerate(request.jobs):
        owner = SimpleNamespace(name=f'image-{i}', close=lambda i=i: released.append(('close', i)),
                                unlink=lambda i=i: released.append(('unlink', i)))
        plan = SimpleNamespace(work=i + 1, wire=dict(height=14, width=(i + 1) * 14))
        job.shape, job.dtype = (14, (i + 1) * 14, 3), 'uint8'
        service.scheduler.prepared(job.key, owner, plan)
    service.scheduler.idle = {replica}
    service._dispatch_batches()
    dispatched, = service.scheduler.inflight.values()
    return request, dispatched, released


def done(service, dispatched, rank, **overrides):
    message = dict(kind='done', batch_id=dispatched['id'], status=0, physical_done=True,
                   notifications=[], timing={})
    message.update(overrides)
    service._backend(parts(rank, message))


def test_parallel_plan_derives_replicas_and_has_no_redundant_fields():
    edp = resolve_parallelism('4,5,6,7')
    assert edp.context_size == 1 and edp.replicas == 4
    context_parallel = resolve_parallelism('4, 5,6,7', context_size=2)
    assert context_parallel.gpus == ('4', '5', '6', '7') and context_parallel.replicas == 2
    assert list(context_parallel.ranks(1)) == [2, 3] and context_parallel.leader(1) == 2
    assert [field.name for field in fields(context_parallel)] == ['gpus', 'tensor_size', 'context_size']
    assert context_parallel.group_size == 2 and context_parallel.local_rank(3) == 1
    with pytest.raises(FrozenInstanceError):
        context_parallel.context_size = 4
    load_vision_module('encoder_adapter').validate_dimensions({'num_attention_heads': 16}, context_parallel)
    with pytest.raises(ValueError, match='attention heads'):
        load_vision_module('encoder_adapter').validate_dimensions(
            {'num_attention_heads': 18}, resolve_parallelism('4,5,6,7', context_size=4))
    for size in (2, 4):
        tensor_parallel = resolve_parallelism('4,5,6,7', tensor_size=size)
        load_vision_module('encoder_adapter').validate_dimensions(
            {'num_attention_heads': 16, 'hidden_size': 1024, 'intermediate_size': 2816}, tensor_parallel)
        assert tensor_parallel.replicas == 4 // size


@pytest.mark.parametrize('count,data_size,tensor_size,context_size,replicas', [
    (8, None, 1, 2, 4), (8, 4, 1, 2, 4), (8, 8, 1, 1, 8),
    (4, 2, 2, 1, 2), (4, 2, 1, 2, 2), (4, None, 1, 1, 4),
])
def test_data_parallelism_infers_only_replicas_or_checks_the_same_plan(count, data_size, tensor_size,
                                                                       context_size, replicas):
    gpus = [str(rank) for rank in range(count)]
    inferred = resolve_parallelism(gpus, tensor_size=tensor_size, context_size=context_size)
    explicit = resolve_parallelism(gpus, data_size=data_size, tensor_size=tensor_size, context_size=context_size)
    assert explicit == inferred and explicit.replicas == replicas


@pytest.mark.parametrize('data_size', [0, -1, True, False, 2.0, 2.5, '2'])
def test_explicit_data_size_requires_a_positive_integer(data_size):
    with pytest.raises(ValueError, match='encoder_data_para_size must be a positive integer'):
        resolve_parallelism('4,5,6,7', data_size=data_size)


@pytest.mark.parametrize('count,data_size,context_size', [(8, 3, 2), (4, 2, 4), (4, 2, 1), (8, None, 3)])
def test_data_size_does_not_infer_other_dimensions_or_drop_gpus(count, data_size, context_size):
    with pytest.raises(ValueError):
        resolve_parallelism(range(count), data_size=data_size, context_size=context_size)


@pytest.mark.parametrize('shape', [dict(hidden_size=1025, intermediate_size=2816),
                                   dict(hidden_size=1024, intermediate_size=2817),
                                   dict(hidden_size=1024, intermediate_size=2820)])
def test_tensor_shape_validation_covers_shards_and_vector_width(shape):
    tensor_parallel = resolve_parallelism('4,5', tensor_size=2)
    with pytest.raises(ValueError, match='hidden/MLP'):
        load_vision_module('encoder_adapter').validate_dimensions(
            dict(num_attention_heads=16, **shape), tensor_parallel)


def test_first_version_does_not_combine_tp_and_cp():
    with pytest.raises(ValueError, match='cannot be combined'):
        load_vision_module('encoder_adapter').validate_dimensions(
            {'num_attention_heads': 16}, resolve_parallelism('4,5,6,7', tensor_size=2, context_size=2))


@pytest.mark.parametrize('size', [None, 0, -1, True, False, 2.0, '2'])
@pytest.mark.parametrize('dimension', ['tensor_size', 'context_size'])
def test_parallel_sizes_require_positive_integers(size, dimension):
    with pytest.raises(ValueError, match='positive integer'):
        resolve_parallelism('4,5', **{dimension: size})


@pytest.mark.parametrize('gpus,size', [(None, 1), ('', 1), ([], 1), ('4,,5', 1), ('4, 4', 1), ('4,5,6', 2)])
def test_parallel_plan_rejects_invalid_placement(gpus, size):
    with pytest.raises(ValueError):
        resolve_parallelism(gpus, context_size=size)


def test_all_members_ready_before_replica_idle_and_only_leaders_register(services):
    service = services()
    service._operation(b'client', 'ready', [{'id': 'arena'}])
    ready(service, 0)
    ready(service, 2)
    service._dispatch_operations()
    assert not service.back.sent and not service.scheduler.idle
    ready(service, 3)
    service._dispatch_operations()
    assert service.scheduler.idle == {1}
    assert [rank for rank, _ in service.back.sent] == [b'2']
    ready(service, 1)
    service._dispatch_operations()
    assert service.scheduler.idle == {0, 1}
    assert [rank for rank, _ in service.back.sent] == [b'2', b'0']
    operation, = service.operations
    service.sessions[b'client'] = dict(client_id='client', ready=set(), ready_reply=None)
    for rank in (2, 0):
        service._backend(parts(rank, dict(kind='adapter_ready', status=0, op=operation)))
    assert service.front.sent[-1][1]['kind'] == 'ready' and not service.operations
    # Retirement has the same leader-only fanout.
    service.back.sent.clear()
    service._operation(b'client', 'bye', [{'id': 'arena'}])
    service._dispatch_operations()
    assert {rank for rank, _ in service.back.sent} == {b'0', b'2'}
    assert all(message['kind'] == 'retire' for _, message in service.back.sent)
    with pytest.raises(RuntimeError, match='READY'):
        ready(service, 0)


@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
def test_same_batch_all_members_and_owner_lives_until_last_done(services, order):
    service = services()
    request, dispatched, released = batch(service)
    assert [rank for rank, _ in service.back.sent] == [b'0', b'1']
    assert service.back.sent[0][1] == service.back.sent[1][1]
    assert [item['shm'] for item in service.back.sent[0][1]['items']] == ['image-0', 'image-1']
    notification = dict(arena='arena', users=[1], peer='leader', token='write')
    for position, rank in enumerate(order):
        done(service, dispatched, rank, notifications=[notification] if rank == 0 else [])
        if position == 0:
            assert not released and not service.scheduler.idle
            assert request.remaining == 2 and dispatched['id'] in service.scheduler.inflight
    assert released == [('close', 0), ('unlink', 0), ('close', 1), ('unlink', 1)]
    assert service.scheduler.idle == {0} and not service.scheduler.inflight
    assert list(request.notifications.values()) == [notification] and request.status == 0


def test_inflight_cancel_cannot_skip_collectives_or_release_input(services):
    service = services()
    request, dispatched, released = batch(service, replica=1)
    assert [rank for rank, _ in service.back.sent] == [b'2', b'3']
    service.scheduler.cancel(request.key)
    assert not released and request.status == 2004
    done(service, dispatched, 2)
    assert not released
    done(service, dispatched, 3)
    assert len(released) == 4 and request.remaining == 0 and service.scheduler.idle == {1}


@pytest.mark.parametrize('rank,overrides', [
    (4, {}), (-1, {}), (2, {}), (0, {'physical_done': False}), (0, {'kind': 'unexpected'}),
    (1, {'notifications': [{'arena': 'arena'}]}), (1, {'status': 2000, 'error': 'follower failed'}),
])
def test_invalid_done_fails_without_releasing_any_owner(services, rank, overrides):
    service = services()
    _, dispatched, released = batch(service)
    with pytest.raises(RuntimeError):
        done(service, dispatched, rank, **overrides)
    assert not released and dispatched['id'] in service.scheduler.inflight


def test_duplicate_done_and_late_follower_error_cannot_finish_leader_success(services):
    service = services()
    _, dispatched, released = batch(service)
    done(service, dispatched, 0)
    with pytest.raises(RuntimeError, match='duplicate'):
        done(service, dispatched, 0)
    with pytest.raises(RuntimeError, match='follower failed'):
        done(service, dispatched, 1, status=2000, error='follower failed')
    assert not released and not service.scheduler.completed


def test_default_edp_preserves_request_error_instead_of_failing_service(services):
    service = services(group_size=1)
    request, dispatched, released = batch(service)
    done(service, dispatched, 0, status=2000, error='one bad image', writer_fenced=True)
    assert request.status == 2000 and request.error == 'one bad image'
    assert request.writer_fenced and len(released) == 4 and not service.failed


@pytest.mark.parametrize('size,rows', [(2, 1), (2, 5), (4, 1), (4, 13)])
def test_ulysses_real_token_head_identity_inverse_and_tail(monkeypatch, size, rows):
    import torch
    import torch.distributed as dist
    barrier = threading.Barrier(size, timeout=10)
    local = threading.local()
    values = {}

    def collective(output, value, *, gather=False):
        key = local.call
        values[key, local.rank] = value.clone()
        barrier.wait()
        received = [values[key, source] if gather else values[key, source][local.rank]
                    for source in range(size)]
        output.copy_(torch.cat(received) if gather else torch.stack(received))
        local.call += 1
        barrier.wait()

    monkeypatch.setattr(dist, 'all_to_all_single', collective)
    monkeypatch.setattr(dist, 'all_gather_into_tensor', lambda output, value: collective(output, value, gather=True))
    monkeypatch.setattr(torch.cuda.nvtx, 'range', lambda *_: nullcontext())
    global_qkv = [torch.arange(rows * 16 * 4).reshape(rows, 16, 4) + index * 100000 for index in range(3)]
    positions = torch.arange(rows * 2).reshape(rows, 2)

    def rank_work(rank):
        local.rank, local.call = rank, 0
        sequence = UlyssesSequence(rows, rank, size)
        local_qkv = [sequence.shard(value) for value in global_qkv]
        # RoPE positions use exactly the same global rows as the features.
        local_positions = sequence.shard(positions)
        start = rank * sequence.local_rows
        real = max(0, min(sequence.local_rows, rows - start))
        assert torch.equal(local_positions[:real], positions[start:start + real])
        assert not local_positions[real:].count_nonzero()
        attention_qkv = sequence.to_attention(*local_qkv)
        head_slice = slice(rank * (16 // size), (rank + 1) * (16 // size))
        for actual, expected in zip(attention_qkv, global_qkv):
            assert torch.equal(actual, expected[:, head_slice])
            assert actual.shape[0] == rows  # No padded row may reach FA3.
        output = sequence.from_attention(sum(attention_qkv))
        assert torch.equal(output, sequence.shard(sum(global_qkv)))
        assert torch.equal(sequence.gather(output), sum(global_qkv))

    with ThreadPoolExecutor(max_workers=size) as pool:
        list(pool.map(rank_work, range(size)))


def test_follower_finishes_stream_without_writer_or_span_assembly(monkeypatch):
    import torch
    events = []
    stream = SimpleNamespace(synchronize=lambda: events.append('synchronized'))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: stream)
    monkeypatch.setattr(torch.cuda, 'Event', lambda **_: SimpleNamespace(record=lambda _: None))
    monkeypatch.setattr(torch.cuda.nvtx, 'range', lambda *_: nullcontext())
    backend = SimpleNamespace(tensor_size=1, context_size=2, encode=lambda *_: events.append('gathered') or [])
    assert worker.encode(backend, [], None, 'batch') == ([], {})
    assert events == ['gathered', 'synchronized']


@pytest.mark.parametrize('sizes', [(1, 2), (2, 1)])
def test_parallel_failure_exits_before_cuda_fence(monkeypatch, sizes):
    import torch
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: None)
    monkeypatch.setattr(torch.cuda, 'Event', lambda **_: SimpleNamespace(record=lambda _: None))
    monkeypatch.setattr(torch.cuda.nvtx, 'range', lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: pytest.fail('collective failure must not synchronize'))

    def fail(*_):
        raise RuntimeError('peer disappeared')

    def fatal(code):
        raise SystemExit(code)

    monkeypatch.setattr(worker.os, '_exit', fatal)
    with pytest.raises(SystemExit) as error:
        worker.encode(SimpleNamespace(tensor_size=sizes[0], context_size=sizes[1], encode=fail),
                      [], None, 'batch', group_size=sizes[0] * sizes[1])
    assert error.value.code == 70


@pytest.mark.parametrize('sizes', [(1, 2), (2, 1)])
def test_parallel_actor_error_exits_without_backend_or_collective_cleanup(tmp_path, sizes):
    # Keep real os._exit: raising SystemExit would run finally and model a different lifecycle.
    marker = tmp_path / 'actor-events'
    code = textwrap.dedent('''
        import ctypes
        import os
        from pathlib import Path
        import sys
        from types import SimpleNamespace
        import torch
        import torch.distributed as dist
        import zmq
        from ksana_encoder import worker
        from functools import partial
        from ksana_encoder.model import load_model_module
        import ksana_encoder
        load_vision_module = partial(load_model_module,
                                    Path(ksana_encoder.__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41')
        vision_backend = load_vision_module('vision_backend')
        marker = Path(sys.argv[1])
        tensor_size, context_size = sys.argv[2:4]
        def record(event):
            with marker.open('a') as file:
                file.write(event + '\\n')
        class Socket:
            def setsockopt(self, *_): pass
            def connect(self, *_): pass
            def send(self, *_): record('ready')
            def recv(self): raise RuntimeError('peer disconnected')
            def close(self): record('socket.close')
        class Backend:
            def __init__(self, *_a, **_k): record('model')
            def close(self): record('backend.close')
        ctypes.CDLL = lambda *_a, **_k: SimpleNamespace(prctl=lambda *_: 0)
        torch.set_num_threads = lambda *_: None
        torch.cuda.set_device = lambda rank: record('device:' + str(rank))
        dist.init_process_group = lambda *_a, **_k: record('init')
        dist.destroy_process_group = lambda: record('destroy')
        zmq.Context = lambda: SimpleNamespace(socket=lambda *_: Socket(), term=lambda: record('term'))
        worker.load_adapter = lambda *_: SimpleNamespace(create_backend=lambda **kw: Backend())
        def forbidden_writer():
            record('writer')
            raise AssertionError('follower must not create Writer')
        worker.OutputWriters = forbidden_writer
        sys.argv = ['worker', '--model', 'unused', '--endpoint', 'unused', '--rank', '1',
                    '--parent-pid', str(os.getppid()), '--local-rank', '1', '--context-size', context_size,
                    '--tensor-size', tensor_size,
                    '--init-method', 'file:///not-opened']
        worker.main()
    ''')
    result = subprocess.run([sys.executable, '-c', code, str(marker), *(str(size) for size in sizes)],
                            capture_output=True, text=True,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES='',
                                     PYTHONPATH=str(Path(__file__).resolve().parents[1])), timeout=30)
    assert result.returncode == 70, result.stderr
    assert marker.read_text().splitlines() == ['device:1', 'init', 'model', 'ready']
    assert 'peer disconnected' in result.stderr


@pytest.mark.parametrize('size', [2, 4])
def test_tensor_shards_preserve_qkv_gate_up_segments_and_one_row_bias(size):
    import torch
    from torch import nn
    shard_vision = load_vision_module('vision_parallel').shard_vision
    torch.manual_seed(31)
    block = SimpleNamespace(attn=SimpleNamespace(wqkv=nn.Linear(16, 48), wo=nn.Linear(16, 16)),
                            mlp=SimpleNamespace(w1=nn.Linear(16, 64), w2=nn.Linear(32, 16)))
    for rank in range(size):
        local = copy.deepcopy(block)
        patch = nn.Linear(2, 16)
        norm = nn.LayerNorm(16)
        model = SimpleNamespace(vision=SimpleNamespace(blocks=[local], patch_embed=patch, norm=norm))
        shard_vision(model, rank, size)
        assert model.vision.patch_embed is patch and model.vision.norm is norm
        for actual, original, segments in ((local.attn.wqkv, block.attn.wqkv, 3), (local.mlp.w1, block.mlp.w1, 2)):
            width = original.out_features // segments // size
            indices = torch.cat([torch.arange(segment * original.out_features // segments + rank * width,
                                              segment * original.out_features // segments + (rank + 1) * width)
                                 for segment in range(segments)])
            assert torch.equal(actual.weight, original.weight[indices])
            assert torch.equal(actual.bias, original.bias[indices])
            assert actual.out_features == original.out_features // size
            assert actual.in_features == original.in_features
            assert actual.weight.is_contiguous() and not actual.weight.requires_grad and not actual.bias.requires_grad
        for actual, original in ((local.attn.wo, block.attn.wo), (local.mlp.w2, block.mlp.w2)):
            width = original.in_features // size
            assert torch.equal(actual.weight, original.weight[:, rank * width:(rank + 1) * width])
            assert actual.in_features == width and actual.out_features == original.out_features
            assert actual.weight.is_contiguous() and not actual.weight.requires_grad
            if rank:
                assert actual.bias is None
            else:
                assert torch.equal(actual.bias, original.bias) and not actual.bias.requires_grad


@pytest.mark.parametrize('size', [2, 4])
def test_row_projection_reduces_fp32_partials_with_bias_once_before_bf16(monkeypatch, size):
    import torch
    from torch import nn
    backend_type = load_vision_module('vision_backend').VisionBackend
    shard_vision = load_vision_module('vision_parallel').shard_vision
    torch.manual_seed(43)
    block = SimpleNamespace(attn=SimpleNamespace(wqkv=nn.Linear(16, 48, dtype=torch.bfloat16),
                                                 wo=nn.Linear(16, 16, dtype=torch.bfloat16)),
                            mlp=SimpleNamespace(w1=nn.Linear(16, 64, dtype=torch.bfloat16),
                                                w2=nn.Linear(32, 16, dtype=torch.bfloat16)))
    # An early BF16 cast loses the +15 between these large opposite partials.
    with torch.no_grad():
        for linear in (block.attn.wo, block.mlp.w2):
            linear.weight[0].zero_()
            linear.weight[0, 0], linear.weight[0, 1] = 9984, 15
            linear.weight[0, linear.in_features // size] = -9984
            linear.bias.fill_(0.75)
    inputs = [torch.ones((3, 16), dtype=torch.bfloat16), torch.ones((3, 32), dtype=torch.bfloat16)]
    expected = [nn.functional.linear(hidden.float(), linear.weight.float(), linear.bias.float()).to(hidden.dtype)
                for hidden, linear in zip(inputs, (block.attn.wo, block.mlp.w2))]
    assert all(torch.all(value[:, 0] == 15.75) for value in expected)
    barrier, thread = threading.Barrier(size, timeout=10), threading.local()
    partials = {}

    def reduce(output):
        assert output.dtype == torch.float32
        key = thread.call
        partials[key, thread.rank] = output.clone()
        barrier.wait()
        output.copy_(sum(partials[key, rank] for rank in range(size)))
        thread.call += 1
        barrier.wait()

    monkeypatch.setattr(torch.distributed, 'all_reduce', reduce)

    def rank_work(rank):
        thread.rank, thread.call = rank, 0
        local = copy.deepcopy(block)
        shard_vision(SimpleNamespace(vision=SimpleNamespace(blocks=[local])), rank, size)
        actor = backend_type.__new__(backend_type)
        actor.tensor_size = size
        actor._kernels = SimpleNamespace(linear_fp32=lambda hidden, weight: hidden.float() @ weight.float().T)
        for hidden, linear, reference in zip(inputs, (local.attn.wo, local.mlp.w2), expected):
            part = hidden[:, rank * linear.in_features:(rank + 1) * linear.in_features].contiguous()
            output = actor._row_projection(linear, part)
            assert output.dtype == torch.bfloat16 and torch.equal(output, reference)
        assert thread.call == 2  # WO and W2 each perform one collective.

    with ThreadPoolExecutor(max_workers=size) as pool:
        list(pool.map(rank_work, range(size)))


@pytest.mark.parametrize('tensor_size,context_size', [(1, 1), (1, 2), (2, 1)])
def test_actor_default_no_collective_and_normal_parallel_shutdown(monkeypatch, tensor_size, context_size):
    import ctypes

    import torch
    import torch.distributed as dist
    import zmq
    load_vision_module('vision_backend')
    events = []
    local_rank = tensor_size * context_size - 1
    message = msgpack.packb({'kind': 'stop'}, use_bin_type=True)
    socket = SimpleNamespace(setsockopt=lambda *_: None, connect=lambda *_: None, send=lambda *_: None,
                             recv=lambda: message, close=lambda: events.append('socket'))
    monkeypatch.setattr(ctypes, 'CDLL', lambda *_a, **_k: SimpleNamespace(prctl=lambda *_: 0))
    monkeypatch.setattr(torch, 'set_num_threads', lambda *_: None)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda rank: events.append(('device', rank)))
    monkeypatch.setattr(dist, 'init_process_group', lambda *_a, **_k: events.append('init'))
    monkeypatch.setattr(dist, 'destroy_process_group', lambda: events.append('destroy'))
    monkeypatch.setattr(zmq, 'Context', lambda: SimpleNamespace(socket=lambda *_: socket,
                                                                term=lambda: events.append('term')))

    def backend(_model, **kwargs):
        events.append(('model', kwargs))
        return SimpleNamespace(close=lambda: events.append('backend'))

    def writers():
        assert local_rank == 0, 'follower must not create Writer'
        events.append('writer')
        return SimpleNamespace(close=lambda: events.append('writer.close'))

    monkeypatch.setattr(worker, 'load_adapter',
                        lambda *_: SimpleNamespace(create_backend=lambda **kw: backend('unused', **kw)))
    monkeypatch.setattr(worker, 'OutputWriters', writers)
    monkeypatch.setattr(sys, 'argv', ['worker', '--model', 'unused', '--endpoint', 'unused', '--rank', str(local_rank),
                                      '--parent-pid', str(os.getppid()), '--local-rank', str(local_rank),
                                      '--tensor-size', str(tensor_size),
                                      '--context-size', str(context_size), '--init-method', 'file:///not-opened'])
    worker.main()
    model_event = ('model', dict(local_rank=local_rank, tensor_size=tensor_size, context_size=context_size))
    if tensor_size * context_size == 1:
        assert events == [model_event, 'writer', 'writer.close', 'backend', 'socket', 'term']
    else:
        assert events == [('device', 1), 'init', model_event, 'backend', 'destroy', 'socket', 'term']
