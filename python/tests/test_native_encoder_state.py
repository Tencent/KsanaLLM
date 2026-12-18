# Copyright 2026 Tencent Inc. All rights reserved.
#
# ==============================================================================
"""CPU scheduling mechanism checks; no sockets/services/GPU or fake performance."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# 测试先设置源码搜索路径或导入隔离，再加载被测模块。
from ksana_encoder.scheduler import Scheduler  # noqa: E402


def submit(state, number, count=1):
    header = {'id': number, 'images': [{'frame': index, 'count': 4} for index in range(count)],
              'targets': [{'arena': 'arena', 'offset': index * 64, 'length': 64,
                           'shape': [4, 8], 'dtype': 'bf16'} for index in range(count)]}
    return state.submit(b'client', header, [b'compressed'] * count)


def ready(state, request, patches=1):
    for job in request.jobs:
        state.prepared(job.key, plan=SimpleNamespace(work=patches))


def test_more_than_64_requests_have_no_artificial_admission_limit():
    state = Scheduler(2)
    requests = [submit(state, number) for number in range(129)]
    assert len(state.requests) == 129
    for request in requests:
        ready(state, request)
    state.idle.update((0, 1))
    batches = state.batches()
    assert len(batches) == 2 and all(len(batch['jobs']) == 8 for batch in batches)
    assert len(state.ready) == 113


def test_immediate_drain_and_singleton_larger_than_batch_patch_budget():
    state = Scheduler(1, max_batch_images=8, max_batch_patches=2)
    state.idle.add(0)
    request = submit(state, 1)
    ready(state, request, patches=5)
    batch, = state.batches()
    assert len(batch['jobs']) == 1 and batch['patch_count'] == 5
    assert not state.ready


def test_cancel_waits_for_cpu_callback_and_then_physical_gpu_done():
    released = []
    state = Scheduler(1, max_batch_images=1, release=lambda job: released.append(job.key))
    request = submit(state, 1, count=2)
    state.idle.add(0)
    state.prepared(request.jobs[0].key, plan=SimpleNamespace(work=1))
    batch, = state.batches()
    state.cancel(request.key, 'consumer_closed')
    assert not state.completed
    state.prepared(request.jobs[1].key, plan=SimpleNamespace(work=1))
    assert not state.completed and len(released) == 1
    state.batch_done(batch['id'], 0)
    result, = state.completed
    assert result.status == 2004 and len(released) == 2


def test_bad_image_only_cancels_its_logical_request():
    state = Scheduler(1)
    bad, good = submit(state, 1, 2), submit(state, 2)
    state.prepared(bad.jobs[0].key, error=ValueError('broken image'))
    state.prepared(bad.jobs[1].key, plan=SimpleNamespace(work=1))
    ready(state, good)
    assert state.completed[0].key == bad.key and state.completed[0].status == 2000
    state.idle.add(0)
    batch, = state.batches()
    assert batch['jobs'] == good.jobs
    state.batch_done(batch['id'], 0)
    assert state.completed[-1].status == 0


def test_one_write_notification_is_kept_for_every_covered_request():
    state = Scheduler(1)
    first, second = submit(state, 1), submit(state, 2)
    ready(state, first)
    ready(state, second)
    state.idle.add(0)
    batch, = state.batches()
    notification = {'arena': 'arena', 'peer': 'E0', 'token': 'unique', 'users': [1, 2]}
    state.batch_done(batch['id'], 0, notifications=[notification])
    assert len(state.completed) == 2
    assert all(list(result.notifications.values()) == [notification] for result in state.completed)


def test_multi_image_request_splits_across_budget_without_partial_done():
    state = Scheduler(1, max_batch_images=1, max_batch_patches=2)
    request = submit(state, 1, 3)
    ready(state, request)
    state.idle.add(0)
    for index in range(3):
        batch, = state.batches()
        state.batch_done(batch['id'], 0)
        assert bool(state.completed) == (index == 2)


def test_reaping_local_actors_does_not_prove_a_remote_write_fence():
    state = Scheduler(1)
    request = submit(state, 1, 2)
    ready(state, request)
    state.idle.add(0)
    state.batches()
    state.fail_after_reap('E reaped after unconfirmed RMA')
    result, = state.completed
    assert result.status == 2005 and not result.writer_fenced and not result.notifications
    assert not state.requests and not state.jobs and not state.inflight


def test_multi_image_batch_timing_is_deduplicated_and_preserved_on_error():
    state = Scheduler(1, max_batch_images=2)
    request = submit(state, 1, 3)
    ready(state, request)
    state.idle.add(0)
    first, = state.batches()
    state.batch_done(first['id'], 0, timing={'vit_ms': 2.0})
    second, = state.batches()
    state.batch_done(second['id'], 0, status=3004, error='deadline', timing={'actor_wall_ms': 1.0})
    result, = state.completed
    assert result.status == 3004
    assert len(result.batch_timings) == 2
    assert result.batch_timings[first['id']]['image_count'] == 2
    assert result.batch_timings[second['id']]['timing'] == {'actor_wall_ms': 1.0}


def prepare_counts(state, request, counts):
    for job, patches in zip(request.jobs, counts):
        state.prepared(job.key, plan=SimpleNamespace(work=patches))


def work(batch):
    # Compare independently reported linear and quadratic work, not GPU time.
    values = [job.plan.work for job in batch['jobs']]
    return sum(values), sum(value * value for value in values)


@pytest.mark.parametrize('count', [1, 2, 3, 10])
@pytest.mark.parametrize('ranks', [1, 2, 3])
def test_equal_images_use_idle_capacity_and_finish_exactly_once(count, ranks):
    released = []
    state = Scheduler(ranks, release=lambda job: released.append(job.key))
    request = submit(state, 1, count)
    ready(state, request, patches=100)
    state.idle.update(range(ranks))
    batches = state.batches()
    assert len(batches) == min(count, ranks)
    sizes = [len(batch['jobs']) for batch in batches]
    assert max(sizes) - min(sizes) <= 1
    assert all([job.index for job in batch['jobs']] == sorted(job.index for job in batch['jobs'])
               for batch in batches)
    for batch in reversed(batches):
        state.batch_done(batch['id'], batch['rank'])
    while state.ready:
        for batch in state.batches():
            state.batch_done(batch['id'], batch['rank'])
    assert list(state.completed) == [request]
    assert len(released) == len(set(released)) == count


@pytest.mark.parametrize('counts', [[100, 100, 1000, 1000], [1000, 100, 1000, 100]])
def test_skewed_images_balance_linear_and_attention_work(counts):
    state = Scheduler(2)
    request = submit(state, 1, len(counts))
    prepare_counts(state, request, counts)
    state.idle.update((0, 1))
    batches = state.batches()
    assert [work(batch) for batch in batches] == [(1100, 1010000)] * 2
    assert batches[0]['jobs'][0] is request.jobs[0]


def test_cross_request_balance_keeps_shared_batch_timing_and_cpu_accounting():
    state = Scheduler(2)
    first, second = submit(state, 1, 2), submit(state, 2, 2)
    prepare_counts(state, first, [100, 100])
    prepare_counts(state, second, [1000, 1000])
    for job in first.jobs + second.jobs:
        job.cpu_start_ns = job.prep_ready_ns - 1000000
        job.cpu_prep_ms = 0.5
    state.idle.update((0, 1))
    batches = state.batches()
    assert [work(batch)[0] for batch in batches] == [1100, 1100]
    for batch in batches:
        state.batch_done(batch['id'], batch['rank'], timing={'vit_ms': 1.0})
    for request in state.completed:
        assert set(request.batch_timings) == {batch['id'] for batch in batches}
        assert sum(job.cpu_prep_ms for job in request.jobs) == 1.0
        assert all(job.cpu_start_ns and job.ready_queue_wait_ms >= 0 for job in request.jobs)


def test_partial_cache_miss_holes_keep_original_output_targets():
    state = Scheduler(2)
    header = {'id': 1, 'images': [{'frame': i, 'count': 4} for i in range(4)],
              'targets': [{'arena': 'arena', 'offset': original * 64, 'length': 64,
                           'shape': [4, 8], 'dtype': 'bf16'} for original in [0, 2, 7, 9]]}
    request = state.submit(b'client', header, [b'compressed'] * 4)
    prepare_counts(state, request, [100, 100, 1000, 1000])
    state.idle.update((0, 1))
    batches = state.batches()
    dispatched = [job for batch in batches for job in batch['jobs']]
    assert sorted(job.target['offset'] for job in dispatched) == [0, 128, 448, 576]
    assert {job.key for job in dispatched} == {job.key for job in request.jobs}
    assert [work(batch)[0] for batch in batches] == [1100, 1100]


def test_busy_replica_is_untouched_and_completion_restores_capacity():
    state = Scheduler(3, max_batch_images=2)
    busy_request = submit(state, 1)
    ready(state, busy_request)
    state.idle.add(1)
    busy, = state.batches()
    request = submit(state, 2, 4)
    prepare_counts(state, request, [100, 100, 1000, 1000])
    state.idle.update((0, 2))
    batches = state.batches()
    assert {batch['rank'] for batch in batches} == {0, 2}
    assert state.inflight[busy['id']] is busy
    state.batch_done(busy['id'], 1)
    assert state.idle == {1}
    next_request = submit(state, 3)
    ready(state, next_request)
    next_batch, = state.batches()
    assert next_batch['rank'] == 1


@pytest.mark.parametrize('image_cap,patch_cap', [(1, 1200), (2, 1200), (8, 100), (3, 1500)])
def test_batch_caps_and_oversized_singletons_drain_without_loss(image_cap, patch_cap):
    state = Scheduler(2, max_batch_images=image_cap, max_batch_patches=patch_cap)
    request = submit(state, 1, 10)
    prepare_counts(state, request, [100, 100, 1000, 1000, 2000, 3, 40, 400, 1, 2])
    state.idle.update((0, 1))
    dispatched = []
    while state.ready:
        batches = state.batches()
        assert batches
        for batch in batches:
            assert len(batch['jobs']) <= image_cap
            assert batch['patch_count'] <= patch_cap or len(batch['jobs']) == 1
            assert batch['patch_count'] == work(batch)[0]
            dispatched.extend(job.key for job in batch['jobs'])
            state.batch_done(batch['id'], batch['rank'])
    assert len(dispatched) == len(set(dispatched)) == 10
    assert list(state.completed) == [request]


@pytest.mark.parametrize('deadline', [False, True])
def test_cancel_or_expire_skipped_ready_jobs_and_wait_for_physical_done(deadline):
    released = []
    state = Scheduler(2, max_batch_images=1, release=lambda job: released.append(job.key))
    request = submit(state, 1, 4)
    prepare_counts(state, request, [100, 100, 1000, 1000])
    state.idle.update((0, 1))
    batches = state.batches()
    assert len(state.ready) == 2
    if deadline:
        request.header['deadline_unix_ms'] = 100
        state.expire(now_ms=100)
    else:
        state.cancel(request.key)
    assert not state.ready and not state.completed and len(released) == 2
    for batch in batches:
        state.batch_done(batch['id'], batch['rank'])
    assert request.status == (3004 if deadline else 2004)
    assert list(state.completed) == [request]
    assert len(released) == len(set(released)) == 4
    assert all(job.ready_queue_wait_ms >= 0 for job in request.jobs)


def test_bounded_window_cannot_jump_to_a_huge_tail_image():
    state = Scheduler(2, max_batch_images=2)
    request = submit(state, 1, 100)
    prepare_counts(state, request, [1] * 99 + [100000])
    state.idle.update((0, 1))
    batches = state.batches()
    assert {job.index for batch in batches for job in batch['jobs']} == {0, 1, 2, 3}
    assert len(state.ready) == 96


def test_fifo_age_bounds_wait_under_continuous_larger_arrivals():
    state = Scheduler(2, max_batch_images=2, max_batch_patches=1000)
    old = submit(state, 1, 7)
    prepare_counts(state, old, [1100, 100, 100, 100, 100, 100, 1])
    state.idle.update((0, 1))
    seen = {}
    for round_number in range(1, 8):
        new = submit(state, 10 + round_number, 4)
        ready(state, new, patches=1000)
        batches = state.batches()
        for batch in batches:
            for job in batch['jobs']:
                if job.request == old.key:
                    seen[job.index] = round_number
            state.batch_done(batch['id'], batch['rank'])
    assert set(seen) == set(range(7))
    assert all(round_number <= index + 1 for index, round_number in seen.items())
    assert seen[0] == 1  # The oversized oldest image cannot be displaced.
    assert old.status == 0 and old.remaining == 0


def test_cancel_large_backlog_leaves_other_requests_in_ready_order():
    state = Scheduler(2, max_batch_images=2)
    first, cancelled, last = submit(state, 1, 2), submit(state, 2, 1000), submit(state, 3, 2)
    for request in [first, cancelled, last]:
        ready(state, request)
    state.cancel(cancelled.key)
    state.idle.update((0, 1))
    batches = state.batches()
    assert {job.request for batch in batches for job in batch['jobs']} == {first.key, last.key}
    assert not state.ready and state.completed[0] is cancelled


def test_preparation_completion_order_controls_age_and_cancelled_cpu_owner_is_released():
    released = []
    state = Scheduler(2, max_batch_images=1, release=lambda job: released.append(job.key))
    request = submit(state, 1, 3)
    # CPU workers can finish out of image order. No CPU job is dispatched early.
    state.prepared(request.jobs[2].key, plan=SimpleNamespace(work=2000))
    state.prepared(request.jobs[0].key, plan=SimpleNamespace(work=1))
    assert state.batches() == []  # Actors have not announced READY.
    state.idle.update((0, 1))
    batches = state.batches()
    assert batches[0]['jobs'] == [request.jobs[2]]
    assert {job.index for batch in batches for job in batch['jobs']} == {0, 2}
    state.cancel(request.key)
    for batch in batches:
        state.batch_done(batch['id'], batch['rank'])
    assert not state.completed and len(released) == 2
    state.prepared(request.jobs[1].key, plan=SimpleNamespace(work=100))
    assert list(state.completed) == [request]
    assert len(released) == len(set(released)) == 3
    assert state.batches() == []


def test_deferred_oversized_image_gets_next_fifo_slot_despite_new_small_images():
    state = Scheduler(2, max_batch_patches=5)
    request = submit(state, 1, 4)
    prepare_counts(state, request, [1, 10, 20, 1])
    state.idle.update((0, 1))
    first = state.batches()
    deferred = [job for job in request.jobs if job.phase == 'ready']
    assert len(deferred) == 1 and deferred[0].plan.work == 10
    for batch in first:
        state.batch_done(batch['id'], batch['rank'])
    incoming = submit(state, 2, 100)
    ready(state, incoming)
    second = state.batches()
    assert second[0]['jobs'] == deferred
    assert second[0]['patch_count'] == 10
