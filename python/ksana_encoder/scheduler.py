# Copyright 2026 Tencent Inc. All rights reserved.
"""Pure scheduling state for one Encoder service. No sockets, Torch or quotas."""
from __future__ import annotations

import math
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from .status import (RET_ENCODER_UNAVAILABLE, RET_INVALID_ARGUMENT, RET_REQUEST_TERMINATED, RET_REQUEST_TIMEOUT,
                     RET_SUCCESS)


@dataclass
class ImageJob:
    key: str
    request: tuple
    index: int
    image: dict
    target: dict
    raw: bytes | None
    phase: str = 'preparing'
    owner: object = None
    plan: object = None
    prep_ready_ns: int = 0
    cpu_prep_ms: float = 0.0
    cpu_start_ns: int = 0
    ready_queue_wait_ms: float = 0.0
    future: object = None
    shape: tuple = ()
    dtype: str = 'uint8'


@dataclass
class Request:
    key: tuple
    header: dict
    jobs: list
    enqueue_ns: int
    remaining: int
    status: int = 0
    error: str = ''
    notifications: dict = field(default_factory=dict)
    batch_timings: dict = field(default_factory=dict)
    writer_fenced: bool = False


class Scheduler:
    """I/O thread owns mutations. CPU callbacks publish events to that thread.

    Balance a FIFO window of idle replicas * max_batch_images using estimated
    image work. Always dispatch its oldest image, then place larger work on
    the least-loaded feasible replica, preserving ready order within batches.
    An image with k older ready images waits at most k+1 successful dispatch
    calls, even under continuous arrivals. Wall time still requires a replica
    to complete; preparing images have not entered this FIFO yet.
    """

    def __init__(self, ranks, max_batch_images=8, max_batch_patches=32768, release=None):
        if min(ranks, max_batch_images, max_batch_patches) <= 0:
            raise ValueError('Encoder replica and batch sizes must be positive')
        self.max_batch_images, self.max_batch_patches = max_batch_images, max_batch_patches
        self.requests, self.jobs, self.inflight = {}, {}, {}
        # Ordered keys give FIFO traversal and O(1) cancellation/removal.
        self.ready, self.completed = OrderedDict(), deque()
        self.idle = set()
        self.ranks = ranks
        self.release = release or (lambda job: None)

    def submit(self, session, header, frames):
        key = session, int(header['id'])
        if key in self.requests:
            raise ValueError('Duplicate live Encoder request ID')
        images, targets = header['images'], header['targets']
        if not images or len(images) != len(targets):
            raise ValueError('Image and output target counts differ')
        jobs = []
        for index, (image, target) in enumerate(zip(images, targets)):
            raw = bytes(frames[int(image['frame'])])
            if target['dtype'] != 'bf16' or target['shape'][0] != image['count'] \
                    or target['length'] != math.prod(target['shape']) * 2:
                raise ValueError('Output target differs from the image token plan')
            jobs.append(ImageJob(uuid.uuid4().hex, key, index, image, target, raw))
        request = Request(key, dict(header), jobs, time.perf_counter_ns(), len(jobs))
        self.requests[key] = request
        self.jobs.update((job.key, job) for job in jobs)
        return request

    def prepared(self, key, owner=None, plan=None, cpu_ms=0.0, error=None):
        job = self.jobs.get(key)
        if job is None:
            return False
        job.raw = None
        job.owner, job.plan = owner, plan
        if error is None:
            job.cpu_prep_ms = cpu_ms
        request = self.requests[job.request]
        if error is not None:
            self.cancel(job.request, str(error), RET_INVALID_ARGUMENT)
        if request.status:
            self._finish(job)
        else:
            job.phase = 'ready'
            job.prep_ready_ns = time.perf_counter_ns()
            self.ready[key] = None
        return True

    def cancel(self, key, reason='cancelled', status=RET_REQUEST_TERMINATED):
        request = self.requests.get(key)
        if request is None:
            return
        if request.status == RET_SUCCESS:
            request.status, request.error = status, reason
        for job in request.jobs:
            if job.phase == 'preparing' and job.future is not None:
                job.future.cancel()  # A running CPU task keeps its physical owner.
            if job.phase == 'ready':
                del self.ready[job.key]
                self._finish(job)
        # CPU callbacks and already dispatched GPU work remain physical owners.

    def expire(self, now_ms=None):
        now_ms = time.time_ns() // 1000000 if now_ms is None else now_ms
        for key, request in list(self.requests.items()):
            deadline = request.header.get('deadline_unix_ms', 0)
            if deadline and now_ms >= deadline:
                self.cancel(key, 'Encoder deadline exceeded', RET_REQUEST_TIMEOUT)

    @staticmethod
    def _image_cost(patches):
        """Initial work proxy: N for linear stages plus N² for attention.

        This is not milliseconds or a TP/CP communication model. Keep the
        estimate here so backend measurements can calibrate it later.
        """
        return patches * (patches + 1)

    def batches(self):
        if not self.ready or not self.idle:
            return []
        available = sorted(self.idle)
        groups = [[] for _ in available]
        patches = [0] * len(available)
        if len(available) == 1:
            # No balancing decision: collect a single FIFO batch without costs
            # or sorting. Defer key removal until iteration has finished.
            jobs = groups[0]
            for key in self.ready:
                job = self.jobs[key]
                count = job.plan.work
                if jobs and patches[0] + count > self.max_batch_patches:
                    break
                jobs.append(job)
                patches[0] += count
                if len(jobs) == self.max_batch_images or patches[0] >= self.max_batch_patches:
                    break
        else:
            # Inspect at most one dispatch's capacity, never the whole queue.
            window, capacity = [], len(available) * self.max_batch_images
            for key in self.ready:
                job = self.jobs[key]
                count = job.plan.work
                window.append((job, count, self._image_cost(count)))
                if len(window) == capacity:
                    break
            loads, counts = [0] * len(available), [0] * len(available)
            # FIFO aging: reserve the oldest image even above the tuning cap.
            oldest, count, cost = window[0]
            assignment = {oldest.key: 0}
            loads[0], counts[0], patches[0] = cost, 1, count
            for job, count, cost in sorted(window[1:], key=lambda item: item[2], reverse=True):
                best = None
                for position in range(len(available)):
                    if (counts[position] == self.max_batch_images
                            or (counts[position] and patches[position] + count > self.max_batch_patches)):
                        continue
                    if best is None or loads[position] < loads[best] or (loads[position] == loads[best]
                                                                         and counts[position] < counts[best]):
                        best = position
                if best is not None:
                    assignment[job.key] = best
                    loads[best] += cost
                    counts[best] += 1
                    patches[best] += count
            # Materialize once in FIFO order; skipped keys retain their age.
            for job, _, _ in window:
                if job.key in assignment:
                    groups[assignment[job.key]].append(job)
        result = []
        for position, jobs in enumerate(groups):
            if not jobs:
                continue
            rank = available[position]
            batch = {'id': uuid.uuid4().hex, 'rank': rank, 'jobs': jobs,
                     'patch_count': patches[position], 'dispatch_ns': time.perf_counter_ns()}
            for job in jobs:
                del self.ready[job.key]
                job.phase = 'inflight'
                job.ready_queue_wait_ms = (batch['dispatch_ns'] - job.prep_ready_ns) / 1e6
            self.inflight[batch['id']] = batch
            self.idle.remove(rank)
            result.append(batch)
        return result

    def batch_done(self, batch_id, rank, *, status=RET_SUCCESS, error='', timing=None,
                   notifications=(), writer_fenced=False):
        batch = self.inflight[batch_id]
        if rank != batch['rank']:
            raise ValueError('Encoder completion rank differs from dispatched batch')
        for job in batch['jobs']:
            self.requests[job.request].batch_timings[batch_id] = {
                'batch_id': batch_id, 'rank': rank, 'image_count': len(batch['jobs']),
                'patch_count': batch['patch_count'], 'timing': dict(timing or {})}
        for job in batch['jobs']:
            request = self.requests[job.request]
            for notification in notifications:
                if notification['arena'] == job.target['arena'] and job.request[1] in notification['users']:
                    request.notifications[(notification['arena'], notification['peer'],
                                           notification['token'])] = notification
            if status:
                self.cancel(job.request, error, status)
            request.writer_fenced |= writer_fenced
        self.inflight.pop(batch_id)
        for job in batch['jobs']:
            self._finish(job)
        self.idle.add(rank)
        return batch

    def fail_after_reap(self, reason):
        """Release local jobs after CPU drain/reap; this does not fence remote RMA."""
        self.inflight.clear()
        self.ready.clear()
        self.idle.clear()
        for request in list(self.requests.values()):
            request.status, request.error, request.writer_fenced = RET_ENCODER_UNAVAILABLE, reason, False
            request.notifications.clear()
            for job in request.jobs:
                if job.phase != 'done':
                    self._finish(job)

    def _finish(self, job):
        if job.phase == 'done':
            return
        if job.phase == 'ready':
            job.ready_queue_wait_ms = (time.perf_counter_ns() - job.prep_ready_ns) / 1e6
        self.release(job)
        job.owner, job.raw, job.future, job.phase = None, None, None, 'done'
        self.jobs.pop(job.key, None)
        request = self.requests[job.request]
        request.remaining -= 1
        if request.remaining == 0:
            self.requests.pop(job.request)
            self.completed.append(request)
