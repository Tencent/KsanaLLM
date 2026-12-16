# Copyright 2026 Tencent Inc. All rights reserved.
"""Native 编码器的生命周期、同步和异步预处理入口。"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError

import msgpack

from .config import EncoderConfig, encoder_settings, validate_embedding_store_bytes
from .model import EncoderError, load_adapter, load_image_bytes, processor_digest
from .status import RET_INVALID_ARGUMENT, RET_REQUEST_TERMINATED


def _record_url(record):
    """Best-effort URL for error messages; never log data/base64 payloads."""
    if not isinstance(record, dict):
        return ""
    url = record.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    if isinstance(url, str):
        return url
    source = record.get("source")
    if isinstance(source, dict):
        nested = source.get("url")
        if isinstance(nested, str):
            return nested
        return "<source.data>" if source.get("data") is not None else ""
    if record.get("data") is not None:
        return "<data>"
    return ""


class CallerPlanner:
    def __init__(self, values, adapter):
        self.adapter = adapter
        self.workers = values['caller_workers']
        self.max_requests = values['caller_max_requests']
        self.max_image_bytes = values['caller_max_image_bytes']
        self.max_raw_bytes = values['caller_max_raw_bytes']
        self.cache_entries = values['caller_plan_cache_entries']
        if min(self.workers, self.max_requests, self.max_image_bytes, self.max_raw_bytes) < 1:
            raise ValueError('Caller worker, request and byte limits must be positive')
        if self.cache_entries < 0:
            raise ValueError('caller_plan_cache_entries must be nonnegative')
        self.pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='encoder-caller')
        self.slots = threading.BoundedSemaphore(self.workers)
        self.condition = threading.Condition()
        self.active = 0
        self.closing = False
        self.closed = False
        self.cache = OrderedDict()
        self.cache_lock = threading.Lock()

    def check(self, cancelled=None):
        if self.closing:
            raise EncoderError('Native Encoder runtime is closing', RET_REQUEST_TERMINATED)
        if cancelled is not None and cancelled.is_set():
            raise EncoderError('Client cancelled before Encoder submit', RET_REQUEST_TERMINATED)

    def begin(self, cancelled=None):
        with self.condition:
            while self.active >= self.max_requests:
                self.check(cancelled)
                self.condition.wait(0.05)
            self.check(cancelled)
            self.active += 1

    def end(self):
        with self.condition:
            self.active -= 1
            self.condition.notify_all()

    def _one(self, record, namespace, cancelled, stats, stats_lock, index=0):
        # Inline single-image work uses the same slots as pool workers.
        while not self.slots.acquire(timeout=0.05):
            self.check(cancelled)
        started = loaded = None
        hit = False
        try:
            self.check(cancelled)
            started = time.perf_counter_ns()
            try:
                raw = load_image_bytes(record, max_bytes=self.max_image_bytes)
            except HTTPError as error:
                # Mirror sglang's wording: "404 Client Error: Not Found for url: ...".
                # Bad client input -> RET_INVALID_ARGUMENT -> HTTP 400 in the OpenAI layer.
                url = error.url if isinstance(error.url, str) else _record_url(record)
                raise EncoderError(
                    f"An exception occurred while loading IMAGE data at index {index}: "
                    f"Error while loading data {url}: {error.code} Client Error: {error.reason} for url: {url}",
                    RET_INVALID_ARGUMENT,
                ) from error
            except OSError as error:
                # DNS/connect failures and timeouts are client-input problems. load_image_bytes
                # keeps the original OSError type (its proxy tests rely on that); we wrap it
                # here so the OpenAI layer can map it to 400. ValueError (e.g. oversized image
                # or malformed data URL) is deliberately left untouched for existing callers.
                raise EncoderError(
                    f"An exception occurred while loading IMAGE data at index {index}: "
                    f"Error while loading data {_record_url(record)}: {error}",
                    RET_INVALID_ARGUMENT,
                ) from error
            except EncoderError as error:
                raise EncoderError(
                    f"An exception occurred while loading IMAGE data at index {index}: {error}",
                    error.ret_code,
                ) from error
            if not raw:
                raise EncoderError('Image content is empty', RET_INVALID_ARGUMENT)
            loaded = time.perf_counter_ns()
            digest = hashlib.sha256(raw).digest()
            key = (namespace, digest)
            with self.cache_lock:
                plan = self.cache.get(key)
                if plan is not None:
                    self.cache.move_to_end(key)
            hit = plan is not None
            if not hit:
                try:
                    plan = self.adapter.plan(raw, digest=digest)
                except EncoderError as error:
                    raise EncoderError(
                        f"An exception occurred while loading IMAGE data at index {index}: {error}",
                        error.ret_code,
                    ) from error
                if self.cache_entries:
                    with self.cache_lock:
                        self.cache[key] = plan
                        self.cache.move_to_end(key)
                        while len(self.cache) > self.cache_entries:
                            self.cache.popitem(last=False)
            return raw, plan, digest
        finally:
            ended = time.perf_counter_ns()
            with stats_lock:
                if started is not None:
                    stats['caller_load_work_ms'] += ((loaded or ended) - started) / 1e6
                if loaded is not None:
                    stats['caller_plan_work_ms'] += (ended - loaded) / 1e6
                stats['caller_plan_cache_hits'] += hit
            self.slots.release()

    def prepare(self, images, processor_digest, cancelled, timing):
        # 会话内 adapter 配置固定，计划缓存使用该会话的处理配置身份。
        namespace = processor_digest
        started = time.perf_counter_ns()
        raw, plans, digests, pending = [], [], [], {}
        stats = dict(caller_load_work_ms=0.0, caller_plan_work_ms=0.0, caller_plan_cache_hits=0)
        stats_lock = threading.Lock()
        total_bytes = 0

        def collect(value):
            nonlocal total_bytes
            data, plan, digest = value
            total_bytes += len(data)
            if total_bytes > self.max_raw_bytes:
                raise EncoderError('Caller request image bytes exceed caller_max_raw_bytes', RET_INVALID_ARGUMENT)
            raw.append(data)
            plans.append(plan)
            digests.append(digest)

        try:
            if len(images) <= 1 or self.workers == 1:
                for index, image in enumerate(images):
                    collect(self._one(image, namespace, cancelled, stats, stats_lock, index))
            else:
                # Sliding index window bounds queued/completed raw buffers, even if
                # the first source stalls. Never create an executor per request.
                next_index = 0
                for index in range(len(images)):
                    while next_index < min(len(images), index + self.workers):
                        self.check(cancelled)
                        pending[next_index] = self.pool.submit(
                            self._one, images[next_index], namespace, cancelled, stats, stats_lock, next_index)
                        next_index += 1
                    collect(pending[index].result())
                    del pending[index]
                    self.check(cancelled)
            return raw, plans, digests
        finally:
            # Cancel queued work and drain every started task before returning an
            # error. No later native submit can race an abandoned preparation.
            for future in pending.values():
                future.cancel()
            for future in pending.values():
                try:
                    future.result()
                # 等待所有已启动任务结束，避免失败返回后仍持有图片缓冲区。
                except BaseException:  # pylint: disable=broad-except
                    pass
            timing.update(stats, caller_prepare_wall_ms=(time.perf_counter_ns() - started) / 1e6)

    def stop_admission(self):
        """禁止新请求和后续提交；返回 True 的调用方负责关闭资源。"""
        with self.condition:
            if self.closing:
                while not self.closed:
                    self.condition.wait()
                return False
            self.closing = True
            self.condition.notify_all()
        return True

    def finish_close(self):
        """外部资源关闭后，等待预处理退出、释放缓存并通知关闭完成。"""
        try:
            with self.condition:
                while self.active:
                    self.condition.wait()
            self.pool.shutdown(wait=True, cancel_futures=True)
            with self.cache_lock:
                self.cache.clear()
        finally:
            with self.condition:
                self.closed = True
                self.condition.notify_all()


def _check(status):
    if not status.OK():
        raise EncoderError(status.GetMessage(), status.GetCode().value)


class NativeResult:
    def __init__(self, ticket, metrics=None, *, started=None, timing=None):
        self.ticket, self.metrics = ticket, metrics
        self.started = time.perf_counter_ns() if started is None else started
        self.timing = dict(timing or {})
        self.status = None
        self.completed = False

    def wait(self):
        if not self.completed:
            self.status = self.ticket.wait()
            self.completed = True
            self.timing['request_wall_ms'] = (time.perf_counter_ns() - self.started) / 1e6
            if self.metrics is not None:
                self.metrics.encoder_time_ms = self.timing['request_wall_ms']
        return self.status

    def result(self):
        _check(self.wait())
        return self.ticket.input

    def cancel(self, reason='Client cancelled'):
        self.ticket.cancel(reason)

    def __del__(self):
        if not getattr(self, 'completed', True):
            self.ticket.cancel('Native preprocessing result was abandoned')


class EncoderRuntime:
    def __init__(self, plugin_config, native_class=None, *, values=None):
        validate_embedding_store_bytes(plugin_config.embedding_store_bytes)
        if values is None:
            _, values = encoder_settings(plugin_config.config_file)
        raw_config = (Path(plugin_config.model_dir) / 'config.json').read_bytes()
        self.adapter = load_adapter(plugin_config.model_dir, getattr(plugin_config, 'plugin_name', ''))
        self.process = None
        self.client = None
        self.closed = False
        self.model_id = values.get('model_id') or Path(plugin_config.model_dir).name
        self.digest = processor_digest(raw_config)
        urls = getattr(plugin_config, 'encoder_url', None)
        if urls is None:
            urls = values.get('encoder_url')
        if urls is not None:
            urls = [urls] if isinstance(urls, str) else urls
            if len(urls) != 1 or not urls[0]:
                raise ValueError('Native Encoder requires one coordinator URL; configure its GPU ranks on the server')
            endpoint = urls[0]
        else:
            endpoint = values.get('encoder_service_endpoint')
        transport = values.get('output_transport', 'zmq' if endpoint else 'shmem')
        if transport not in ('shmem', 'zmq', 'tent'):
            raise ValueError('output_transport must be shmem, zmq or tent')
        if endpoint:
            self.endpoint = endpoint
        elif values.get('encoder_base_port') is not None:
            self.endpoint = f'tcp://127.0.0.1:{values["encoder_base_port"]}'
        else:
            self.endpoint = f'ipc://@ksana-encoder-service-{os.getpid()}-{uuid.uuid4().hex}'
        if endpoint:
            # 外部服务的 GPU 布局由服务端配置；调用端只固定自身选项。
            values = {key: value for key, value in values.items()
                      if key not in ('encoder_gpu', 'encoder_data_para_size',
                                     'encoder_tensor_para_size', 'encoder_context_para_size')}
        resolved = EncoderConfig.from_values(plugin_config.model_dir, self.endpoint,
                                             () if endpoint else values.get('encoder_gpu', ''),
                                             dict(values, model_id=self.model_id, output_transport=transport,
                                                  plugin_name=getattr(plugin_config, 'plugin_name', ''),
                                                  config_file=str(getattr(plugin_config, 'config_file', '') or ''),
                                                  parent_pid=os.getpid()))
        self.resolved = resolved
        self.planner = CallerPlanner(vars(resolved), self.adapter)
        try:
            if not endpoint:
                self.adapter.validate_parallel(resolved.parallel)
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', ENCODER_GPU='', KSANA_ENCODER_SERVER='1')
                if resolved.config_file:
                    environment['KSANA_ENCODER_CONFIG_FILE'] = resolved.config_file
                else:
                    environment.pop('KSANA_ENCODER_CONFIG_FILE', None)
                from .utils import _configure_visible_devices
                _configure_visible_devices('', environment)
                environment['PYTHONPATH'] = os.pathsep.join(filter(None, (
                    str(Path(__file__).resolve().parents[1]), environment.get('PYTHONPATH'))))
                # 协调进程与 Worker 使用独立进程组，LLM 的组信号不应越过协议关闭和写入完成等待。
                self.process = subprocess.Popen(resolved.command(), env=environment, start_new_session=True)
                from .utils import emit_startup_clue
                emit_startup_clue(f'Starting encoder coordinator pid={getattr(self.process, "pid", 0)} '
                                  f'endpoint={self.endpoint} gpus={",".join(resolved.encoder_gpu)} '
                                  f'startup_timeout_ms={resolved.startup_timeout_ms}')
            if native_class is None:
                import libtorch_serving
                native_class = libtorch_serving.NativeEncoderClient
            options = {'endpoint': self.endpoint, 'model_id': self.model_id, 'processor_digest': self.digest,
                       'hidden_size': self.adapter.hidden_size,
                       'output_transport': transport,
                       'startup_timeout_ms': resolved.startup_timeout_ms}
            self.client = native_class(json.dumps(options), plugin_config.embedding_store)
        except BaseException:
            self.planner.stop_admission()
            try:
                self._stop_owned()
            finally:
                self.planner.finish_close()
            raise

    @classmethod
    def from_config(cls, plugin_config, native_class=None):
        _, values = encoder_settings(plugin_config.config_file)
        if values.get('encoder_client') != 'native':
            return None
        return cls(plugin_config, native_class=native_class, values=values)

    def submit(self, target, original_tokens, images, *, metadata=None, prefix_cache=False,
               cancelled=None, metrics=None):
        started = time.perf_counter_ns()
        timing = {'version': 1}
        admitted = False
        try:
            self.planner.begin(cancelled)
            admitted = True
            raw, plans, digests = self.planner.prepare(images, self.digest, cancelled, timing)
            phase = time.perf_counter_ns()
            tokens, positions = self.adapter.expand(original_tokens, plans, prefix_cache=prefix_cache)
            timing['caller_expand_ms'] = (time.perf_counter_ns() - phase) / 1e6
            metadata = dict(metadata or {})
            header = dict(v=1, kind='encode', model_id=self.model_id, processor_digest=self.digest,
                          request_id=str(metadata.get('request_id') or uuid.uuid4().hex),
                          attempt_id=metadata.get('attempt_id', 0),
                          deadline_unix_ms=metadata.get('deadline_unix_ms', 0),
                          # digest 是完整 SHA-256，Native 客户端据此判定图片身份；content_hash 供服务端核对计划。
                          images=[{'frame': index, 'content_hash': plan.content_hash, 'digest': digest,
                                   'start': position, 'count': plan.tokens}
                                  for index, (plan, digest, position) in enumerate(zip(plans, digests, positions))])
            with self.planner.condition:
                self.planner.check(cancelled)
                ticket = self.client.submit(msgpack.packb(header, use_bin_type=True), raw, target, tokens)
        except Exception:
            # Preserve measured work on admission errors; absent phases were not completed.
            timing['request_wall_ms'] = (time.perf_counter_ns() - started) / 1e6
            if metrics is not None:
                metrics.encoder_time_ms = timing['request_wall_ms']
            raise
        finally:
            if admitted:
                self.planner.end()
        result = NativeResult(ticket, metrics, started=started, timing=timing)
        if cancelled is not None and cancelled.is_set():
            result.cancel()
        return result

    def _preprocess_submit(self, ksana_python_input, *, metadata=None, cancelled=None, **kwargs):
        images = (kwargs.get('multimodal_data') or {}).get('images') or []
        if not images and self.adapter.image_token_id not in ksana_python_input.input_tokens:
            return None
        return self.submit(
            ksana_python_input, ksana_python_input.input_tokens, images,
            metadata=metadata, prefix_cache=bool(kwargs.get('enable_mm_prefix_cache')),
            cancelled=cancelled, metrics=kwargs.get('plugin_timing_metrics'))

    def preprocess(self, target, **kwargs):
        """返回编码后的新输入；纯文本请求返回原输入。"""
        result = self._preprocess_submit(target, **kwargs)
        if result is not None:
            return result.result()
        return target

    async def preprocess_async(self, ksana_python_input, *, executor, req_ctx, **kwargs):
        """在工作线程预处理并返回新输入，编码成功后才允许引擎提交推理。

        executor 执行输入准备；Native 的完成等待使用独立的
        默认线程池，避免占满准备线程。req_ctx 传递请求标识和截止时间。
        取消时停止准备或取消在途请求；编码失败抛出 EncoderError。
        """
        loop = asyncio.get_running_loop()
        result = None
        cancelled = None
        try:
            from request_id import generate_request_id
            req_ctx.setdefault('request-id', str(generate_request_id()))
            cancelled = threading.Event()
            result = await loop.run_in_executor(executor, functools.partial(
                self._preprocess_submit, ksana_python_input,
                metadata={'request_id': req_ctx['request-id'], 'attempt_id': 0,
                          'deadline_unix_ms': int(req_ctx.get('deadline_unix_ms', '0'))},
                cancelled=cancelled, **kwargs))
            if result is not None:
                # 保持等待线程持有输入，直到远端写入完成或客户端完成隔离。
                await asyncio.shield(asyncio.to_thread(result.wait))
                return result.result()
            return ksana_python_input
        except asyncio.CancelledError:
            if cancelled is not None:
                cancelled.set()
                if result is not None:
                    result.cancel('Client cancelled')
            raise

    def _stop_owned(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process = None

    def close(self):
        """先关闭编码资源，再等待 CPU 预处理退出；并发调用只清理一次。"""
        if not self.planner.stop_admission():
            return
        try:
            if self.client is not None:
                _check(self.client.close())
        finally:
            try:
                self._stop_owned()
            finally:
                try:
                    self.planner.finish_close()
                finally:
                    self.closed = True
