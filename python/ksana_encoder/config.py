# Copyright 2026 Tencent Inc. All rights reserved.
"""Encoder 配置解析与并行度布局；不依赖 torch，可在进程启动早期导入。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import yaml


def encoder_settings(config_file):
    """读取 setting.multimodal，返回 (完整配置, 多模态配置)。"""
    if not config_file:
        return {}, {}
    with open(config_file, encoding='utf-8') as source:
        document = yaml.safe_load(source) or {}
    return document, encoder_values(document)


def encoder_values(document):
    """从已读入的 YAML 文档取得多模态与 encoder 设置，避免重复文件读取。"""
    values = (document.get('setting') or {}).get('multimodal') or {}
    if not isinstance(values, dict):
        raise ValueError('setting.multimodal must be a map')
    return values


def validate_embedding_store_bytes(value):
    if type(value) is not int or value <= 0:
        raise ValueError('embedding_store_bytes must be a positive integer byte capacity')


def parse_embedding_store_config(values):
    import math
    size_gb = values.get('cache_size_gb', 1.0)
    if isinstance(size_gb, bool) or not isinstance(size_gb, (int, float)) or not math.isfinite(size_gb) or size_gb <= 0:
        raise ValueError('setting.multimodal.cache_size_gb must be a positive finite number')
    store_bytes = int(float(size_gb) * (1 << 30))
    if store_bytes <= 0:
        raise ValueError('setting.multimodal.cache_size_gb must allocate at least 1 byte')
    validate_embedding_store_bytes(store_bytes)
    enable_cache = values.get('enable_cache', True)
    if type(enable_cache) is not bool:
        raise ValueError('setting.multimodal.enable_cache must be a boolean')
    return store_bytes, enable_cache


def selected(config_file):
    return encoder_settings(config_file)[1].get('encoder_client') == 'native'


@dataclass(frozen=True)
class EncoderParallelism:
    gpus: tuple[str, ...]
    tensor_size: int
    context_size: int

    @property
    def group_size(self):
        return self.tensor_size * self.context_size

    @property
    def replicas(self):
        return len(self.gpus) // self.group_size

    def ranks(self, replica):
        start = replica * self.group_size
        return range(start, start + self.group_size)

    def leader(self, replica):
        return replica * self.group_size

    def local_rank(self, rank):
        return rank % self.group_size


def resolve_parallelism(gpus, *, data_size=None, tensor_size=1, context_size=1):
    for name, value in (('tensor', tensor_size), ('context', context_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f'encoder_{name}_para_size must be a positive integer')
    if data_size is not None and (isinstance(data_size, bool) or not isinstance(data_size, int) or data_size <= 0):
        raise ValueError('encoder_data_para_size must be a positive integer')
    if isinstance(gpus, str):
        gpus = gpus.split(',')
    if gpus is None:
        gpus = ()
    gpus = tuple(str(gpu).strip() for gpu in gpus)
    if not gpus or any(not gpu for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError('encoder_gpu must select distinct nonempty devices')
    if len(gpus) % (tensor_size * context_size):
        raise ValueError('Encoder group size must divide the selected encoder_gpu count')
    if data_size is not None and len(gpus) != data_size * tensor_size * context_size:
        raise ValueError('encoder_data_para_size must satisfy GPU count = D * T * C')
    return EncoderParallelism(gpus, tensor_size, context_size)


@dataclass(frozen=True)
class EncoderConfig:
    """启动时固定的有效配置；调用端和服务端共用默认值及序列化。"""
    model: str
    endpoint: str
    encoder_gpu: tuple = ()
    model_id: str = ''
    plugin_name: str = ''
    plugin_dir: str | None = None
    encoder_data_para_size: int | None = None
    encoder_tensor_para_size: int = 1
    encoder_context_para_size: int = 1
    cpu_workers: int = 8
    max_batch_images: int = 8
    max_batch_patches: int = 32768
    enable_fast_image_decode: bool = False
    caller_workers: int = 4
    caller_max_requests: int = 8
    caller_max_image_bytes: int = 32 << 20
    caller_max_raw_bytes: int = 128 << 20
    caller_plan_cache_entries: int = 1024
    output_transport: str = 'shmem'
    startup_timeout_ms: int = 600000
    parent_pid: int = 0
    config_file: str = ''

    def __post_init__(self):
        from pathlib import Path
        object.__setattr__(self, 'model', str(Path(self.model).resolve()))
        object.__setattr__(self, 'model_id', self.model_id or Path(self.model).name)
        gpus = self.encoder_gpu
        if isinstance(gpus, (str, int)):
            # YAML 将单卡 `encoder_gpu: 4` 解析为整数。
            gpus = str(gpus).split(',')
        object.__setattr__(self, 'encoder_gpu', tuple(str(gpu).strip() for gpu in gpus or ()))
        if type(self.enable_fast_image_decode) is not bool:
            raise ValueError('enable_fast_image_decode must be a boolean')
        if self.output_transport not in ('shmem', 'zmq', 'tent'):
            raise ValueError('output_transport must be shmem, zmq or tent')
        for name in ('cpu_workers', 'max_batch_images', 'max_batch_patches', 'caller_workers',
                     'caller_max_requests', 'caller_max_image_bytes', 'caller_max_raw_bytes',
                     'startup_timeout_ms', 'encoder_tensor_para_size',
                     'encoder_context_para_size'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('caller_plan_cache_entries', 'parent_pid'):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if not isinstance(self.config_file, str):
            raise ValueError('config_file must be a string')
        if self.encoder_gpu:
            parallel = self.parallel
            object.__setattr__(self, 'encoder_data_para_size', parallel.replicas)

    @property
    def parallel(self):
        return resolve_parallelism(self.encoder_gpu, data_size=self.encoder_data_para_size,
                                   tensor_size=self.encoder_tensor_para_size,
                                   context_size=self.encoder_context_para_size)

    @classmethod
    def from_values(cls, model, endpoint, gpus, values):
        names = {field.name for field in fields(cls)}
        options = {key: value for key, value in values.items() if key in names}
        options.update(model=model, endpoint=endpoint, encoder_gpu=gpus)
        return cls(**options)

    def to_json(self):
        import json
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, value):
        import json
        return cls(**json.loads(value))

    def command(self):
        """以脚本路径启动轻量服务，避免 wheel 的 LLM 父包初始化。"""
        import sys
        from pathlib import Path
        return [sys.executable, '-u', str(Path(__file__).with_name('encoder_server.py')),
                '--config-json', self.to_json()]


def parse_service_config(argv=None):
    """解析独立 native 服务配置。

    --config-json 是启动快照，不能与其他参数同时使用。否则显式 CLI 覆盖 YAML 的 encoder 段；
    模型取 --model 或 base_model.model_dir；地址取 --endpoint 或 --host/--port，二者不能同时使用；
    GPU 依次取 --gpus、encoder_gpu、ENCODER_GPU、KSANA_ENCODER_VISIBLE_DEVICES、CUDA_VISIBLE_DEVICES。
    """
    import argparse
    parser = argparse.ArgumentParser(description='Native Encoder CPU coordinator')
    parser.add_argument('--config-json')
    parser.add_argument('--config_file', '--config')
    parser.add_argument('--model')
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--endpoint')
    parser.add_argument('--gpus')
    for field in fields(EncoderConfig):
        if field.name in ('model', 'endpoint', 'encoder_gpu', 'config_file'):
            continue
        option = '--' + field.name.replace('_', '-')
        if field.name == 'enable_fast_image_decode':
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(option, type=str if field.name in ('model_id', 'plugin_name', 'plugin_dir',
                                                                   'output_transport') else int)
    args = vars(parser.parse_args(argv))
    snapshot = args.pop('config_json')
    if snapshot is not None:
        if any(value is not None for value in args.values()):
            raise ValueError('--config-json cannot be combined with other configuration flags')
        return EncoderConfig.from_json(snapshot)
    config_path = args.pop('config_file')
    document, values = encoder_settings(config_path)
    values = dict(values)
    values['config_file'] = config_path or ''
    base = (document.get('model_spec') or {}).get('base_model') or {}
    model = args.pop('model') or base.get('model_dir')
    host, port = args.pop('host'), args.pop('port')
    endpoint = args.pop('endpoint')
    if endpoint and (host is not None or port is not None):
        parser.error('--endpoint cannot be combined with --host or --port')
    endpoint = endpoint or f'tcp://{host or "localhost"}:{port or 8080}'
    gpus = args.pop('gpus') or values.get('encoder_gpu')
    if not gpus:
        import os
        gpus = os.environ.get('ENCODER_GPU') or os.environ.get('KSANA_ENCODER_VISIBLE_DEVICES') \
            or os.environ.get('CUDA_VISIBLE_DEVICES')
    if not gpus:
        raise ValueError('Native Encoder server requires encoder_gpu or explicit visible devices')
    if not model:
        parser.error('--model or model_spec.base_model.model_dir is required')
    values.update({key: value for key, value in args.items() if value is not None})
    return EncoderConfig.from_values(model, endpoint, gpus, values)
