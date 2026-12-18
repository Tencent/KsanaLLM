# Copyright 2026 Tencent Inc. All rights reserved.
import os
import atexit
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption('--require-kimi-checkpoint', action='store_true',
                     help='要求 Kimi 参考模型与权重存在，缺失时直接失败。')


def pytest_configure(config):
    config.addinivalue_line('markers', 'kimi_checkpoint: 依赖真实 Kimi checkpoint 的对拍或加载测试')
    if config.getoption('--require-kimi-checkpoint'):
        # 根测试配置注册了强制退出 0 的钩子；专用验收保留 pytest 的真实失败退出码。
        parent = Path(__file__).resolve().parents[1] / 'conftest.py'
        for plugin in config.pluginmanager.get_plugins():
            filename = getattr(plugin, '__file__', None)
            if filename and Path(filename).resolve() == parent:
                callback = getattr(plugin, 'on_exit', None)
                if callback is not None:
                    atexit.unregister(callback)
        path = Path(os.environ.get('KSANA_KIMI_K25_CHECKPOINT', '/data1/models/Kimi-K2.6-w4a8'))
        missing = [name for name in ('config.json', 'modeling_kimi_k25.py') if not (path / name).is_file()]
        if not list(path.glob('*.safetensors')):
            missing.append('*.safetensors')
        if missing:
            raise pytest.UsageError(f'Kimi checkpoint {path} 缺少: {", ".join(missing)}')
