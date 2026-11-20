# Copyright 2026 Tencent Inc. All rights reserved.
"""Existing Encoder entry/config compatibility without native bindings or GPUs."""
import argparse
import ast
import builtins
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Dict, List, Optional

import pytest
import yaml

PYTHON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON))
import ksana_encoder  # noqa: E402
from ksana_encoder import utils  # noqa: E402
# 测试先设置源码搜索路径或导入隔离，再加载被测模块。
from ksana_encoder import caller as runtime  # noqa: E402
from ksana_encoder import service  # noqa: E402
from ksana_encoder.config import EncoderConfig  # noqa: E402
from ksana_encoder.model import load_model_module  # noqa: E402

load_vision_module = partial(load_model_module,
                             Path(ksana_encoder.__file__).resolve().parents[1] / 'ksana_plugin/deepseek_v41')


@pytest.fixture(autouse=True)
def nvidia_platform(monkeypatch):
    # 本文件检查 NVIDIA 并行配置转发，昆仑后端限制由独立测试覆盖。
    monkeypatch.setattr(utils, '_is_xpu_platform', lambda: False)


@pytest.fixture
def config(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps({'model_type': 'deepseek_v41',
                                                   'vision_config': {'patch_size': 14, 'num_attention_heads': 16,
                                                                     'hidden_size': 1024, 'intermediate_size': 2816,
                                                                     'downsample_ratio': 3},
                                                   'text_config': {'hidden_size': 5120}, 'image_token_id': 99}))
    path = tmp_path / 'engine.yaml'

    def write(**encoder):
        path.write_text(yaml.safe_dump({'setting': {'batch_scheduler': {}, 'multimodal': encoder},
                                       'model_spec': {'base_model': {'model_dir': str(model)}}}))
        return SimpleNamespace(
            config_file=str(path), model_dir=str(model), embedding_store_bytes=1 << 30,
            embedding_store=object(), encoder_url=None)
    return write


@pytest.fixture
def processes(monkeypatch):
    started = []

    def start(command, **kwargs):
        events = []
        process = SimpleNamespace(command=command, environment=kwargs['env'], events=events,
                                  new_session=kwargs.get('start_new_session', False),
                                  poll=lambda: None, terminate=lambda: events.append('terminate'),
                                  kill=lambda: events.append('kill'), wait=lambda **_: events.append('wait'))
        started.append(process)
        return process
    monkeypatch.setattr(runtime.subprocess, 'Popen', start)
    return started


class Client:
    def __init__(self, options, embedding_store=None):
        self.options, self.closed = json.loads(options), 0

    def close(self):
        self.closed += 1
        return SimpleNamespace(OK=lambda: True)


def test_managed_coordinator_isolates_llm_process_group(config, processes):
    value = runtime.EncoderRuntime.from_config(config(encoder_client='native', encoder_gpu='4'), native_class=Client)
    try:
        assert processes[0].new_session
    finally:
        value.close()


@pytest.mark.parametrize('enabled', [None, False, True])
def test_managed_fast_image_decode_flag_is_opt_in(config, processes, enabled):
    options = dict(encoder_client='native', encoder_gpu='4')
    if enabled is not None:
        options['enable_fast_image_decode'] = enabled
    value = runtime.EncoderRuntime.from_config(config(**options), native_class=Client)
    try:
        assert json.loads(processes[0].command[-1])['enable_fast_image_decode'] == (enabled is True)
    finally:
        value.close()


@pytest.mark.parametrize('endpoint', [None, 'ipc://@external', 'tcp://localhost:40000'])
@pytest.mark.parametrize('transport', [None, 'shmem', 'zmq', 'tent'])
def test_output_transport_is_resolved_from_ownership_once(config, processes, endpoint, transport):
    options = dict(encoder_client='native', encoder_gpu='4', encoder_base_port=39000)
    if endpoint:
        options['encoder_url'] = [endpoint]
    if transport:
        options['output_transport'] = transport
    value = runtime.EncoderRuntime.from_config(config(**options), native_class=Client)
    assert value.client.options['output_transport'] == (transport or ('zmq' if endpoint else 'shmem'))
    assert len(processes) == (0 if endpoint else 1)
    value.close()


@pytest.mark.parametrize('transport', ['invalid', 'mooncake', 'auto', None])
@pytest.mark.parametrize('endpoint', [None, 'ipc://@external'])
def test_invalid_transport_has_no_process_or_client_side_effect(config, processes, transport, endpoint):
    plugin = config(encoder_client='native', encoder_gpu='4', output_transport=transport,
                    encoder_service_endpoint=endpoint)
    with pytest.raises(ValueError, match='shmem, zmq or tent'):
        runtime.EncoderRuntime.from_config(plugin, native_class=lambda *_: pytest.fail('no native creation'))
    assert not processes


@pytest.mark.parametrize('primary', [None, ['tcp://cli:42000']])
def test_canonical_url_precedes_compat_endpoint_and_never_owns_external(config, processes, primary):
    plugin = config(encoder_client='native', encoder_url=['tcp://yaml:41000'],
                    encoder_service_endpoint='tcp://compat:40000', encoder_base_port=39000)
    plugin.encoder_url = primary
    value = runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert value.endpoint == (primary or ['tcp://yaml:41000'])[0]
    assert value.process is None and not processes
    value.close()
    value.close()
    assert value.client.closed == 1 and not processes


def test_compat_endpoint_remains_connect_only(config, processes):
    plugin = config(encoder_client='native', encoder_service_endpoint='tcp://compat:40000')
    value = runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert value.endpoint == 'tcp://compat:40000' and not processes
    value.close()


@pytest.mark.parametrize('port', [None, 39000])
def test_managed_base_port_uses_one_coordinator_and_default_keeps_private_ipc(config, processes, port):
    plugin = config(encoder_client='native', encoder_gpu='4,5', encoder_base_port=port)
    value = runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert len(processes) == 1 and value.process is processes[0]
    if port is None:
        assert value.endpoint.startswith('ipc://@ksana-encoder-service-')
    else:
        assert value.endpoint == f'tcp://127.0.0.1:{port}'
    command = processes[0].command
    effective = json.loads(command[-1])
    assert effective['encoder_gpu'] == ['4', '5']
    assert effective['encoder_data_para_size'] == 2
    assert effective['encoder_tensor_para_size'] == effective['encoder_context_para_size'] == 1
    assert effective['endpoint'] == value.client.options['endpoint'] == value.endpoint
    value.close()
    assert processes[0].events == ['terminate', 'wait']


@pytest.mark.parametrize('dimension', ['tensor', 'context'])
def test_managed_runtime_forwards_parallelism(config, processes, dimension):
    plugin = config(encoder_client='native', encoder_gpu='4,5,6,7', encoder_data_para_size=2,
                    **{'encoder_' + dimension + '_para_size': 2})
    value = runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    effective = json.loads(processes[0].command[-1])
    assert effective['encoder_' + dimension + '_para_size'] == 2
    assert effective['encoder_data_para_size'] == 2
    other = 'encoder_context_para_size' if dimension == 'tensor' else 'encoder_tensor_para_size'
    assert effective[other] == 1
    value.close()


@pytest.mark.parametrize('data_size', [None, 4])
def test_managed_runtime_gives_remaining_gpu_dimension_to_edp(config, processes, data_size):
    plugin = config(encoder_client='native', encoder_gpu='0,1,2,3,4,5,6,7',
                    encoder_context_para_size=2, encoder_data_para_size=data_size)
    value = runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    command = processes[0].command
    assert json.loads(command[-1])['encoder_data_para_size'] == 4
    value.close()


@pytest.mark.parametrize('data_size', [0, True, '2', 2.5, 3])
def test_managed_invalid_data_size_is_rejected_before_process_launch(config, processes, data_size):
    plugin = config(encoder_client='native', encoder_gpu='4,5,6,7', encoder_context_para_size=2,
                    encoder_data_para_size=data_size)
    with pytest.raises(ValueError):
        runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert not processes


@pytest.mark.parametrize('gpus,size', [('4,5', None), ('4,5', 0), ('4,5', True), ('4,5', 2.0),
                                       ('4,5,6', 2), ('4,4', 2), (None, 1)])
@pytest.mark.parametrize('dimension', ['tensor', 'context'])
def test_managed_invalid_parallelism_is_rejected_before_process_launch(config, processes, gpus, size, dimension):
    plugin = config(encoder_client='native', encoder_gpu=gpus, **{'encoder_' + dimension + '_para_size': size})
    with pytest.raises(ValueError):
        runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert not processes


def test_managed_invalid_head_partition_is_rejected_before_process_launch(config, processes):
    plugin = config(encoder_client='native', encoder_gpu='4,5,6,7', encoder_context_para_size=4)
    path = Path(plugin.model_dir) / 'config.json'
    model = json.loads(path.read_text())
    model['vision_config']['num_attention_heads'] = 18
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match='attention heads'):
        runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert not processes


def test_external_runtime_does_not_validate_remote_gpu_or_context_configuration(config, processes):
    plugin = config(encoder_client='native', encoder_url=['tcp://external:41000'],
                    encoder_gpu=None, encoder_data_para_size=0, encoder_tensor_para_size=0, encoder_context_para_size=0)
    value = runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert value.process is None and not processes
    value.close()


@pytest.mark.parametrize('urls', [[], ['tcp://one:1', 'tcp://two:2']])
def test_native_does_not_silently_drop_multiple_or_empty_endpoints(config, processes, urls):
    plugin = config(encoder_client='native', encoder_gpu='4,5')
    plugin.encoder_url = urls
    with pytest.raises(ValueError, match='one coordinator URL'):
        runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert not processes


@pytest.mark.parametrize('encoder', [
    {'encoder_client': 'native'}, {'legacy_encoder_option': 1},
    {'encoder_client': 'legacy', 'legacy_encoder_option': 1},
])
@pytest.mark.parametrize('fallback_model_type', [None, 'deepseek_v41', 'hy_v3', 'glm5_next'])
def test_engine_args_reads_yaml_url_and_cli_override(config, monkeypatch, caplog, fallback_model_type, encoder):
    plugin = config(encoder_url=['tcp://yaml:41000'], **encoder)

    def from_pretrained(*_args, **_kwargs):
        if fallback_model_type is not None:
            raise ValueError(fallback_model_type)
        return SimpleNamespace(to_dict=lambda: {'model_type': 'deepseek_v41'})

    tree = ast.parse((PYTHON / 'ksana_llm/arg_utils.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'EngineArgs')
    namespace = dict(argparse=argparse, dataclass=dataclass, os=os, json=json, yaml=yaml,
                     Dict=Dict, List=List, Optional=Optional, update_log_config_from_yaml=lambda _: None,
                     resolve_model_perf_args=lambda *_: (None, None, 'none', False),
                     AutoConfig=SimpleNamespace(from_pretrained=from_pretrained))
    exec(compile(ast.Module(body=[cls], type_ignores=[]), 'arg_utils.py', 'exec'), namespace)
    engine_args = namespace['EngineArgs']
    parsed = engine_args.from_config_file(plugin.config_file)
    assert parsed.config_file == plugin.config_file
    assert parsed.encoder_url == ['tcp://yaml:41000']
    assert not caplog.records
    monkeypatch.setattr(sys, 'argv', ['serving_server.py', '--config_file', plugin.config_file,
                                      '--encoder-url', 'tcp://cli:42000'])
    assert engine_args.from_command_line().encoder_url == ['tcp://cli:42000']


@pytest.mark.parametrize('values,field', [
    ({'max_batch_image': 1}, 'max_batch_image'), ({'output_arena_byte': 1024}, 'output_arena_byte'),
    ({'output_arena_bytes': 1 << 30}, 'output_arena_bytes'),
])
def test_unknown_native_yaml_fields_are_ignored(config, processes, values, field):
    plugin = config(encoder_client='native', encoder_gpu='4', **values)
    value = runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    try:
        assert len(processes) == 1
        assert field not in json.loads(processes[0].command[-1])
        assert value.resolved.max_batch_images == 8
    finally:
        value.close()


def test_misspelled_native_selector_does_not_select_native(config, processes, caplog):
    plugin = config(encoder_clinet='native', encoder_gpu='4')
    assert runtime.EncoderRuntime.from_config(plugin, native_class=Client) is None
    assert not caplog.records
    assert not processes


@pytest.mark.parametrize('selector', [None, 'legacy', 'native'])
def test_native_config_construction_ignores_unknown_fields(config, selector):
    plugin = config()
    values = {'legacy_encoder_option': 1}
    if selector is not None:
        values['encoder_client'] = selector
    parsed = EncoderConfig.from_values(plugin.model_dir, 'ipc://@test', ('4',), values)
    assert parsed.model == plugin.model_dir
    assert parsed.encoder_gpu == ('4',)


@pytest.mark.parametrize('size', [None, True, '1', float('nan'), float('inf')])
def test_invalid_cache_size_fails_before_launch(config, processes, size):
    plugin = config(encoder_client='native', encoder_gpu='4')
    plugin.embedding_store_bytes = size
    with pytest.raises(ValueError, match='embedding_store_bytes'):
        runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    assert not processes


def load_server(monkeypatch, plugin, *, encoder_gpu=None, visible=None, parent_bootstrap=False,
                option='--config_file'):
    for name, value in (('ENCODER_GPU', encoder_gpu), ('CUDA_VISIBLE_DEVICES', visible),
                        ('XPU_VISIBLE_DEVICES', None), ('KSANA_ENCODER_VISIBLE_DEVICES', None)):
        # 先 setenv 记录原值，保证被测代码写入的环境变量在用例结束后恢复。
        monkeypatch.setenv(name, value or '')
        if value is None:
            monkeypatch.delenv(name)
    document = yaml.safe_load(Path(plugin.config_file).read_text())
    document['setting']['multimodal']['llm_gpu'] = 'llm-bootstrap-device'
    Path(plugin.config_file).write_text(yaml.safe_dump(document))
    monkeypatch.setattr(sys, 'argv', ['encoder_server.py', option, plugin.config_file,
                                      '--host', '192.0.2.1', '--port', '43000'])
    utils_spec = importlib.util.spec_from_file_location('encoder_startup_utils_test', PYTHON / 'ksana_encoder/utils.py')
    utils = importlib.util.module_from_spec(utils_spec)
    utils_spec.loader.exec_module(utils)
    monkeypatch.setattr(utils, '_configure_visible_devices',
                        lambda devices: os.environ.__setitem__('CUDA_VISIBLE_DEVICES', str(devices)))
    monkeypatch.setitem(sys.modules, 'ksana_encoder.utils', utils)
    args = SimpleNamespace(config_file=plugin.config_file, model_dir=plugin.model_dir, host='192.0.2.1', port=43000)
    stub_args = ModuleType('ksana_llm.arg_utils')
    stub_args.EngineArgs = SimpleNamespace(from_command_line=lambda: args)
    stub_plugin = ModuleType('ksana_llm.ksana_plugin')
    stub_plugin.KsanaPlugin = object
    zero_copy = ModuleType('ksana_encoder.zmq_zero_copy')
    for name in ('recv_zero_copy_router', 'send_zero_copy_router', 'mark_stream_intermediate', 'mark_stream_final'):
        setattr(zero_copy, name, lambda *_: None)
    for name, module in (('ksana_llm', ModuleType('ksana_llm')), ('ksana_llm.arg_utils', stub_args),
                         ('ksana_llm.ksana_plugin', stub_plugin), ('ksana_encoder.zmq_zero_copy', zero_copy)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, 'ksana_encoder.plugin_server', raising=False)
    if parent_bootstrap:
        # python -m ksana_llm.ksana_encoder.encoder_server imports its parent first.
        monkeypatch.setitem(sys.modules, 'ksana_llm.ksana_encoder.utils', utils)
        utils.pre_configure_cuda()
    original_import = builtins.__import__

    def bootstrap(name, *args, **kwargs):
        if name.split('.')[0] == 'ksana_llm':
            utils.pre_configure_cuda()
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', bootstrap)
    spec = importlib.util.spec_from_file_location(
        'encoder_startup_server_test', PYTHON / 'ksana_encoder/encoder_server.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture_run(monkeypatch):
    calls = []
    monkeypatch.setattr(service, 'run', calls.append)
    return calls


@pytest.mark.parametrize('configured,encoder_gpu,visible,expected', [
    ('4, 5', '7', '6', '4,5'), (None, '5', '4', '5'), (None, None, '4,5', '4,5'),
])
def test_original_server_native_entry_uses_own_gpus_before_bootstrap(config, monkeypatch,
                                                                     configured, encoder_gpu, visible, expected):
    context_size = 2 if len(expected.split(',')) == 2 else 1
    plugin = config(encoder_client='native', encoder_gpu=configured, encoder_tensor_para_size=1,
                    encoder_context_para_size=context_size, cpu_workers=3,
                    max_batch_images=7, max_batch_patches=12345)
    server = load_server(monkeypatch, plugin, encoder_gpu=encoder_gpu, visible=visible)
    calls = capture_run(monkeypatch)
    # native 路径不能导入插件编码服务。
    monkeypatch.setitem(sys.modules, 'ksana_encoder.plugin_server', None)
    server.main()
    effective, = calls
    model, endpoint, gpus, values = effective.model, effective.endpoint, list(effective.encoder_gpu), vars(effective)
    assert (model, endpoint, gpus) == (plugin.model_dir, 'tcp://192.0.2.1:43000', expected.split(','))
    assert {key: values[key] for key in ('cpu_workers', 'max_batch_images', 'max_batch_patches',
                                         'encoder_tensor_para_size', 'encoder_context_para_size')} == {
        'cpu_workers': 3, 'max_batch_images': 7, 'max_batch_patches': 12345,
        'encoder_tensor_para_size': 1, 'encoder_context_para_size': context_size}


@pytest.mark.parametrize('data_size', [None, 2])
def test_original_server_forwards_explicit_data_size(config, monkeypatch, data_size):
    plugin = config(encoder_client='native', encoder_gpu='4,5,6,7',
                    encoder_context_para_size=2, encoder_data_para_size=data_size)
    server = load_server(monkeypatch, plugin)
    calls = capture_run(monkeypatch)
    server.main()
    effective, = calls
    values = vars(effective)
    assert values['encoder_data_para_size'] == 2


def test_native_server_does_not_default_to_all_visible_hardware(config, monkeypatch):
    server = load_server(monkeypatch, config(encoder_client='native'))
    with pytest.raises(ValueError, match='encoder_gpu or explicit visible devices'):
        server.main()


def test_installed_module_keeps_original_visible_devices_after_parent_bootstrap(config, monkeypatch):
    server = load_server(monkeypatch, config(encoder_client='native'), visible='4,5', parent_bootstrap=True)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'llm-bootstrap-device'
    calls = capture_run(monkeypatch)
    server.main()
    effective, = calls
    gpus = list(effective.encoder_gpu)
    assert gpus == ['4', '5']


def start_plugin_server(monkeypatch, server):
    """经入口启动插件编码服务，记录启动时的可见设备。"""
    import ksana_encoder.plugin_server as plugin_server
    events = []
    monkeypatch.setattr(service, 'run', lambda *_: pytest.fail('plugin server protocol must stay unchanged'))
    monkeypatch.setattr(plugin_server, 'EncoderServer', lambda **_: SimpleNamespace(
        run=lambda: events.append(os.environ['CUDA_VISIBLE_DEVICES'])))
    server.main()
    return events


@pytest.mark.parametrize('option', ['--config_file', '--config'])
def test_original_server_keeps_plugin_protocol_without_native_selection(config, monkeypatch, option):
    server = load_server(monkeypatch, config(), encoder_gpu='7', visible='5', option=option)
    assert start_plugin_server(monkeypatch, server) == ['7']


def test_entry_selects_native_with_config_alias(config, monkeypatch):
    server = load_server(monkeypatch, config(encoder_client='native', encoder_gpu='4'), option='--config')
    calls = capture_run(monkeypatch)
    server.main()
    assert [list(effective.encoder_gpu) for effective in calls] == [['4']]


def test_entry_import_does_not_load_backend(tmp_path):
    backends = "{'torch', 'ksana_llm', 'ksana_encoder.plugin_server', 'ksana_encoder.service'}"
    code = f"import sys, ksana_encoder.encoder_server; loaded = {backends} & set(sys.modules); assert not loaded"
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True, text=True, timeout=20,
                            env=dict(os.environ, PYTHONPATH=str(PYTHON), PYTHONDONTWRITEBYTECODE='1'))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('enabled', [None, False, True])
def test_original_server_forwards_fast_image_decode(config, monkeypatch, enabled):
    settings = dict(encoder_client='native', encoder_gpu='4')
    if enabled is not None:
        settings['enable_fast_image_decode'] = enabled
    plugin = config(**settings)
    server = load_server(monkeypatch, plugin)
    calls = capture_run(monkeypatch)
    server.main()
    effective, = calls
    values = vars(effective)
    assert bool(values.get('enable_fast_image_decode', False)) == (enabled is True)
    assert EncoderConfig.from_values(plugin.model_dir, 'unused', ('4',),
                                     values).enable_fast_image_decode == (enabled is True)


@pytest.mark.parametrize('data_size', [None, 2])
@pytest.mark.parametrize('fast_decode', [False, True])
def test_delegated_main_uses_existing_signal_and_stop_lifecycle(monkeypatch, data_size, fast_decode):
    events, handlers = [], {}

    def create(*args, **kwargs):
        events.append((args, kwargs))
        return SimpleNamespace(run=lambda: events.append('run'), stop=lambda: events.append('stop'))
    monkeypatch.setattr(service, 'EncoderService', create)
    monkeypatch.setattr(service, 'update_log_config', lambda: None)
    monkeypatch.setattr(service.signal, 'signal', lambda number, handler: handlers.update({number: handler}))
    arguments = ['--model', '/configured/model', '--endpoint', 'tcp://127.0.0.1:43000', '--gpus', '4,5']
    if data_size is not None:
        arguments.extend(('--encoder-data-para-size', str(data_size)))
    if fast_decode:
        arguments.append('--enable-fast-image-decode')
    service.main(arguments)
    args, options = events[0]
    assert args == ('/configured/model', 'tcp://127.0.0.1:43000', ('4', '5'))
    assert options['cpu_workers'] == 8 and options['max_batch_images'] == 8
    assert options['max_batch_patches'] == 32768
    assert options['encoder_data_para_size'] == 2
    assert options['enable_fast_image_decode'] == fast_decode
    assert events[-1] == 'run' and set(handlers) == {signal.SIGTERM, signal.SIGINT}
    for handler in handlers.values():
        handler(None, None)
    assert events[-2:] == ['stop', 'stop']


@pytest.mark.parametrize('data_size', [None, 2, 1])
def test_service_cli_resolves_or_validates_data_size(config, monkeypatch, data_size):
    plugin = config()
    plans = []

    def run(value):
        plans.append(value.parallel)
        value.cpu.shutdown(wait=True)
        os.close(value.wake_read)
        os.close(value.wake_write)

    monkeypatch.setattr(service.EncoderService, 'run', run)
    monkeypatch.setattr(service, 'update_log_config', lambda: None)
    monkeypatch.setattr(service.signal, 'signal', lambda *_: None)
    arguments = ['--model', plugin.model_dir, '--endpoint', 'not-opened', '--gpus', '4,5,6,7',
                 '--encoder-context-para-size', '2']
    if data_size is not None:
        arguments.extend(('--encoder-data-para-size', str(data_size)))
    if data_size == 1:
        with pytest.raises(ValueError, match=r'GPU count = D \* T \* C'):
            service.main(arguments)
        assert not plans
    else:
        service.main(arguments)
        assert len(plans) == 1 and plans[0].replicas == 2 and plans[0].context_size == 2


@pytest.mark.parametrize('layout', ['source', 'wheel'])
@pytest.mark.parametrize('tensor_size,context_size', [(1, 1), (1, 2), (2, 1)])
@pytest.mark.parametrize('avoid_record_streams', [None, '0'])
@pytest.mark.parametrize('kunlun', [False, True])
def test_actor_launch_environment_resolves_module_in_a_fresh_process(tmp_path, monkeypatch, layout,
                                                                     tensor_size, context_size, avoid_record_streams,
                                                                     kunlun):
    from ksana_encoder.config import resolve_parallelism
    monkeypatch.setattr(ksana_encoder.utils, '_is_xpu_platform', lambda: kunlun)
    inherited = tmp_path / 'site'
    inherited.mkdir()
    root = tmp_path / 'source/python' if layout == 'source' else inherited / 'ksana_llm'
    package = root / 'ksana_encoder'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    for name in ('worker.py', 'model.py', 'status.py'):
        (package / name).write_text((PYTHON / 'ksana_encoder' / name).read_text())
    monkeypatch.setenv('PYTHONPATH', str(inherited))
    variable = 'TORCH_NCCL_AVOID_RECORD_STREAMS'
    if avoid_record_streams is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, avoid_record_streams)
    parent_environment = dict(os.environ)
    tree = ast.parse(Path(service.__file__).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'EncoderService')
    run = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    loop = next(node for node in ast.walk(run) if isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == 'enumerate' and isinstance(node.iter.args[0], ast.Attribute)
                and node.iter.args[0].attr == 'gpus')
    captured = []
    group_size = tensor_size * context_size
    gpus = ('4', '5', '6', '7') if group_size > 1 else ('5',)
    parallel = resolve_parallelism(gpus, tensor_size=tensor_size, context_size=context_size)
    namespace = dict(os=os, sys=sys, Path=Path, __file__=str(package / 'service.py'),
                     __package__='ksana_encoder', back_endpoint='ipc://not-connected',
                     self=SimpleNamespace(gpus=gpus, parallel=parallel,
                                          model=str(tmp_path / 'model'), processes=[],
                                          resolved=SimpleNamespace(plugin_name='', plugin_dir=None)),
                     rendezvous=SimpleNamespace(name=str(tmp_path / 'rendezvous')) if group_size > 1 else None,
                     subprocess=SimpleNamespace(Popen=lambda command, env: captured.append((command, env))))
    exec(compile(ast.Module(body=[loop], type_ignores=[]), 'service.py', 'exec'), namespace)
    assert dict(os.environ) == parent_environment
    for rank, (command, environment) in enumerate(captured):
        replica = rank // group_size
        mask = ','.join(gpus[member] for member in parallel.ranks(replica))
        assert environment['CUDA_VISIBLE_DEVICES'] == environment['ENCODER_GPU'] == mask
        if kunlun:
            assert environment['XPU_VISIBLE_DEVICES'] == mask
        expected = '1' if group_size > 1 and avoid_record_streams is None else avoid_record_streams
        assert environment.get(variable) == expected
        if group_size > 1:
            assert command[command.index('--local-rank') + 1] == str(rank % group_size)
            assert command[command.index('--tensor-size') + 1] == str(tensor_size)
            assert command[command.index('--context-size') + 1] == str(context_size)
            assert command[command.index('--init-method') + 1] == f'file://{tmp_path}/rendezvous/group-{replica}'
        else:
            assert '--init-method' not in command and '--context-size' not in command
    command, environment = captured[0]
    # -S prevents installed modules or a parent-process alias from masking discovery bugs.
    command = [command[0], '-S', *command[1:], '--help']
    original = subprocess.run(command, cwd=tmp_path, env=dict(environment, PYTHONPATH=str(inherited)),
                              text=True, capture_output=True)
    assert original.returncode != 0 and 'No module named' in original.stderr
    child = subprocess.run(command, cwd=tmp_path, env=environment, text=True, capture_output=True)
    assert child.returncode == 0, child.stderr
    assert '--local-rank' in child.stdout and '--tensor-size' in child.stdout
    assert environment['PYTHONPATH'].split(os.pathsep) == [str(root), str(inherited)]


@pytest.mark.parametrize('native', [False, True])
def test_runtime_selection_reads_yaml_once(config, monkeypatch, native):
    plugin = config(encoder_client='native' if native else 'legacy',
                    encoder_url=['ipc://@external'])
    reads = []
    original_open = builtins.open

    def track_open(file, *args, **kwargs):
        if os.fspath(file) == plugin.config_file:
            reads.append(file)
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', track_open)
    value = runtime.EncoderRuntime.from_config(plugin, native_class=Client)
    try:
        assert reads == [plugin.config_file]
        assert (value is not None) is native
    finally:
        if value is not None:
            value.close()


def test_server_rejects_invalid_fallback_gpu_layout_before_run(config, monkeypatch):
    server = load_server(monkeypatch, config(encoder_client='native', encoder_context_para_size=2),
                         encoder_gpu='5')
    monkeypatch.setattr(service, 'run', lambda *_: pytest.fail('invalid layout reached service'))
    with pytest.raises(ValueError, match='group size must divide'):
        server.main()


@pytest.mark.parametrize('layout', ['source', 'wheel'])
def test_native_script_entry_starts_without_engine_parent(tmp_path, layout):
    root = PYTHON
    if layout == 'wheel':
        root = tmp_path / 'site/ksana_llm'
        root.mkdir(parents=True)
        (root / '__init__.py').write_text("raise AssertionError('Engine parent was imported')")
        for name in ('ksana_encoder', 'utilize'):
            shutil.copytree(PYTHON / name, root / name, ignore=shutil.ignore_patterns('__pycache__'))
    result = subprocess.run([sys.executable, str(root / 'ksana_encoder/encoder_server.py'),
                             '--config-json', '{}', '--help'], cwd=tmp_path,
                            env=dict(os.environ, PYTHONPATH='', CUDA_VISIBLE_DEVICES='',
                                     PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'Native Encoder CPU coordinator' in result.stdout and '--config-json' in result.stdout
