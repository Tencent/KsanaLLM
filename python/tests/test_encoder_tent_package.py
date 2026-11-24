# Copyright 2026 Tencent Inc. All rights reserved.
"""CPU-only extension-layout and raw Python callback contracts."""
import ast
import os
import shutil
import subprocess
import sys
import sysconfig
from distutils.file_util import copy_file
from pathlib import Path
from types import SimpleNamespace

import pytest

PYTHON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON))


def test_shmem_output_imports_neither_sdk_nor_engine():
    subprocess.run([sys.executable, '-c',
                    "import sys; import ksana_encoder.worker; "
                    "assert not any(n == 'tent' or n.endswith('.tent') for n in sys.modules); "
                    "assert 'ksana_llm' not in sys.modules and 'torch' not in sys.modules"], cwd=PYTHON, check=True)


@pytest.fixture
def binding(tmp_path):
    source = tmp_path / 'tent.c'
    source.write_text('#include <Python.h>\n'
                      'static struct PyModuleDef module = {PyModuleDef_HEAD_INIT,"tent",0,-1,0};\n'
                      'PyMODINIT_FUNC PyInit_tent(void) {return PyModule_Create(&module);}\n')
    target = tmp_path / ('tent' + sysconfig.get_config_var('EXT_SUFFIX'))
    subprocess.run(['cc', '-shared', '-fPIC', '-I' + sysconfig.get_path('include'), str(source), '-o', str(target)],
                   check=True)
    return target


@pytest.mark.parametrize('layout', ['wheel', 'source'])
def test_fresh_process_loads_private_current_abi_binding_without_global_tent(tmp_path, binding, layout):
    package = tmp_path / 'site/ksana_llm'
    encoder = package / 'ksana_encoder'
    encoder.mkdir(parents=True)
    (encoder / '__init__.py').write_text('')
    for name in ('worker.py', 'model.py', 'status.py'):
        shutil.copyfile(PYTHON / 'ksana_encoder' / name, encoder / name)
    libraries = (package / 'lib') if layout == 'wheel' else tmp_path / 'build/lib'
    libraries.mkdir(parents=True)
    shutil.copyfile(binding, libraries / binding.name)
    # A stale artifact in the same directory cannot satisfy the lookup.
    (libraries / 'tent.cpython-37m-x86_64-linux-gnu.so').write_bytes(b'not this ABI')
    if layout == 'source':
        (libraries / 'libtorch_serving.py').write_text('raise AssertionError("finder must not import Engine")')
    script = ('import sys; from ksana_encoder.worker import load_tent; '
              'module=load_tent(); assert module is load_tent(); '
              'assert module.__name__ == "ksana_encoder.tent"; '
              'assert "tent" not in sys.modules and "ksana_llm" not in sys.modules; '
              f'assert module.__file__ == {str(libraries / binding.name)!r}')
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join([str(package), str(libraries)]))
    subprocess.run([sys.executable, '-c', script], cwd=tmp_path, env=environment, check=True)


def setup_functions(*names):
    tree = ast.parse((PYTHON.parent / 'setup.py').read_text())
    namespace = dict(pathlib=__import__('pathlib'), sysconfig=sysconfig)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'setup.py', 'exec'), namespace)
    return namespace


def test_manifest_requires_selected_abi_and_missing_files_fail(tmp_path, binding):
    read = setup_functions('_read_mooncake_runtime_paths')['_read_mooncake_runtime_paths']
    assert read(tmp_path) == []
    with pytest.raises(FileNotFoundError, match='manifest is missing'):
        read(tmp_path, require_tent=True)
    runtime = tmp_path / 'libasio.so'
    runtime.write_bytes(b'same-pin-runtime')
    manifest = tmp_path / 'mooncake_runtime_paths.txt'
    manifest.write_text(str(runtime) + '\n')
    with pytest.raises(FileNotFoundError, match='this Python'):
        read(tmp_path, require_tent=True)
    manifest.write_text(str(runtime) + '\n' + str(binding) + '\n')
    assert read(tmp_path, require_tent=True) == [runtime, binding]
    runtime.unlink()
    with pytest.raises(FileNotFoundError, match='artifact is missing'):
        read(tmp_path, require_tent=True)


def test_bin_manifest_selects_configured_kunlun_abi_over_stale_store(tmp_path):
    namespace = setup_functions('_read_mooncake_bin_paths')
    bin_names = ('mooncake_master', 'mooncake_client')
    selected = tmp_path / 'third_party/build/mooncake_store_kunlun_abi1/mooncake-store/src'
    stale = tmp_path / 'third_party/build/mooncake_store_kunlun/mooncake-store/src'
    for directory in (selected, stale):
        directory.mkdir(parents=True)
        for name in bin_names:
            (directory / name).write_bytes(directory.name.encode())
    paths = [selected / name for name in bin_names]
    (tmp_path / 'mooncake_bin_paths.txt').write_text(''.join(str(path) + '\n' for path in paths))
    assert namespace['_read_mooncake_bin_paths'](tmp_path) == paths


@pytest.mark.parametrize('manifest_content', [None, '', '  \n'])
def test_bin_manifest_absent_or_empty_ignores_stale_stores(tmp_path, manifest_content):
    read = setup_functions('_read_mooncake_bin_paths')['_read_mooncake_bin_paths']
    for store in ('mooncake_store', 'mooncake_store_kunlun', 'mooncake_store_kunlun_abi0',
                  'mooncake_store_kunlun_abi1'):
        directory = tmp_path / 'third_party/build' / store / 'mooncake-store/src'
        directory.mkdir(parents=True)
        (directory / 'mooncake_master').write_bytes(b'stale')
    if manifest_content is not None:
        (tmp_path / 'mooncake_bin_paths.txt').write_text(manifest_content)
    assert read(tmp_path) == []


@pytest.mark.parametrize('encoder,store', [(True, False), (False, True)])
def test_setup_copies_exact_manifest_without_store_layout_dependency(tmp_path, binding, encoder, store):
    namespace = setup_functions('_read_mooncake_runtime_paths', '_read_mooncake_bin_paths')
    namespace.update(copy_file=copy_file, shutil=shutil, os=os)
    tree = ast.parse((PYTHON.parent / 'setup.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'BuildExt')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'copy_built_libraries')
    exec(compile(ast.Module(body=[method], type_ignores=[]), 'setup.py', 'exec'), namespace)
    build = tmp_path / 'build'
    libraries = build / 'lib'
    libraries.mkdir(parents=True)
    artifacts = []
    for name in ['libasio.so', 'libtent_metrics.so'] + (['libetcd_wrapper.so'] if store else []):
        path = libraries / name
        path.write_bytes(name.encode())
        artifacts.append(path)
    if encoder:
        path = libraries / binding.name
        shutil.copyfile(binding, path)
        artifacts.append(path)
    (build / 'mooncake_runtime_paths.txt').write_text(''.join(str(path) + '\n' for path in artifacts))
    # Stale modules from another Python/disabled feature must never enter a wheel.
    (libraries / 'tent.cpython-37m-x86_64-linux-gnu.so').write_bytes(b'stale')
    output = tmp_path / 'wheel'
    namespace['copy_built_libraries'](SimpleNamespace(inplace=False), output / 'unused', build, tmp_path,
                                      [], {}, with_encoder_tent=encoder)
    packaged = output / 'ksana_llm/lib'
    assert {p.name for p in packaged.iterdir()} == {p.name for p in artifacts}
    for path in artifacts:
        assert (packaged / path.name).read_bytes() == path.read_bytes()
    assert not (tmp_path / 'python/lib').exists()


@pytest.mark.parametrize('with_cuda', [False, True])
def test_python_copier_excludes_deleted_module_bytecode_and_keeps_source_resources(tmp_path, with_cuda):
    """验证打包携带源码资源，且 XGrammar builder 无需构建 checkout 即可加载。"""
    tree = ast.parse((PYTHON.parent / 'setup.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'BuildExt')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'copy_python_files_and_dirs')
    recorder = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                    and node.name == '_cmake_recorded_triton_kernel_dir')
    recorder.decorator_list = []
    namespace = dict(shutil=shutil, copy_file=copy_file, pathlib=__import__('pathlib'))
    exec(compile(ast.Module(body=[method, recorder], type_ignores=[]), 'setup.py', 'exec'), namespace)
    source, build, output = tmp_path / 'source', tmp_path / 'build', tmp_path / 'output'
    directories = ['weight_map', 'ksana_plugin', 'simple_router', 'openaiapi', 'utilize',
                   'ksana_encoder', '3rdparty']
    for name in directories:
        directory = source / 'python' / name
        (directory / '__pycache__').mkdir(parents=True)
        (directory / '__init__.py').write_text('# current source')
        (directory / '__pycache__/router_encoder.cpython-310.pyc').write_bytes(b'deleted module')
        (directory / 'embedding_transfer.pyc').write_bytes(b'deleted module')
        (directory / 'resource.json').write_text('{}')
    for path in ['python/serving_server.py', 'python/serving_generate_client.py',
                 'python/serving_forward_client.py', 'python/request_id.py', 'tools/gen_engram_meta.py',
                 'examples/ksana_llm.yaml', 'python/utilize/yaml_env_override.py']:
        destination = source / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text('# fixture')
    vendored = PYTHON / '3rdparty/Xgrammar'
    shutil.copytree(vendored, source / 'python/3rdparty/Xgrammar',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(PYTHON / 'openaiapi/_xgrammar', source / 'python/openaiapi/_xgrammar',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    kernels = source / '3rdparty/LLM_kernels/csrc/kernels/nvidia/others'
    for name in ['tensorrt-llm/dev/deep_gemm', 'humming/include/humming', 'humming/jit']:
        (kernels / name).mkdir(parents=True)
    (kernels / 'humming/jit/humming_tool.py').write_text('# fixture')
    (source / 'LICENSE').write_text('license')
    cubins = build / 'triton'
    cubins.mkdir(parents=True)
    (cubins / 'kernel.cubin').write_bytes(b'kernel')
    (build / 'triton_kernel_path.txt').write_text(str(cubins))
    copier = SimpleNamespace(_cmake_recorded_triton_kernel_dir=namespace['_cmake_recorded_triton_kernel_dir'])
    namespace['copy_python_files_and_dirs'](copier, output / 'unused', build, source, [], {},
                                            with_cuda=with_cuda)
    if with_cuda:
        assert (output / 'ksana_llm/licenses/LICENSE').read_text() == 'license'
        assert not (output / 'ksana_llm/lib/libksana_vision_kernels.so').exists()
    for name in directories:
        directory = output / 'ksana_llm' / name
        assert (directory / '__init__.py').is_file() and (directory / 'resource.json').read_text() == '{}'
        assert not list(directory.rglob('*.pyc')) and not (directory / '__pycache__').exists()
    package = output / 'ksana_llm'
    modules = ['structural_tag.py', 'openai_tool_call_schema.py', 'builtin_structural_tag.py']
    for name in modules + ['LICENSE']:
        assert (package / '3rdparty/Xgrammar' / name).read_bytes() == (vendored / name).read_bytes()
    assert all(not (package / 'openaiapi/_xgrammar' / name).exists() for name in modules)
    script = (
        'import sys\nfrom pathlib import Path\n'
        f'sys.path.insert(0, {str(output)!r})\n'
        'from ksana_llm.openaiapi import _xgrammar as builder\n'
        f'assert builder.VENDORED_DIR == Path({str(package / "3rdparty/Xgrammar")!r})\n'
        'tag = builder.get_model_structural_tag("deepseek_v4", reasoning=False)\n'
        'assert isinstance(tag, builder.StructuralTag)\n'
        'assert "xgrammar" not in sys.modules'
    )
    subprocess.run([sys.executable, '-B', '-c', script], cwd=tmp_path, check=True)
    (package / '3rdparty/Xgrammar/structural_tag.py').unlink()
    missing = subprocess.run([sys.executable, '-B', '-c', script], cwd=tmp_path,
                             capture_output=True, text=True, check=False)
    assert missing.returncode != 0
    assert 'ImportError: Vendored XGrammar module is missing:' in missing.stderr
    assert 'python/3rdparty/Xgrammar must ship with KsanaLLM.' in missing.stderr


@pytest.mark.parametrize('cuda,glibc,explicit,expected', [
    (True, True, None, False), (True, False, None, False), (False, True, None, False),
    (True, True, False, False), (True, False, True, None),
])
def test_cmake_tent_default_respects_capability_and_explicit_choice(tmp_path, cuda, glibc, explicit, expected):
    """使用真实 CMake 配置片段验证默认能力和显式 ON/OFF。"""
    source = (PYTHON.parent / 'csrc/CMakeLists.txt').read_text()
    source = source[source.index('include(CheckCXXSourceCompiles)'):source.index('# One provisioning file')]
    project = tmp_path / 'CMakeLists.txt'
    project.write_text('cmake_minimum_required(VERSION 3.20)\nproject(EncoderTentConfig LANGUAGES CXX)\n' + source)
    command = ['cmake', '-S', str(tmp_path), '-B', str(tmp_path / 'build'),
               f'-DWITH_CUDA={"ON" if cuda else "OFF"}',
               f'-D_KLLM_PD_V2_GLIBC_OK={"TRUE" if glibc else "FALSE"}', '-DENABLE_PD_V2_MOONCAKE=OFF']
    if explicit is not None:
        command.append(f'-DWITH_ENCODER_TENT={"ON" if explicit else "OFF"}')
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if expected is None:
        assert result.returncode != 0 and 'WITH_ENCODER_TENT requires glibc' in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        cache = (tmp_path / 'build/CMakeCache.txt').read_text().splitlines()
        assert f'WITH_ENCODER_TENT:BOOL={"ON" if expected else "OFF"}' in cache


@pytest.mark.parametrize('enabled', [False, True])
def test_setup_packaging_uses_final_cmake_tent_choice(tmp_path, monkeypatch, enabled):
    """打包依据 CMake 结果，setup 不覆盖用户的 TENT 选项。"""
    tree = ast.parse((PYTHON.parent / 'setup.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'BuildExt')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'build_cmake')
    namespace = dict(pathlib=__import__('pathlib'), os=os, sys=sys, shlex=__import__('shlex'), SM_ARCHS='90a',
                     is_run_on_npu_device=lambda: False, is_run_on_kunlun_device=lambda: False)
    exec(compile(ast.Module(body=[method], type_ignores=[]), 'setup.py', 'exec'), namespace)
    (tmp_path / 'csrc/endpoints/wrapper').mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CMAKE_ARGS', f'-DWITH_ENCODER_TENT={"ON" if enabled else "OFF"}')
    commands, copied = [], []

    def spawn(command):
        commands.append(command)
        if command[0] == 'cmake' and '--build' not in command:
            Path('CMakeCache.txt').write_text(f'WITH_ENCODER_TENT:BOOL={"ON" if enabled else "OFF"}\n')

    build = SimpleNamespace(build_temp=str(tmp_path / 'build'), debug=False, dry_run=False, spawn=spawn,
                            get_ext_fullpath=lambda _: str(tmp_path / 'wheel/libtorch_serving.so'),
                            copy_built_libraries=lambda *args, **kwargs: copied.append(kwargs['with_encoder_tent']),
                            copy_python_files_and_dirs=lambda *args, **kwargs: None)
    namespace['build_cmake'](build, SimpleNamespace(name='torch_serving'))
    assert copied == [enabled]
    assert [arg for arg in commands[0] if arg.startswith('-DWITH_ENCODER_TENT=')] == [
        f'-DWITH_ENCODER_TENT={"ON" if enabled else "OFF"}']
