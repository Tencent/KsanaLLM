# Copyright 2026 Tencent Inc. All rights reserved.

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


def load_kimi_plugin():
    name = "_kimi_k25_plugin_test"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[2] / "ksana_plugin/kimi_k25/ksana_plugin.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


class PythonInput:
    """Native request shape needed by CPU plugin/engine boundary tests."""

    def __init__(self):
        self.input_tokens = []
        self.sampling_config = SimpleNamespace()
        self.input_refit_embedding = SimpleNamespace(pos=[], embeddings=[])


def load_engine_modules(monkeypatch):
    """Load real Python boundaries without executing the native package initializer."""
    native = ModuleType("libtorch_serving")
    native.KsanaPythonInput = PythonInput
    native.KsanaPythonOutput = SimpleNamespace
    native.StreamingIterator = SimpleNamespace
    monkeypatch.setitem(sys.modules, "libtorch_serving", native)

    package_name = "_ksana_multimodal_cpu"
    package = ModuleType(package_name)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "ksana_llm")]
    monkeypatch.setitem(sys.modules, package_name, package)
    plugin_module = importlib.import_module(f"{package_name}.ksana_plugin")
    engine_module = importlib.import_module(f"{package_name}.ksana_engine")
    return plugin_module, engine_module, package_name
