# Copyright 2026 Tencent Inc.  All rights reserved.

"""XGrammar structural-tag builder API, loaded from the vendored copy.

KsanaLLM links XGrammar's C++ runtime directly into ``libtorch_serving.so``,
so the serving process must not import the upstream ``xgrammar`` wheel: that
would load a second copy of the runtime next to the one already exported
with ``RTLD_GLOBAL`` and corrupt the heap. The model structural-tag builders
themselves are pure Python (``pydantic`` only), so KsanaLLM vendors them
from the pinned XGrammar tag under ``python/3rdparty/Xgrammar`` and loads
them here as ``openaiapi._xgrammar.<module>``. Their relative imports
resolve inside this package, which is why they are loaded by file path
instead of being imported from ``3rdparty`` (not a valid package name).

Do not add model templates here. See ``python/3rdparty/Xgrammar/README.md``
for the pinned version and the upgrade procedure.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

VENDORED_MODULES = (
    "structural_tag",
    "openai_tool_call_schema",
    "builtin_structural_tag",
)

# python/3rdparty/Xgrammar in the source tree; ksana_llm/3rdparty/Xgrammar in
# a wheel, where setup.py copies both python/openaiapi and python/3rdparty.
VENDORED_DIR = Path(__file__).resolve().parents[2] / "3rdparty" / "Xgrammar"


def _load_vendored_module(name: str) -> ModuleType:
    qualified_name = f"{__name__}.{name}"
    existing = sys.modules.get(qualified_name)
    if existing is not None:
        return existing
    path = VENDORED_DIR / f"{name}.py"
    if not path.is_file():
        raise ImportError(
            f"Vendored XGrammar module is missing: {path}. "
            "python/3rdparty/Xgrammar must ship with KsanaLLM.")
    spec = importlib.util.spec_from_file_location(qualified_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法创建 XGrammar 模块加载器：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified_name] = module
    spec.loader.exec_module(module)
    return module


for _module_name in VENDORED_MODULES:
    _load_vendored_module(_module_name)

from .builtin_structural_tag import get_model_structural_tag, normalize_tool_choice  # noqa: E402
from .structural_tag import StructuralTag  # noqa: E402


__all__ = ["StructuralTag", "get_model_structural_tag", "normalize_tool_choice"]
