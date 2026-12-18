# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

import os
import sys

# When installed from a wheel (package lives under site-packages / dist-packages),
# auto-point the kernel-data env vars at the bundled copies inside the package
# directory. Source-tree dev (cmake/make build + `python python/serving_server.py`)
# loads from the repo, so this block is skipped and the existing env/compile-time
# /__FILE__ resolution paths apply. setdefault preserves any explicit user override.
_pkg_dir = os.path.dirname(os.path.abspath(__file__))
if "site-packages" in _pkg_dir or "dist-packages" in _pkg_dir:
    print(f"[ksana_llm] wheel install detected, setting kernel data env vars to {_pkg_dir}",
          file=sys.stderr, flush=True)
    for _var in ("KSANA_TRITON_KERNEL_PATH", "DEEPGEMM_INCLUDE_DIR",
                 "KSANA_HUMMING_BASE_DIR", "HUMMING_INCLUDE_DIR"):
        os.environ.setdefault(_var, _pkg_dir)

# Ensure torch is imported (lazily loaded) before libtorch_serving.so. Under
# `python -m ksana_llm.serving_server`, runpy imports this package BEFORE the
# serving_server.py body runs, so torch hasn't been imported yet. Loading the
# extension with RTLD_NOW then fails resolving libtorch_cuda.so symbols (e.g.
# ncclCommResume) against an unmatched system libnccl. Importing torch first
# lets libtorch_cuda.so load with lazy binding, sidestepping the issue.
# pre_configure_cuda() must run before torch (it reads --config_file from
# sys.argv to set CUDA_VISIBLE_DEVICES for embedded-encoder mode; no-op when
# no config_file is present, so other entry points are unaffected).
# ksana_encoder lives at top level in source-tree dev (python/ksana_encoder)
# but as a ksana_llm subpackage in wheel installs (ksana_llm/ksana_encoder);
# try both so this works in either layout.
# TODO(jinxcwu) 当前源码树排布与whl打包排查差异很大,需要统一修改
try:
    from ksana_llm.ksana_encoder.utils import pre_configure_cuda
except ImportError:
    from ksana_encoder.utils import pre_configure_cuda
pre_configure_cuda()
import torch

# Load library path.
sys.path.append(os.path.abspath("./lib"))

# Point the native triton kernel loader at the wheel-bundled kernels.
# CMake and TritonWrapper pick a SINGLE directory (never a union) by priority:
#   1. ${KSANA_TRITON_KERNEL_PATH}/triton_kernel_files  (explicit)
#   2. cmake-baked TRITON_KERNEL_PATH (absolute; independent of cwd)
# Wheel setdefault points (1) at the packaged tree.
# Must run before libtorch_serving is imported / TritonWrapper is constructed.
_pkg_kernel_dir = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_pkg_kernel_dir, "triton_kernel_files")):
    os.environ.setdefault("KSANA_TRITON_KERNEL_PATH", _pkg_kernel_dir)

# Point the native engram meta loader at the wheel-bundled generator script.
# EngramMetaLoader::FindGeneratorScript (csrc/modules/engram/engram_meta.cpp) only
# checks $KSANA_ENGRAM_META_GENERATOR and a few cwd-relative "tools/gen_engram_meta.py"
# paths, which an installed wheel (started via `python -m ksana_llm.serving_server`
# from an arbitrary cwd) never matches unless the env var is exported by hand.
# Source-tree dev has no ksana_llm/tools/, so the guard skips and the existing
# cwd-relative resolution keeps working.
_engram_meta_generator = os.path.join(_pkg_kernel_dir, "tools", "gen_engram_meta.py")
if os.path.isfile(_engram_meta_generator):
    os.environ.setdefault("KSANA_ENGRAM_META_GENERATOR", _engram_meta_generator)

# pd_v2 forks ksana_executor child processes that dlopen
# libpd_v2_connector_mooncake.so via inference_executor.cpp. The .so has
# undefined references to IpcFuncWrapper::PdV2GetKvPoolBaseVa etc. that
# live in libtorch_serving.so. Python's default RTLD_LOCAL import keeps
# those symbols private to libtorch_serving, so the executor child's
# dlopen fails with "undefined symbol". Switch to RTLD_GLOBAL for the
# libtorch_serving import so the dynamic linker can resolve transitive
# symbols against libtorch_serving's full symbol table.
_old_flags = sys.getdlopenflags()
sys.setdlopenflags(_old_flags | os.RTLD_GLOBAL)
try:
    try:
        from ksana_llm import libtorch_serving
        sys.modules['libtorch_serving'] = libtorch_serving
    except ImportError:
        import libtorch_serving  # fallback: find via PYTHONPATH / sys.path
finally:
    sys.setdlopenflags(_old_flags)

# Optional submodules (may not be present in all deployments)
try:
    from ksana_llm import openaiapi, utilize, ksana_encoder
    sys.modules['openaiapi'] = openaiapi
    sys.modules['utilize'] = utilize
    sys.modules['ksana_encoder'] = ksana_encoder
except ImportError:
    try:
        import openaiapi
        import utilize
        import ksana_encoder
    except ImportError:
        print(f"Warning: Failed to import optional modules, please check")

# Expose request_id as a top-level module so bare `from request_id import ...`
# works both in dev mode (python/request_id.py on sys.path) and after wheel
# install (request_id.py is copied into the ksana_llm package by setup.py).
try:
    from ksana_llm import request_id
    sys.modules['request_id'] = request_id
except ImportError:
    pass


from .exceptions import KsanaEngineError
from .ksana_executor import KsanaExecutor
from .ksana_service import KsanaService
from .ksana_engine import KsanaLLMEngine
from .arg_utils import EngineArgs
from .ksana_plugin import PluginConfig
from .processor_op_base import TokenizerProcessorOpBase
