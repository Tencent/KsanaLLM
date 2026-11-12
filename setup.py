# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from distutils.file_util import copy_file

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as build_ext_orig

# ---------- wheel 打包压缩级别（只影响打包，不影响编译）----------
# 打包时间几乎全花在对 libtorch_serving.so（约 3.8 GB）做 deflate：
#   level 6（Python 默认）：约 162 s；level 1：约 85 s；level 0：几乎不压缩。
# 默认降到 1 —— 打包快一半，包体积只增加约 4%（1.66 GB → 1.73 GB）。
# 需要最小体积时：WHL_COMPRESS_LEVEL=6；需要最快：WHL_COMPRESS_LEVEL=0。
try:
    import zipfile as _zipfile

    _whl_compress_level = os.environ.get("WHL_COMPRESS_LEVEL", "1").strip()
    if _whl_compress_level and int(_whl_compress_level) != 6:
        _zipfile_orig_init = _zipfile.ZipFile.__init__

        def _zipfile_init(self, file, mode="r", compression=_zipfile.ZIP_STORED,
                          allow_zip64=True, compresslevel=None, **kwargs):
            # zipfile 上游用 allowZip64 关键字传参，这里保持与之兼容。
            allow_zip64 = kwargs.pop("allowZip64", allow_zip64)
            if compression == _zipfile.ZIP_DEFLATED and compresslevel is None:
                compresslevel = int(_whl_compress_level)
            return _zipfile_orig_init(self, file, mode, compression, allow_zip64,
                                      compresslevel, **kwargs)

        _zipfile.ZipFile.__init__ = _zipfile_init
        print(f"[setup.py] wheel deflate level = {_whl_compress_level} "
              f"(可用 WHL_COMPRESS_LEVEL 覆盖，6=默认体积优先)")
except (ImportError, ValueError, TypeError, AttributeError, OSError) as _e:  # 压缩级别调整失败绝不影响打包本身
    print(f"[setup.py] wheel compression hook skipped: {_e}")


# Custom flags recognized by this setup script (consumed here and stripped from
# sys.argv so setuptools does not treat them as unknown options):
#   --with-commit-id : use DEFAULT_BASE_VERSION + the latest short commit id as a
#                      PEP 440 local version (e.g. 0.0.0+g<sha>), without the git
#                      tag. This is the default.
#   --with-tag       : use the git tag version only (e.g. v0.8.1.post3).
#   --with-sm <val>  : override the CUDA target architectures (e.g. "90a,89").
#                      Defaults to DEFAULT_SM_ARCHS when not provided.
def pop_version_flags():
    with_tag = False
    with_commit_id = False
    remaining = []
    for arg in sys.argv:
        if arg == "--with-tag":
            with_tag = True
        elif arg == "--with-commit-id":
            with_commit_id = True
        else:
            remaining.append(arg)
    sys.argv[:] = remaining
    # Default behaviour is --with-commit-id. Only --with-tag (without an explicit
    # --with-commit-id) falls back to the tag-only version.
    return not (with_tag and not with_commit_id)


# Default GPU architectures used when --with-sm is not provided.
DEFAULT_SM_ARCHS = "80,86,89,90a"


# Parse the optional "--with-sm" flag (e.g. "--with-sm 90a,89" or
# "--with-sm=90a,89") that overrides the CUDA target architectures. The flag is
# consumed here and stripped from sys.argv so setuptools does not treat it as an
# unknown option. Returns the SM value, falling back to DEFAULT_SM_ARCHS.
def pop_sm_arch():
    architectures = None
    remaining = []
    args = list(sys.argv)
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--with-sm":
            if i + 1 < len(args):
                architectures = args[i + 1]
                i += 2
                continue
            i += 1
            continue
        if arg.startswith("--with-sm="):
            architectures = arg[len("--with-sm="):]
            i += 1
            continue
        remaining.append(arg)
        i += 1
    sys.argv[:] = remaining
    architectures = architectures.strip() if architectures else ""
    return architectures or DEFAULT_SM_ARCHS


APPEND_COMMIT_ID = pop_version_flags()
SM_ARCHS = pop_sm_arch()


# Retrieve the short commit id of the latest commit (empty string on failure).
def get_git_short_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    except OSError:
        pass
    return ""


# Fixed base version used by the default (--with-commit-id) mode. It intentionally
# does NOT derive from git tags, so an outdated tag set on the build machine can
# never leak a misleading version number into the wheel.
DEFAULT_BASE_VERSION = "0.0.0"


# Resolve the version from the git tag reachable from HEAD (git describe).
def get_tag_version():
    git_describe_output = subprocess.run(
        ["git", "describe", "--tags", "--always"],
        stdout=subprocess.PIPE,
        text=True).stdout.strip()
    match = re.match(r'^(v[\d\.]+(?:[-\.]?(?:rc|post|beta|alpha)\d*)?)', git_describe_output)
    print(match)
    if match:
        return match.group(1)
    return git_describe_output


# Build the distribution version.
#   - CUSTOM_KSANA_VERSION env var: used verbatim as a full override.
#   - --with-tag: use the git tag version only (e.g. v0.8.1.post3).
#   - default / --with-commit-id: use DEFAULT_BASE_VERSION plus the latest short
#     commit id as a PEP 440 local version (e.g. 0.0.0+g26efdb17). The tag is not
#     used at all. Local versions do not affect installation or dependency
#     resolution, but keep the exact commit visible via `pip show ksana_llm` /
#     `ksana_llm.__version__`.
def get_version():
    if 'CUSTOM_KSANA_VERSION' in os.environ:
        return os.environ['CUSTOM_KSANA_VERSION']

    if not APPEND_COMMIT_ID:
        return get_tag_version()

    short_commit = get_git_short_commit()
    if short_commit:
        return f"{DEFAULT_BASE_VERSION}+g{short_commit}"
    return DEFAULT_BASE_VERSION


MOONCAKE_BIN_NAMES = ("mooncake_master", "mooncake_client")


def _read_mooncake_bin_paths(build_temp):
    """从本次 cmake 树取 master/client：清单优先，否则按约定目录探测。"""
    recorded = pathlib.Path(build_temp) / "mooncake_bin_paths.txt"
    if recorded.is_file():
        paths = []
        for line in recorded.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                paths.append(pathlib.Path(line))
        if paths:
            return paths
    for store_dir in ("mooncake_store", "mooncake_store_kunlun"):
        src_dir = pathlib.Path(build_temp) / "third_party" / "build" / store_dir / "mooncake-store" / "src"
        paths = [src_dir / name for name in MOONCAKE_BIN_NAMES]
        if any(p.is_file() for p in paths):
            return paths
    return []


def _read_mooncake_runtime_paths(build_temp, require_tent=False):
    """Read only artifacts selected and staged by this CMake configuration."""
    manifest = pathlib.Path(build_temp) / "mooncake_runtime_paths.txt"
    if not manifest.is_file():
        if require_tent:
            raise FileNotFoundError(f"Encoder TENT artifact manifest is missing: {manifest}")
        return []
    paths = [pathlib.Path(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Configured Mooncake artifact is missing: {path}")
    if require_tent:
        binding = "tent" + sysconfig.get_config_var("EXT_SUFFIX")
        if not any(path.name == binding for path in paths):
            raise FileNotFoundError(f"Encoder TENT manifest has no binding for this Python: {binding}")
    return paths


class CMakeExtension(Extension):
    """
    An extension module that will be built using CMake.
    We override the default behavior since we don't have sources here.
    """

    def __init__(self, name):
        super().__init__(name, sources=[])


def is_run_on_npu_device() -> bool:
    """
    Check if the current environment is running on an NPU device.
    This is done by checking if 'torch_npu' is in the installed packages.
    """
    import pkgutil
    return "torch_npu" in [pkg.name for pkg in pkgutil.iter_modules()]


def is_run_on_kunlun_device() -> bool:
    """已装 torch_xmlir 时走 WITH_KUNLUN，不要默认 WITH_CUDA。"""
    import pkgutil
    return "torch_xmlir" in [pkg.name for pkg in pkgutil.iter_modules()]


class BuildExt(build_ext_orig):
    """
    A custom build extension for building CMake-based projects.
    """

    def run(self):
        """
        Build CMake artifacts without linking an empty setuptools extension.
        """
        # setup.cfg defaults to inplace development builds. A wheel must put
        # its resources in build_lib even when a preceding `build` command runs.
        old_inplace = self.inplace
        if "bdist_wheel" in self.distribution.commands:
            self.inplace = False
        try:
            for ext in self.extensions:
                self.build_cmake(ext)
        finally:
            self.inplace = old_inplace

    def build_cmake(self, ext):
        """
        Build the extension using CMake.
        """
        # Absolute path to the current working directory
        cwd = pathlib.Path().absolute()

        # Ensure the build temporary directory exists
        build_temp = pathlib.Path(self.build_temp)
        build_temp.mkdir(parents=True, exist_ok=True)

        # Ensure the extension output directory exists
        extdir = pathlib.Path(self.get_ext_fullpath(ext.name))
        extdir.parent.mkdir(parents=True, exist_ok=True)

        # Collect all the implemented endpoints from the 'endpoints/warpper' directory
        endpoints_dir = cwd / "csrc" / "endpoints" / "wrapper"
        implemented_endpoints = [
            entry.name for entry in endpoints_dir.iterdir() if entry.is_dir()
        ]

        # Configuration: 'Debug' or 'Release'
        config = "Debug" if self.debug else "Release"

        # Parse any additional CMake arguments from the environment variable 'CMAKE_ARGS'
        cmake_args = shlex.split(os.environ.get("CMAKE_ARGS", ""))

        # Initialize a dictionary to hold all the CMake options
        cmake_options = {
            "CMAKE_LIBRARY_OUTPUT_DIRECTORY": str(extdir.parent.absolute()),
            "CMAKE_BUILD_TYPE": config,
            "WITH_TESTING": "OFF",
        }

        # Determine if running on an NPU device, and set options accordingly
        if is_run_on_npu_device():
            # NPU device specific options
            cmake_options.update({
                "WITH_CUDA": "OFF",
                "WITH_ACL": "ON",
            })
        elif is_run_on_kunlun_device():
            cmake_options.update({
                "WITH_CUDA": "OFF",
                "WITH_KUNLUN": "ON",
            })
        else:
            # CUDA device specific options
            cmake_options.update({
                "WITH_CUDA": "ON",
                "SM": SM_ARCHS,  # Supported GPU architectures (override via --with-sm)
            })

        # Dictionary to track the status (enabled/disabled) of each endpoint
        endpoint_status = {}

        # Iterate over implemented endpoints to set their build options
        for endpoint in implemented_endpoints:
            # Formulate the option name, e.g., 'WITH_GRPC_ENDPOINT'
            option_name = f"WITH_{endpoint.upper()}_ENDPOINT"
            # Default to enabling the endpoint
            endpoint_status[endpoint] = True
            cmake_options[option_name] = "ON"

            # Check if the endpoint is explicitly turned off via '-D' argument
            turned_off_option = f"-D{option_name}=OFF"
            if turned_off_option in cmake_args:
                # If the option is found in cmake_args, disable the endpoint
                endpoint_status[endpoint] = False
                cmake_options[option_name] = "OFF"

        # cmake/make 默认 OFF；whl 默认打进真实 Mooncake Store。
        # CMAKE_ARGS=-DUSE_MOONCAKE_REAL_STORE=OFF 可关。
        cmake_options["USE_MOONCAKE_REAL_STORE"] = "ON"
        if "-DUSE_MOONCAKE_REAL_STORE=OFF" in cmake_args:
            cmake_options["USE_MOONCAKE_REAL_STORE"] = "OFF"

        # pd_v2 tent 插件仅 CUDA whl 默认打开；昆仑/NPU 与 CMAKE_ARGS=OFF 关闭。
        if cmake_options.get("WITH_CUDA") == "ON":
            cmake_options["ENABLE_PD_V2_MOONCAKE"] = "ON"
        else:
            cmake_options["ENABLE_PD_V2_MOONCAKE"] = "OFF"
        if "-DENABLE_PD_V2_MOONCAKE=OFF" in cmake_args:
            cmake_options["ENABLE_PD_V2_MOONCAKE"] = "OFF"

        cmake_options["Python3_EXECUTABLE"] = sys.executable

        # Convert the cmake_options dictionary into command-line arguments
        cmake_args.extend([f"-D{key}={value}" for key, value in cmake_options.items()])

        # Build arguments for 'cmake --build'
        build_args = ["--config", config]

        # Only build the targets that actually get packaged. torch_serving pulls
        # in all static libs + loguru + tbb transitively; endpoint .so's and
        # Mooncake plugins are dlopen'd at runtime so they must be listed explicitly.
        build_targets = ["torch_serving"]
        if cmake_options.get("USE_MOONCAKE_REAL_STORE") == "ON":
            build_targets.append("mooncake_connector")
        if (cmake_options.get("ENABLE_PD_V2_MOONCAKE") == "ON"
                and cmake_options.get("WITH_CUDA") == "ON"):
            build_targets.append("pd_v2_connector_mooncake")
        for endpoint in implemented_endpoints:
            if endpoint_status[endpoint] and endpoint != "triton":
                build_targets.append(f"{endpoint}_endpoint")
        for target in build_targets:
            build_args += ["--target", target]

        # Use all available CPU cores for parallel build (override via BUILD_JOBS env var)
        build_jobs = os.environ.get("BUILD_JOBS", str(os.cpu_count()))
        build_args += ["--", f"-j{build_jobs}"]

        # Change to the build temporary directory and run CMake configuration
        os.chdir(build_temp)
        self.spawn(["cmake", str(cwd)] + cmake_args)
        with_encoder_tent = False
        if not self.dry_run:
            # 按 CMake 的最终开关校验打包内容，包含默认值和显式覆盖。
            with_encoder_tent = "WITH_ENCODER_TENT:BOOL=ON" in pathlib.Path("CMakeCache.txt").read_text().splitlines()
            # Build the project
            self.spawn(["cmake", "--build", "."] + build_args)

        # Return to the original directory
        os.chdir(cwd)

        # After building, copy the necessary files to the package directory
        self.copy_built_libraries(extdir, build_temp, cwd, implemented_endpoints, endpoint_status,
                                  with_encoder_tent=with_encoder_tent)
        self.copy_python_files_and_dirs(
            extdir, build_temp, cwd, implemented_endpoints, endpoint_status,
            with_cuda=cmake_options.get("WITH_CUDA") == "ON")

    def copy_built_libraries(self, extdir, build_temp, cwd, implemented_endpoints, endpoint_status,
                             with_encoder_tent=False):
        """
        Copy the built libraries to the appropriate locations in the package.
        """
        # Directories for the built libraries
        deps_lib = cwd / "python" / "lib"
        build_temp_lib = build_temp / "lib"

        # Wheel builds must not replace source-tree development libraries.
        if self.inplace:
            deps_lib.mkdir(parents=True, exist_ok=True)

        # Create package directories
        package_lib_dir = extdir.parent / "ksana_llm" / "lib"
        package_lib_dir.mkdir(parents=True, exist_ok=True)
        package_root_dir = extdir.parent / "ksana_llm"

        # List of target libraries to copy (unified list)
        target_libs = [
            "libtorch_serving.so",
            "libloguru.so",
            "libglobal_cache_connector.so.1",
            "libmooncake_store.so",
            "libmooncake_connector.so",
            "libpd_v2_connector_mooncake.so",
            # etcd HA backend (Go c-shared); DT_NEEDED of libmooncake_store.so
            # and the packaged mooncake_master binary.
            "libetcd_wrapper.so",
        ]

        # Include endpoint libraries that are enabled
        for endpoint in implemented_endpoints:
            if endpoint_status[endpoint] and endpoint != "triton":
                target_libs.append(f"lib{endpoint}_endpoint.so")

        # Also copy tbb dynamic library if it exists
        tbb_so = build_temp / "tbb_install" / "lib64" / "libtbb.so.12"
        if tbb_so.exists():
            target_libs.append("libtbb.so.12")

        # Always populate the package; update development libraries only in-place.
        for target_lib in target_libs:
            if target_lib == "libtbb.so.12":
                src_lib = tbb_so
            else:
                src_lib = build_temp_lib / target_lib
            if not src_lib.exists():
                continue

            if self.inplace:
                dst_lib_deps = deps_lib / target_lib
                copy_file(str(src_lib), str(dst_lib_deps))
            # Copy to package directory: pybind11 module to root, others to lib
            if target_lib == "libtorch_serving.so":
                dst_lib_package = package_root_dir / target_lib  # libtorch_serving.so in site-packages/ksana_llm
            else:
                dst_lib_package = package_lib_dir / target_lib   # other libs in /ksana_llm/lib/
            copy_file(str(src_lib), str(dst_lib_package))

        for src in _read_mooncake_runtime_paths(build_temp, require_tent=with_encoder_tent):
            copy_file(str(src), str(package_lib_dir / src.name))
            if self.inplace:
                copy_file(str(src), str(deps_lib / src.name))
        bin_paths = _read_mooncake_bin_paths(build_temp)
        if bin_paths:
            pkg_bin = package_root_dir / "bin"
            pkg_bin.mkdir(parents=True, exist_ok=True)
            for src in bin_paths:
                if not src.is_file():
                    continue
                dst = pkg_bin / src.name
                copy_file(str(src), str(dst))
                os.chmod(dst, 0o755)

        def _read_deepgemm_package_path(build_temp):
            """Use the dependency selected by CMake, including its enabled state."""
            build_temp = pathlib.Path(build_temp)
            cache = build_temp / "CMakeCache.txt"
            values = {}
            if cache.is_file():
                for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
                    if ":" in line and "=" in line and not line.startswith(("//", "#")):
                        key, value = line.split("=", 1)
                        values[key.split(":", 1)[0]] = value.strip()

            def is_disabled(value):
                value = value.upper()
                return (
                    value in ("", "0", "OFF", "NO", "FALSE", "N", "IGNORE", "NOTFOUND")
                    or value.endswith("-NOTFOUND")
                )

            # A reused build tree can still contain a dependency from a previous target.
            for key in ("WITH_CUDA", "ENABLE_DEEPSEEK_DEEPGEMM_FLAG"):
                if key in values and is_disabled(values[key]):
                    return None

            recorded = values.get("DEEPGEMM_LIBRARY_ROOT_PATH", "")
            if recorded:
                path = pathlib.Path(recorded)
                return path if path.is_absolute() else build_temp / path
            if "ENABLE_DEEPSEEK_DEEPGEMM_FLAG" in values:
                raise FileNotFoundError(
                    f"DeepGEMM is enabled, but {cache} did not record DEEPGEMM_LIBRARY_ROOT_PATH. "
                    "Configure CMake before packaging.")

            # Compatibility with builds predating the CMake dependency-path record.
            legacy = build_temp / "third_party" / "DeepGEMM" / "deep_gemm"
            return legacy if legacy.is_dir() else None

        # Both Hopper and SM120 record their actual dependency root in CMake.
        src_dir = _read_deepgemm_package_path(build_temp)
        dst_dir = extdir.parent / "ksana_llm" / "deepseek_deep_gemm"
        if src_dir is not None:
            required_dirs = [src_dir / "include" / name for name in ("deep_gemm", "cute", "cutlass")]
            missing = [str(path) for path in required_dirs if not path.is_dir()]
            if missing:
                raise FileNotFoundError(
                    "DeepGEMM JIT resources are missing: " + ", ".join(missing) +
                    ". Build the CMake-selected dependency before packaging.")
            # Dereference the dependency's absolute CUTLASS/CUTE symlinks so
            # an installed wheel does not depend on the original checkout.
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True, symlinks=False)

    @staticmethod
    def _cmake_recorded_triton_kernel_dir(build_temp):
        """Resolve cubin tree from cmake's build-dir record, not from env."""
        build_temp = pathlib.Path(build_temp)
        recorded = build_temp / "triton_kernel_path.txt"
        if recorded.is_file():
            path = recorded.read_text(encoding="utf-8").strip()
            if path:
                return path
        cache = build_temp / "CMakeCache.txt"
        if cache.is_file():
            for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("TRITON_KERNEL_PATH:") and "=" in line:
                    path = line.split("=", 1)[1].strip()
                    if path:
                        return path
        raise FileNotFoundError(
            "cmake did not record TRITON_KERNEL_PATH under "
            f"{build_temp} (expected triton_kernel_path.txt or CMakeCache.txt). "
            "Configure cmake before packaging.")

    def copy_python_files_and_dirs(self, extdir, build_temp, cwd, implemented_endpoints,
                                   endpoint_status, with_cuda=True):
        """
        Copy the required Python files and directories into the package.
        """
        # List of directories to copy into the package
        need_dirs = ["weight_map", "ksana_plugin", "simple_router", "openaiapi", "utilize", "ksana_encoder"]

        # Copy each required directory
        for need_dir in need_dirs:
            src_dir = cwd / "python" / need_dir
            dst_dir = extdir.parent / "ksana_llm" / need_dir
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))

        if with_cuda:
            package_root = extdir.parent / "ksana_llm"
            notices = package_root / "licenses"
            notices.mkdir(parents=True, exist_ok=True)
            copy_file(str(cwd / "LICENSE"), str(notices / "LICENSE"))

        # KsanaLLM links the XGrammar C++ runtime directly.  Only its pure
        # Python model structural-tag builders are needed by the OpenAI request
        # layer, so copy the exact files from the same pinned FetchContent
        # checkout instead of installing a second native XGrammar package.
        xgrammar_python_src = (build_temp / "third_party" / "xgrammar" /
                               "python" / "xgrammar")
        xgrammar_python_dst = (extdir.parent / "ksana_llm" / "openaiapi" /
                               "_xgrammar")
        xgrammar_python_dst.mkdir(parents=True, exist_ok=True)
        for module_name in ("structural_tag.py", "openai_tool_call_schema.py",
                            "builtin_structural_tag.py"):
            src_file = xgrammar_python_src / module_name
            if not src_file.exists():
                raise FileNotFoundError(
                    f"Pinned XGrammar Python module is missing: {src_file}")
            copy_file(str(src_file), str(xgrammar_python_dst / module_name))

        # Copy endpoint configuration files if they exist
        for endpoint in implemented_endpoints:
            if endpoint_status[endpoint]:
                if endpoint == "triton":
                    # For 'triton backend', copy the entire endpoint directory
                    src_dir = cwd / "csrc" / "endpoints" / "wrapper" / endpoint
                    dst_dir = extdir.parent / "ksana_llm" / "triton_backend"
                    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

                    src_conf = cwd / "examples" / "ksana_llm.yaml"
                    dst_conf = extdir.parent / "ksana_llm/triton_backend/config/ksana_llm/1/ksana_llm.yaml"
                    shutil.copyfile(src_conf, dst_conf)
                else:
                    # For other endpoints, copy the 'rpc_config' directory
                    src_dir = cwd / "csrc" / "endpoints" / "wrapper" / endpoint / "rpc_config"
                    dst_dir = extdir.parent / "ksana_llm" / "rpc_config"
                    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

        # List of required Python files to copy into the package
        server_need_files = [
            "serving_server.py",
            "serving_generate_client.py",
            "serving_forward_client.py",
            "request_id.py",
        ]

        # Copy each required Python file
        for need_file in server_need_files:
            src_file = cwd / "python" / need_file
            dst_dir = extdir.parent / "ksana_llm"
            copy_file(str(src_file), str(dst_dir))

        # Engram meta generator. The C++ loader (FindGeneratorScript in
        # csrc/modules/engram/engram_meta.cpp) looks it up by the relative path
        # "tools/gen_engram_meta.py", so keep that same layout inside the wheel.
        engram_tool_dir = extdir.parent / "ksana_llm" / "tools"
        engram_tool_dir.mkdir(parents=True, exist_ok=True)
        copy_file(str(cwd / "tools" / "gen_engram_meta.py"), str(engram_tool_dir))

        # Default YAML config + env-override helper (also under utilize/ via need_dirs)
        package_root = extdir.parent / "ksana_llm"
        src_yaml = cwd / "examples" / "ksana_llm.yaml"
        copy_file(str(src_yaml), str(package_root / "ksana_llm.yaml"))
        src_env_override = cwd / "python" / "utilize" / "yaml_env_override.py"
        copy_file(str(src_env_override), str(package_root / "yaml_env_override.py"))

        # Copy trt deepgemm package
        src_dir = (cwd / "3rdparty" / "LLM_kernels" / "csrc" / "kernels" / "nvidia" /
                   "others" / "tensorrt-llm" / "dev" / "deep_gemm")
        dst_dir = extdir.parent / "ksana_llm" / "deep_gemm"
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

        # Copy humming package
        src_dir = (cwd / "3rdparty" / "LLM_kernels" / "csrc" / "kernels" / "nvidia" /
                   "others" / "humming" / "include" / "humming")
        dst_dir = extdir.parent / "ksana_llm" / "humming"
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

        # Package the shared generator; runtime arguments select the target architecture.
        src_file = (cwd / "3rdparty" / "LLM_kernels" / "csrc" / "kernels" / "nvidia" /
                    "others" / "humming" / "jit" / "humming_tool.py")
        # KSANA_HUMMING_BASE_DIR points at the installed package directory.
        copy_file(str(src_file), str(extdir.parent / "ksana_llm" / "humming_tool.py"))

        # Triton cubin 只在 CUDA 构建里编。CUDA 必须打进 whl（缺记录按原逻辑失败）；
        # 昆仑/NPU 不编 cubin，直接跳过。
        if with_cuda:
            triton_kernel_dir = self._cmake_recorded_triton_kernel_dir(build_temp)
            dst_dir = extdir.parent / "ksana_llm" / "triton_kernel_files"
            shutil.copytree(triton_kernel_dir,
                            dst_dir,
                            dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".creator_logs", "*.log"))
        else:
            print("Skip packaging triton_kernel_files (WITH_CUDA=OFF).")


# Setup configuration for the ksana_llm package
setup(
    name="ksana_llm",
    version=get_version(),
    author="ksana_llm",
    author_email="ksana_llm@tencent.com",
    description="Ksana LLM inference server",
    platforms="python3",
    url="https://xxx/KsanaLLM/",
    packages=["ksana_llm"],
    package_dir={
        "": "python/",
    },
    package_data={
        'ksana_llm': [
            'libtorch_serving.so',
            'lib*.so*',
            'lib/*.so*',
            'licenses/*',
            'bin/mooncake_master',
            'bin/mooncake_client',
            'ksana_llm.yaml',
            'yaml_env_override.py',
            'tools/*.py',
            'utilize/**/*',
            'triton_kernel_files/**/*',
            # Stamp files are dotfiles under <NAME>/md5_sum/; **/* does not match them.
            'triton_kernel_files/**/md5_sum/.*',
            'rpc_config/**/*',
            'triton_backend/**/*',
        ],
    },

    include_package_data=True,
    ext_modules=[CMakeExtension("ksana_llm")],
    python_requires=">=3",
    install_requires=open("requirements.txt").readlines(),
    cmdclass={
        "build_ext": BuildExt,
    },
)
