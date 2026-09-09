# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

import os
import pathlib
import shlex
import shutil
import re
import subprocess
import sys
from distutils.file_util import copy_file

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext as build_ext_orig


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
    sm = None
    remaining = []
    args = list(sys.argv)
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--with-sm":
            if i + 1 < len(args):
                sm = args[i + 1]
                i += 2
                continue
            i += 1
            continue
        if arg.startswith("--with-sm="):
            sm = arg[len("--with-sm="):]
            i += 1
            continue
        remaining.append(arg)
        i += 1
    sys.argv[:] = remaining
    sm = sm.strip() if sm else ""
    return sm or DEFAULT_SM_ARCHS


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


class BuildExt(build_ext_orig):
    """
    A custom build extension for building CMake-based projects.
    """
    def run(self):
        """
        Run method that builds the CMake extension before proceeding with the standard build.
        """
        for ext in self.extensions:
            self.build_cmake(ext)
        super().run()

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
        extdir.mkdir(parents=True, exist_ok=True)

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

        # 默认打进真实 Mooncake Store 插件；可用 CMAKE_ARGS=-DUSE_MOONCAKE_REAL_STORE=OFF 关闭
        cmake_options["USE_MOONCAKE_REAL_STORE"] = "ON"
        if "-DUSE_MOONCAKE_REAL_STORE=OFF" in cmake_args:
            cmake_options["USE_MOONCAKE_REAL_STORE"] = "OFF"

        # A prebuilt Mooncake is used only when MOONCAKE_SOURCE_ROOT is set
        # explicitly; otherwise cmake fetches and caches it under
        # build/third_party/install/mooncake_pd_v2.
        if cmake_options.get("USE_MOONCAKE_REAL_STORE") == "ON":
            has_mc_src_arg = any(a.startswith("-DMOONCAKE_SOURCE_ROOT=") for a in cmake_args)
            mc_src = os.environ.get("MOONCAKE_SOURCE_ROOT")
            if not has_mc_src_arg and mc_src:
                if os.path.isdir(mc_src):
                    cmake_options["MOONCAKE_SOURCE_ROOT"] = mc_src
                    has_mc_build_arg = any(a.startswith("-DMOONCAKE_BUILD_ROOT=") for a in cmake_args)
                    if not has_mc_build_arg:
                        mc_build = os.environ.get("MOONCAKE_BUILD_ROOT", os.path.join(mc_src, "build"))
                        if os.path.isfile(os.path.join(mc_build, "mooncake-store", "src", "libmooncake_store.a")):
                            cmake_options["MOONCAKE_BUILD_ROOT"] = mc_build
                else:
                    print(f"MOONCAKE_SOURCE_ROOT={mc_src} is not a directory; ignoring it.")

        # Convert the cmake_options dictionary into command-line arguments
        cmake_args.extend([f"-D{key}={value}" for key, value in cmake_options.items()])

        # Build arguments for 'cmake --build'
        build_args = ["--config", config]

        # Only build the targets that actually get packaged. torch_serving pulls
        # in all static libs + loguru + tbb transitively; endpoint .so's and
        # mooncake_connector are dlopen'd at runtime so they must be listed explicitly.
        build_targets = ["torch_serving"]
        if cmake_options.get("USE_MOONCAKE_REAL_STORE") == "ON":
            build_targets.append("mooncake_connector")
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
        if not self.dry_run:
            # Build the project
            self.spawn(["cmake", "--build", "."] + build_args)

        # Return to the original directory
        os.chdir(cwd)

        # After building, copy the necessary files to the package directory
        self.copy_built_libraries(extdir, build_temp, cwd, implemented_endpoints, endpoint_status)
        self.copy_python_files_and_dirs(extdir, build_temp, cwd, implemented_endpoints, endpoint_status)

    def copy_built_libraries(self, extdir, build_temp, cwd, implemented_endpoints, endpoint_status):
        """
        Copy the built libraries to the appropriate locations in the package.
        """
        # Directories for the built libraries
        deps_lib = cwd / "python" / "lib"
        build_temp_lib = build_temp / "lib"

        # Ensure the dependencies library directory exists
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
        ]

        # Include endpoint libraries that are enabled
        for endpoint in implemented_endpoints:
            if endpoint_status[endpoint] and endpoint != "triton":
                target_libs.append(f"lib{endpoint}_endpoint.so")

        # Also copy tbb dynamic library if it exists
        tbb_so = build_temp / "tbb_install" / "lib64" / "libtbb.so.12"
        if tbb_so.exists():
            target_libs.append("libtbb.so.12")

        # Copy libraries to both the local development directory and the package directory
        for target_lib in target_libs:
            if target_lib == "libtbb.so.12":
                src_lib = tbb_so
            else:
                src_lib = build_temp_lib / target_lib
            if not src_lib.exists():
                continue

            # Copy to the dependencies library directory for local development
            dst_lib_deps = deps_lib / target_lib
            copy_file(str(src_lib), str(dst_lib_deps))
            # Copy to package directory: pybind11 module to root, others to lib
            if target_lib == "libtorch_serving.so":
                dst_lib_package = package_root_dir / target_lib  # libtorch_serving.so in site-packages/ksana_llm
            else:
                dst_lib_package = package_lib_dir / target_lib   # other libs in /ksana_llm/lib/
            copy_file(str(src_lib), str(dst_lib_package))

        # libmooncake_connector.so needs libasio.so / libtent_metrics.so at
        # runtime (resolved via $ORIGIN); default to the vendored build dir.
        mc_build = os.environ.get("MOONCAKE_BUILD_ROOT", "")
        if not mc_build:
            mc_src = os.environ.get("MOONCAKE_SOURCE_ROOT", "")
            if mc_src:
                mc_build = os.path.join(mc_src, "build")
            else:
                mc_build = str(build_temp / "third_party" / "build" / "mooncake_store")
        for rel_so in (
            os.path.join("mooncake-common", "libasio.so"),
            os.path.join("mooncake-transfer-engine", "tent", "src", "metrics", "libtent_metrics.so"),
        ):
            mc_so = pathlib.Path(mc_build) / rel_so
            if mc_so.exists():
                copy_file(str(mc_so), str(package_lib_dir / mc_so.name))
                copy_file(str(mc_so), str(deps_lib / mc_so.name))

        # Copy deepseek-ai deepgemm package
        src_dir = build_temp / "third_party" / "DeepGEMM" / "deep_gemm"
        dst_dir = extdir.parent / "ksana_llm" / "deepseek_deep_gemm"
        if src_dir.exists():
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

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

    def copy_python_files_and_dirs(self, extdir, build_temp, cwd, implemented_endpoints, endpoint_status):
        """
        Copy the required Python files and directories into the package.
        """
        # List of directories to copy into the package
        need_dirs = ["weight_map", "ksana_plugin", "simple_router", "openaiapi", "utilize", "ksana_encoder"]

        # Copy each required directory
        for need_dir in need_dirs:
            src_dir = cwd / "python" / need_dir
            dst_dir = extdir.parent / "ksana_llm" / need_dir
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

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

                    src_conf = cwd / "examples" /  "ksana_llm.yaml"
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

        # Copy humming jit Python file
        src_file = (cwd / "3rdparty" / "LLM_kernels" / "csrc" / "kernels" / "nvidia" /
                    "others" / "humming" / "jit" / "humming_tool.py")
        dst_dir = extdir.parent / "ksana_llm"
        copy_file(str(src_file), str(dst_dir))

        # Copy triton cubin kernels from the path cmake recorded under build_temp
        # (CMAKE_BINARY_DIR). Packaging may not have KSANA_TRITON_KERNEL_PATH.
        triton_kernel_dir = self._cmake_recorded_triton_kernel_dir(build_temp)
        dst_dir = extdir.parent / "ksana_llm" / "triton_kernel_files"
        # Per-job md5_sum/ ships with the wheel as later integrity metadata.
        # Creator logs are still build-time only.
        shutil.copytree(triton_kernel_dir,
                        dst_dir,
                        dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".creator_logs", "*.log"))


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
            'ksana_llm.yaml',
            'yaml_env_override.py',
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
