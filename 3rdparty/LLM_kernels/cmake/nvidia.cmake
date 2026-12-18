# Copyright 2024 Tencent Inc.  All rights reserved.

if(NOT WITH_CUDA)
  return()
endif()

find_package(CUDA 11.2 REQUIRED)

# enable FP8
if(${CUDA_VERSION} VERSION_GREATER_EQUAL "11.8")
  add_definitions("-DENABLE_FP8")
  message(STATUS "CUDA version: ${CUDA_VERSION} is greater or equal than 11.8, enable -DENABLE_FP8 flag")
endif()

if(NOT DEFINED SM)
  execute_process(COMMAND python ${PROJECT_SOURCE_DIR}/tools/get_nvidia_gpu_properties.py OUTPUT_VARIABLE SM OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()

# Parse SM into a list for multi-SM support (e.g. -DSM=80,86,89,90,90a)
if(NOT DEFINED SM OR SM STREQUAL "")
  set(SM_LIST "${SM_SETS}")
elseif("${SM}" MATCHES ",")
  string(REPLACE "," ";" SM_LIST "${SM}")
else()
  set(SM_LIST "${SM}")
endif()

# Create helper flags for each SM architecture
set(HAS_SM80 FALSE)
set(HAS_SM86 FALSE)
set(HAS_SM89 FALSE)
set(HAS_SM90 FALSE)
set(HAS_SM90A FALSE)
set(HAS_SM120 FALSE)
set(HAS_SM120A FALSE)
foreach(_sm IN LISTS SM_LIST)
  if(_sm STREQUAL "80")
    set(HAS_SM80 TRUE)
  elseif(_sm STREQUAL "86")
    set(HAS_SM86 TRUE)
  elseif(_sm STREQUAL "89")
    set(HAS_SM89 TRUE)
  elseif(_sm STREQUAL "90")
    set(HAS_SM90 TRUE)
  elseif(_sm STREQUAL "90a")
    set(HAS_SM90A TRUE)
  elseif(_sm STREQUAL "120")
    set(HAS_SM120 TRUE)
  elseif(_sm STREQUAL "120a")
    set(HAS_SM120A TRUE)
  endif()
endforeach()
message(STATUS "SM_LIST: ${SM_LIST}")
message(STATUS "HAS_SM80=${HAS_SM80} HAS_SM86=${HAS_SM86} HAS_SM89=${HAS_SM89} HAS_SM90=${HAS_SM90} HAS_SM90A=${HAS_SM90A} HAS_SM120=${HAS_SM120} HAS_SM120A=${HAS_SM120A}")

# Copyright 2026 Tencent Inc. All rights reserved.
# Separate builds are required: the two DeepGEMM APIs and Humming ABIs differ.
if((HAS_SM120 OR HAS_SM120A) AND (HAS_SM90 OR HAS_SM90A))
  message(FATAL_ERROR "Build Hopper and SM120 in separate build directories and Python environments")
endif()
# Export the existing target-architecture information to host C++ as well as
# CUDA. __CUDA_ARCH__ is unavailable to host code. Only selected SMs are defined.
foreach(_ksana_sm_flag HAS_SM80 HAS_SM86 HAS_SM89 HAS_SM90 HAS_SM90A HAS_SM120 HAS_SM120A)
  if(${_ksana_sm_flag})
    add_compile_definitions(${_ksana_sm_flag}=1)
  endif()
endforeach()

if(TRITON_KERNEL_PATH)
  file(MAKE_DIRECTORY "${TRITON_KERNEL_PATH}")
else()
  # Only reached when this file is configured standalone: the parent project
  # always sets TRITON_KERNEL_PATH from CMakeLists.txt, including the /sm<SM>
  # component. Keep this fallback build-local so it cannot silently diverge from
  # the parent's choice if it is ever reached from a full build.
  get_filename_component(_ksana_triton_kernel_path "${CMAKE_BINARY_DIR}/../triton_kernel_files" ABSOLUTE)
  file(MAKE_DIRECTORY "${_ksana_triton_kernel_path}")
  message(STATUS "LLM_kernels: TRITON_KERNEL_PATH unset, using build-local ${_ksana_triton_kernel_path}")
endif()

# =============================================================================
# 尝试把 Python triton 安装/对齐到所需版本。
# KsanaLLM 的 fused_moe / fused_moe_kernel_gptq_awq / fused_moe_gptq_int4_fp8_kernel
# / humming_triton_fp8_quant 四个 Triton kernel 生成脚本对 triton 版本敏感，
# 统一要求 triton==${KSANA_REQUIRED_TRITON_VERSION}（默认 3.7.1）。
# 安装/校验失败仅发 WARNING 不阻断 configure：下游各生成有独立的
# DISABLE_GENERATE_TRITON_KERNEL 与 MD5 缓存守卫，仅在产物缺失时才在 build 阶段
# import triton，故 triton 未就位不必然拖垮整个 build。
# 可通过 -DKSANA_REQUIRED_TRITON_VERSION=x.y.z 覆盖；
# 设置环境变量 DISABLE_GENERATE_TRITON_KERNEL 时跳过整个校验（与各子 CMakeLists 一致）。
# =============================================================================
if(NOT DEFINED KSANA_REQUIRED_TRITON_VERSION OR "${KSANA_REQUIRED_TRITON_VERSION}" STREQUAL "")
  set(KSANA_REQUIRED_TRITON_VERSION "3.7.1")
endif()

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skip triton version check")
else()
  if(NOT DEFINED PYTHON_PATH OR "${PYTHON_PATH}" STREQUAL "")
    set(_KSANA_TRITON_PY "python")
  else()
    set(_KSANA_TRITON_PY "${PYTHON_PATH}")
  endif()

  execute_process(
    COMMAND ${_KSANA_TRITON_PY} "-c" "import triton,sys;sys.stdout.write(triton.__version__)"
    RESULT_VARIABLE _KSANA_TRITON_VER_RET
    OUTPUT_VARIABLE _KSANA_TRITON_VER_OUT
    ERROR_VARIABLE  _KSANA_TRITON_VER_ERR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE)

  set(_KSANA_TRITON_NEED_INSTALL FALSE)
  set(_KSANA_TRITON_OLD_VER "")
  if(NOT _KSANA_TRITON_VER_RET EQUAL 0)
    message(STATUS "Triton not found via '${_KSANA_TRITON_PY}', will install triton==${KSANA_REQUIRED_TRITON_VERSION}")
    set(_KSANA_TRITON_NEED_INSTALL TRUE)
    set(_KSANA_TRITON_OLD_VER "<not installed>")
  elseif(NOT "${_KSANA_TRITON_VER_OUT}" STREQUAL "${KSANA_REQUIRED_TRITON_VERSION}")
    message(STATUS "Triton version mismatch: detected '${_KSANA_TRITON_VER_OUT}', "
      "required '${KSANA_REQUIRED_TRITON_VERSION}', will reinstall")
    set(_KSANA_TRITON_NEED_INSTALL TRUE)
    set(_KSANA_TRITON_OLD_VER "${_KSANA_TRITON_VER_OUT}")
  endif()

  if(_KSANA_TRITON_NEED_INSTALL AND (HAS_SM120 OR HAS_SM120A))
    message(FATAL_ERROR "Triton ${KSANA_REQUIRED_TRITON_VERSION} required; install in a dedicated environment, or set DISABLE_GENERATE_TRITON_KERNEL=1 for compile-only validation")
  endif()
  if(_KSANA_TRITON_NEED_INSTALL)
    message(STATUS "Running: ${_KSANA_TRITON_PY} -m pip install --force-reinstall --no-deps triton==${KSANA_REQUIRED_TRITON_VERSION}")
    execute_process(
      COMMAND ${_KSANA_TRITON_PY} -m pip install --force-reinstall --no-deps
              triton==${KSANA_REQUIRED_TRITON_VERSION}
      RESULT_VARIABLE _KSANA_TRITON_PIP_RET
      OUTPUT_VARIABLE _KSANA_TRITON_PIP_OUT
      ERROR_VARIABLE  _KSANA_TRITON_PIP_ERR)

    # 安装/校验失败一律仅 WARNING，不阻断 configure：下游各 triton kernel 生成
    # (fused_moe / fused_moe_kernel_gptq_awq / fused_moe_gptq_int4_fp8_kernel /
    # humming_triton_fp8_quant) 有独立的 DISABLE_GENERATE_TRITON_KERNEL 与 MD5
    # 缓存短路守卫，且生成仅在产物缺失时才在 build 阶段 import triton。
    # 因此 triton 未就位不必然拖垮整个 build（如离线 CI 且 kernel 已预生成）。
    # 失败时把逃逸口显式指出，便于追溯。
    set(_KSANA_TRITON_INSTALL_OK FALSE)

    if(NOT _KSANA_TRITON_PIP_RET EQUAL 0)
      message(WARNING
        "Auto install triton==${KSANA_REQUIRED_TRITON_VERSION} failed "
        "(exit=${_KSANA_TRITON_PIP_RET}).\n"
        "stdout: ${_KSANA_TRITON_PIP_OUT}\n"
        "stderr: ${_KSANA_TRITON_PIP_ERR}\n"
        "Configure continues, but downstream Triton kernel generation may fail "
        "if kernel artifacts are not pre-built. To proceed manually:\n"
        "  - install: ${_KSANA_TRITON_PY} -m pip install triton==${KSANA_REQUIRED_TRITON_VERSION}\n"
        "  - or skip: set env DISABLE_GENERATE_TRITON_KERNEL=1")
    else()
      # 重新检测一次，确认已安装到期望版本
      execute_process(
        COMMAND ${_KSANA_TRITON_PY} "-c" "import triton,sys;sys.stdout.write(triton.__version__)"
        RESULT_VARIABLE _KSANA_TRITON_VER_RET2
        OUTPUT_VARIABLE _KSANA_TRITON_VER_OUT2
        ERROR_VARIABLE  _KSANA_TRITON_VER_ERR2
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE)

      if(NOT _KSANA_TRITON_VER_RET2 EQUAL 0)
        message(WARNING
          "Triton still cannot be imported after auto install.\n"
          "stderr: ${_KSANA_TRITON_VER_ERR2}\n"
          "Configure continues, but downstream Triton kernel generation may fail "
          "if kernel artifacts are not pre-built. To skip this check, set env "
          "DISABLE_GENERATE_TRITON_KERNEL=1.")
      elseif(NOT "${_KSANA_TRITON_VER_OUT2}" STREQUAL "${KSANA_REQUIRED_TRITON_VERSION}")
        message(WARNING
          "After auto install, triton version is still '${_KSANA_TRITON_VER_OUT2}', "
          "expected '${KSANA_REQUIRED_TRITON_VERSION}'.\n"
          "Configure continues, but downstream Triton kernel generation may fail "
          "if kernel artifacts are not pre-built. To proceed manually:\n"
          "  - install: ${_KSANA_TRITON_PY} -m pip install triton==${KSANA_REQUIRED_TRITON_VERSION}\n"
          "  - or skip: set env DISABLE_GENERATE_TRITON_KERNEL=1")
      else()
        set(_KSANA_TRITON_INSTALL_OK TRUE)
        set(_KSANA_TRITON_VER_OUT "${_KSANA_TRITON_VER_OUT2}")
      endif()
    endif()

    if(_KSANA_TRITON_INSTALL_OK)
      message(STATUS "Auto install triton==${KSANA_REQUIRED_TRITON_VERSION} succeeded")
      message(WARNING
        "Triton has been auto-upgraded by KsanaLLM build: "
        "'${_KSANA_TRITON_OLD_VER}' -> '${KSANA_REQUIRED_TRITON_VERSION}' "
        "(via '${_KSANA_TRITON_PY}'). "
        "If this is unexpected, re-run build with "
        "DISABLE_GENERATE_TRITON_KERNEL=1 to skip this step.")
    else()
      message(STATUS "Triton install/check did not reach ${KSANA_REQUIRED_TRITON_VERSION} "
        "(see WARNING above); configure continues")
    endif()
  endif()

  if(_KSANA_TRITON_VER_OUT STREQUAL "${KSANA_REQUIRED_TRITON_VERSION}")
    message(STATUS "Triton version check passed: ${_KSANA_TRITON_VER_OUT}")
  else()
    message(STATUS "Triton version is '${_KSANA_TRITON_VER_OUT}', "
      "required '${KSANA_REQUIRED_TRITON_VERSION}' (install failed/skipped); "
      "downstream kernel generation guarded by DISABLE_GENERATE_TRITON_KERNEL + MD5 cache")
  endif()
endif()

option(KSANA_USE_EXISTING_SUBMODULES_ONLY "Use initialized local submodules without updating them" OFF)
include("${CMAKE_CURRENT_LIST_DIR}/ExistingSubmodule.cmake")
if(KSANA_USE_EXISTING_SUBMODULES_ONLY AND NOT GIT_FOUND)
  message(FATAL_ERROR "Offline submodule validation requires Git")
endif()

function(ksana_apply_patch_once patch_path source_dir)
  execute_process(COMMAND ${GIT_EXECUTABLE} apply --reverse --check ${patch_path}
    WORKING_DIRECTORY ${source_dir}
    RESULT_VARIABLE patch_already_applied OUTPUT_QUIET ERROR_QUIET)
  if(patch_already_applied EQUAL 0)
    message(STATUS "Patch already applied: ${patch_path}")
    return()
  endif()
  execute_process(COMMAND ${GIT_EXECUTABLE} apply --check ${patch_path}
    WORKING_DIRECTORY ${source_dir}
    RESULT_VARIABLE patch_check_result ERROR_VARIABLE patch_check_error)
  if(NOT patch_check_result EQUAL 0)
    message(FATAL_ERROR "Patch check failed for ${patch_path}: ${patch_check_error}")
  endif()
  execute_process(COMMAND ${GIT_EXECUTABLE} apply ${patch_path}
    WORKING_DIRECTORY ${source_dir}
    RESULT_VARIABLE patch_apply_result ERROR_VARIABLE patch_apply_error)
  if(NOT patch_apply_result EQUAL 0)
    message(FATAL_ERROR "Patch application failed for ${patch_path}: ${patch_apply_error}")
  endif()
endfunction()

# fetch 3rdparty
if(GIT_FOUND)
  message(STATUS "Running submodule update to fetch cutlass c3x")
  if(KSANA_USE_EXISTING_SUBMODULES_ONLY)
    ksana_require_existing_submodule("${CMAKE_CURRENT_SOURCE_DIR}" "3rdparty/c3x/cutlass")
    set(GIT_SUBMOD_RESULT 0)
  else()
    execute_process(COMMAND ${GIT_EXECUTABLE} submodule update --init 3rdparty/c3x/cutlass
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      RESULT_VARIABLE GIT_SUBMOD_RESULT)
  endif()

  if(NOT GIT_SUBMOD_RESULT EQUAL "0")
    message(FATAL_ERROR "git submodule update --init 3rdparty/c3x/cutlass failed with ${GIT_SUBMOD_RESULT}, please checkout cutlass submodule")
  endif()
endif()

# fetch 3rdparty
if(GIT_FOUND)
  message(STATUS "Running submodule update to fetch cutlass c4x")
  if(KSANA_USE_EXISTING_SUBMODULES_ONLY)
    ksana_require_existing_submodule("${CMAKE_CURRENT_SOURCE_DIR}" "3rdparty/c4x/cutlass")
    set(GIT_SUBMOD_RESULT 0)
  else()
    execute_process(COMMAND ${GIT_EXECUTABLE} submodule update --init 3rdparty/c4x/cutlass
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      RESULT_VARIABLE GIT_SUBMOD_RESULT)
  endif()

  if(NOT GIT_SUBMOD_RESULT EQUAL "0")
    message(FATAL_ERROR "git submodule update --init 3rdparty/c4x/cutlass failed with ${GIT_SUBMOD_RESULT}, please checkout cutlass submodule")
  endif()

  message(STATUS "Applying c4x cutlass patch")
  # Refer to https://github.com/NVIDIA/cutlass/pull/2786
  ksana_apply_patch_once(${PROJECT_SOURCE_DIR}/3rdparty/c4x_cutlass.patch
    ${PROJECT_SOURCE_DIR}/3rdparty/c4x/cutlass)
endif()

# fetch 3rdparty
if(GIT_FOUND)
  message(STATUS "Running submodule update to fetch hpc-ops")
  if(KSANA_USE_EXISTING_SUBMODULES_ONLY)
    ksana_require_existing_submodule("${CMAKE_CURRENT_SOURCE_DIR}" "3rdparty/hpc-ops")
    set(GIT_SUBMOD_RESULT 0)
  else()
    execute_process(COMMAND ${GIT_EXECUTABLE} submodule update --init 3rdparty/hpc-ops
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      RESULT_VARIABLE GIT_SUBMOD_RESULT)
  endif()

  if(NOT GIT_SUBMOD_RESULT EQUAL "0")
    message(FATAL_ERROR "git submodule update --init 3rdparty/hpc-ops failed with ${GIT_SUBMOD_RESULT}, please checkout hpc-ops submodule")
  endif()
endif()

if(CUDA_PTX_VERBOSE_INFO)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas -v")
endif()

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -Wall,-fno-plt -ldl -g")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DWMMA")

set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -O0 -G -Xcompiler -Wall --generate-line-info -DCUDA_PTX_FP8_F2FP_ENABLED")

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-extended-lambda")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --std=c++${CXX_STD} -DCUDA_PTX_FP8_F2FP_ENABLED")
# Compress embedded GPU fatbinary to reduce .o / .so size for multi-SM builds
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xfatbin --compress-all")

set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -Xcompiler -O3 -DCUDA_PTX_FP8_F2FP_ENABLED")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} --use_fast_math")

message(STATUS "CMAKE_CUDA_FLAGS: ${CMAKE_CUDA_FLAGS}")
message(STATUS "CMAKE_CUDA_FLAGS_DEBUG: ${CMAKE_CUDA_FLAGS_DEBUG}")
message(STATUS "CMAKE_CUDA_FLAGS_RELEASE: ${CMAKE_CUDA_FLAGS_RELEASE}")

# set CUDA related
set(CUDA_PATH ${CUDA_TOOLKIT_ROOT_DIR})
list(APPEND CMAKE_MODULE_PATH ${CUDA_PATH}/lib64)
set(SM_SETS 80 86 89 90 90a)

# Use SM_LIST (already parsed above) to set CUDA architectures
# NOTE: We only set CMAKE_CUDA_ARCHITECTURES here (not CMAKE_CUDA_FLAGS -gencode).
# This allows per-target CUDA_ARCHITECTURES overrides to work correctly for
# SM-specific kernels (e.g., flash_mla only builds for 90a, blockwise_gemm for 90/90a).
foreach(SM_NUM IN LISTS SM_LIST)
  list(APPEND CMAKE_CUDA_ARCHITECTURES ${SM_NUM})
  message(STATUS "Assign GPU architecture (sm=${SM_NUM})")
endforeach()
message(STATUS "CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")

# setting cutlass v3.x
add_library(cutlass_c3x INTERFACE)
set(CUTLASS_C3X_SOURCE_DIR ${PROJECT_SOURCE_DIR}/3rdparty/c3x/cutlass)
set(CUTLASS_C3X_HEADER_DIR ${CUTLASS_C3X_SOURCE_DIR}/include)
set(CUTLASS_C3X_TOOLS_HEADER_DIR ${CUTLASS_C3X_SOURCE_DIR}/tools/util/include)
target_include_directories(cutlass_c3x INTERFACE
    ${CUTLASS_C3X_HEADER_DIR}
    ${CUTLASS_C3X_TOOLS_HEADER_DIR}
)
subproject_version(${CUTLASS_C3X_SOURCE_DIR} CUTLASS_C3X_VERSION)
# cutlass' project() uses variables in its VERSION clause, so the regex in
# subproject_version can capture the literal "${_CUTLASS_VERSION_*}" tokens.
# Parse include/cutlass/version.h instead — it is the authoritative source.
file(READ ${CUTLASS_C3X_SOURCE_DIR}/include/cutlass/version.h _CUTLASS_C3X_VERSION_H)
string(REGEX MATCH "#define CUTLASS_MAJOR ([0-9]+)" _m "${_CUTLASS_C3X_VERSION_H}")
set(CUTLASS_C3X_MAJOR_VERSION ${CMAKE_MATCH_1})
string(REGEX MATCH "#define CUTLASS_MINOR ([0-9]+)" _m "${_CUTLASS_C3X_VERSION_H}")
set(CUTLASS_C3X_MINOR_VERSION ${CMAKE_MATCH_1})
string(REGEX MATCH "#define CUTLASS_PATCH ([0-9]+)" _m "${_CUTLASS_C3X_VERSION_H}")
set(CUTLASS_C3X_PATCH_VERSION ${CMAKE_MATCH_1})
set(CUTLASS_C3X_VERSION "${CUTLASS_C3X_MAJOR_VERSION}.${CUTLASS_C3X_MINOR_VERSION}.${CUTLASS_C3X_PATCH_VERSION}")
message(STATUS "cutlass c3x version is: ${CUTLASS_C3X_VERSION}")
target_compile_definitions(cutlass_c3x INTERFACE
    CUTLASS_MAJOR_VERSION=${CUTLASS_C3X_MAJOR_VERSION}
    CUTLASS_MINOR_VERSION=${CUTLASS_C3X_MINOR_VERSION}
    CUTLASS_PATCH_VERSION=${CUTLASS_C3X_PATCH_VERSION}
)

# setting cutlass v4.x
add_library(cutlass_c4x INTERFACE)
set(CUTLASS_C4X_SOURCE_DIR ${PROJECT_SOURCE_DIR}/3rdparty/c4x/cutlass)
set(CUTLASS_C4X_HEADER_DIR ${CUTLASS_C4X_SOURCE_DIR}/include)
set(CUTLASS_C4X_TOOLS_HEADER_DIR ${CUTLASS_C4X_SOURCE_DIR}/tools/util/include)
target_include_directories(cutlass_c4x INTERFACE
    ${CUTLASS_C4X_HEADER_DIR}
    ${CUTLASS_C4X_TOOLS_HEADER_DIR}
)
# Same version.h parse as c3x above (project() VERSION uses variables).
file(READ ${CUTLASS_C4X_SOURCE_DIR}/include/cutlass/version.h _CUTLASS_C4X_VERSION_H)
string(REGEX MATCH "#define CUTLASS_MAJOR ([0-9]+)" _m "${_CUTLASS_C4X_VERSION_H}")
set(CUTLASS_C4X_MAJOR_VERSION ${CMAKE_MATCH_1})
string(REGEX MATCH "#define CUTLASS_MINOR ([0-9]+)" _m "${_CUTLASS_C4X_VERSION_H}")
set(CUTLASS_C4X_MINOR_VERSION ${CMAKE_MATCH_1})
string(REGEX MATCH "#define CUTLASS_PATCH ([0-9]+)" _m "${_CUTLASS_C4X_VERSION_H}")
set(CUTLASS_C4X_PATCH_VERSION ${CMAKE_MATCH_1})
set(CUTLASS_C4X_VERSION "${CUTLASS_C4X_MAJOR_VERSION}.${CUTLASS_C4X_MINOR_VERSION}.${CUTLASS_C4X_PATCH_VERSION}")
message(STATUS "cutlass c4x version is: ${CUTLASS_C4X_VERSION}")
target_compile_definitions(cutlass_c4x INTERFACE
    CUTLASS_MAJOR_VERSION=${CUTLASS_C4X_MAJOR_VERSION}
    CUTLASS_MINOR_VERSION=${CUTLASS_C4X_MINOR_VERSION}
    CUTLASS_PATCH_VERSION=${CUTLASS_C4X_PATCH_VERSION}
)

# enable flashmla on hopper arch (check SM_LIST for multi-SM support)
if(HAS_SM90A)
  set(ENABLE_FLASH_MLA "TRUE")
endif()
message(STATUS "ENABLE_FLASH_MLA: ${ENABLE_FLASH_MLA}")

# setting flashmla
if(GIT_FOUND AND (ENABLE_FLASH_MLA STREQUAL "TRUE"))
  message(STATUS "Running submodule update to fetch FlashMLA")
  if(KSANA_USE_EXISTING_SUBMODULES_ONLY)
    ksana_require_existing_submodule("${CMAKE_CURRENT_SOURCE_DIR}" "3rdparty/FlashMLA")
    set(GIT_SUBMOD_RESULT 0)
  else()
    execute_process(COMMAND ${GIT_EXECUTABLE} submodule update --init 3rdparty/FlashMLA
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      RESULT_VARIABLE GIT_SUBMOD_RESULT)
  endif()

  if(NOT GIT_SUBMOD_RESULT EQUAL "0")
    message(FATAL_ERROR "git submodule update --init 3rdparty/FlashMLA failed with ${GIT_SUBMOD_RESULT}, please checkout FlashMLA submodule")
  endif()

  set(DEEPSEEK_FLASH_MLA_SOURCE_DIR ${PROJECT_SOURCE_DIR}/3rdparty/FlashMLA/csrc)

  message(STATUS "Applying FlashMLA patch")
  ksana_apply_patch_once(${PROJECT_SOURCE_DIR}/3rdparty/flashmla.patch ${DEEPSEEK_FLASH_MLA_SOURCE_DIR})

  file(GLOB_RECURSE DEEPSEEK_FLASH_MLA_SOURCES ${DEEPSEEK_FLASH_MLA_SOURCE_DIR}/*.cu)
  # exclude files in sm100 and cutlass
  list(FILTER DEEPSEEK_FLASH_MLA_SOURCES EXCLUDE REGEX "${DEEPSEEK_FLASH_MLA_SOURCE_DIR}/sm100/.*\\.cu$")
  list(FILTER DEEPSEEK_FLASH_MLA_SOURCES EXCLUDE REGEX "${DEEPSEEK_FLASH_MLA_SOURCE_DIR}/cutlass/.*$")
  set(DEEPSEEK_FLASH_MLA_INCLUDES
    ${DEEPSEEK_FLASH_MLA_SOURCE_DIR}
    ${DEEPSEEK_FLASH_MLA_SOURCE_DIR}/api
    ${DEEPSEEK_FLASH_MLA_SOURCE_DIR}/kerutils/include
    ${DEEPSEEK_FLASH_MLA_SOURCE_DIR}/sm90
    ${DEEPSEEK_FLASH_MLA_SOURCE_DIR}/sm90/decode/sparse_fp8)
endif()

set(CUDA_INC_DIRS
  ${CUDA_PATH}/include
)

# CUDA 13.0+ relocated CCCL headers (thrust, cub, nv) under a cccl/ subdirectory.
# Detect and expose the path so that #include <thrust/...> / <cub/...> resolves.
# On CUDA <= 12.x the headers stay at ${CUDA_PATH}/include and this block is a no-op.
if(EXISTS "${CUDA_PATH}/include/cccl/thrust/version.h")
  list(APPEND CUDA_INC_DIRS "${CUDA_PATH}/include/cccl")
  set(THRUST_INCLUDE_DIR "${CUDA_PATH}/include/cccl" CACHE PATH "Thrust headers")
  message(STATUS "Detected CCCL headers under ${CUDA_PATH}/include/cccl (CUDA 13.0+)")
  # Make the path visible to subdirectories configured before the directory-level
  # include_directories() call in CMakeLists.txt (e.g. flashinfer).
  include_directories(BEFORE "${CUDA_PATH}/include/cccl")
endif()

set(CUDA_LIB_DIRS
  ${CUDA_PATH}/lib64
)

# enable FP8
if(${CUDA_VERSION} VERSION_GREATER_EQUAL "11.8")
  add_definitions("-DENABLE_FP8")
  message(STATUS "CUDA version: ${CUDA_VERSION} is greater or equal than 11.8, enable -DENABLE_FP8 flag")
endif()
