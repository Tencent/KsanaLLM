# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

cmake_minimum_required(VERSION 3.13 FATAL_ERROR)

# Dynamically detect GCC version and set the compiler path for compilation
# When WITH_DCU is enabled, use clang from DTK instead of GCC for unified compilation.
if(WITH_DCU)
  if(NOT DEFINED HIP_PATH)
    if(DEFINED ENV{HIP_PATH} AND NOT "$ENV{HIP_PATH}" STREQUAL "")
      set(HIP_PATH $ENV{HIP_PATH})
    elseif(EXISTS "/opt/dtk")
      set(HIP_PATH "/opt/dtk")
    else()
      set(HIP_PATH "/opt/rocm")
    endif()
  endif()
  # Derive DTK root: HIP_PATH may be /opt/dtk/hip (subdirectory) or /opt/dtk itself.
  # Clang lives under <DTK_ROOT>/llvm/bin/, not <HIP_PATH>/llvm/bin/.
  if(NOT DEFINED DTK_ROOT)
    string(REGEX REPLACE "/+$" "" _dcu_hip_path "${HIP_PATH}")
    if(_dcu_hip_path MATCHES "/hip$")
      get_filename_component(DTK_ROOT "${_dcu_hip_path}" DIRECTORY)
    else()
      set(DTK_ROOT "${_dcu_hip_path}")
    endif()
  endif()
  # Use DTK clang as the host C/C++ compiler for ABI consistency with HIP device code.
  if(EXISTS "${DTK_ROOT}/llvm/bin/clang")
    set(CMAKE_C_COMPILER "${DTK_ROOT}/llvm/bin/clang")
    set(CMAKE_CXX_COMPILER "${DTK_ROOT}/llvm/bin/clang++")
    # DTK clang uses GCC's libstdc++. Detect GCC toolchain path for --gcc-toolchain.
    if(NOT GCC_TOOLCHAIN_PATH)
      if(DEFINED ENV{GCC_TOOLCHAIN_PATH} AND NOT "$ENV{GCC_TOOLCHAIN_PATH}" STREQUAL "")
        set(GCC_TOOLCHAIN_PATH "$ENV{GCC_TOOLCHAIN_PATH}")
      elseif(EXISTS "/opt/gcc-11.4.0/bin/g++")
        set(GCC_TOOLCHAIN_PATH "/opt/gcc-11.4.0")
      else()
        # Find the system g++ and derive the toolchain root
        find_program(GCC_BIN_PATH NAMES g++)
        if(GCC_BIN_PATH)
          get_filename_component(GCC_BIN_DIR "${GCC_BIN_PATH}" DIRECTORY)
          get_filename_component(GCC_TOOLCHAIN_PATH "${GCC_BIN_DIR}" DIRECTORY)
        endif()
      endif()
    endif()
    if(GCC_TOOLCHAIN_PATH AND EXISTS "${GCC_TOOLCHAIN_PATH}/lib64/libstdc++.so")
      set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} --gcc-toolchain=${GCC_TOOLCHAIN_PATH}")
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --gcc-toolchain=${GCC_TOOLCHAIN_PATH}")
      message(STATUS "WITH_DCU: Using GCC toolchain for libstdc++: ${GCC_TOOLCHAIN_PATH}")
    endif()
    message(STATUS "WITH_DCU: Using DTK clang as host compiler: ${CMAKE_CXX_COMPILER}")
  else()
    message(WARNING "WITH_DCU: DTK clang not found at ${DTK_ROOT}/llvm/bin/clang, falling back to GCC")
  endif()
else()
execute_process(COMMAND /usr/bin/gcc --version OUTPUT_VARIABLE GCC_VERSION_USR_BIN ERROR_QUIET)
execute_process(COMMAND /usr/local/bin/gcc --version OUTPUT_VARIABLE GCC_VERSION_USR_LOCAL ERROR_QUIET)

# Extract version numbers
string(REGEX MATCH "[0-9]+\.[0-9]+\.[0-9]+" GCC_VERSION_USR_BIN "${GCC_VERSION_USR_BIN}")
string(REGEX MATCH "[0-9]+\.[0-9]+\.[0-9]+" GCC_VERSION_USR_LOCAL "${GCC_VERSION_USR_LOCAL}")

# Check if default GCC version is less than 11 (requires GCC 11+)
string(REGEX MATCH "^[0-9]+" GCC_MAJOR_VERSION_USR_BIN "${GCC_VERSION_USR_BIN}")
if(GCC_MAJOR_VERSION_USR_BIN LESS 11)
    if(GCC_VERSION_USR_LOCAL GREATER GCC_VERSION_USR_BIN)
        set(CMAKE_C_COMPILER /usr/local/bin/gcc)
        set(CMAKE_CXX_COMPILER /usr/local/bin/g++)
        message(STATUS "Using newer GCC from /usr/local/bin (version ${GCC_VERSION_USR_LOCAL})")
    else()
        set(CMAKE_C_COMPILER /usr/bin/gcc)
        set(CMAKE_CXX_COMPILER /usr/bin/g++)
        message(STATUS "Using system GCC from /usr/bin (version ${GCC_VERSION_USR_BIN})")
    endif()
else()
    message(STATUS "Using system GCC (version ${GCC_VERSION_USR_BIN}) - meets minimum requirements")
endif()
endif()

message(STATUS "Using compiler: ${CMAKE_CXX_COMPILER}")

# support NVIDIA GPU
option(WITH_CUDA "Enable CUDA" ON)

# support Huawei NPU
option(WITH_ACL "Enable Ascend" OFF)

# support Tencent ZiXiao
option(WITH_TOPS "Enable Tops" OFF)

# support Baidu Kunlun XPU (P800 / KL3)
option(WITH_KUNLUN "Enable Kunlun XPU" OFF)

# support Hygon DCU (HIP/ROCm)
option(WITH_DCU "Enable Hygon DCU" OFF)

# Selecting a non-CUDA backend disables the CUDA default.
if(WITH_KUNLUN OR WITH_ACL OR WITH_TOPS OR WITH_DCU)
  set(WITH_CUDA OFF CACHE BOOL "Enable CUDA" FORCE)
endif()

option(WITH_TESTING "Enable testing" OFF)
option(WITH_STANDALONE_TEST "Enable standalone testing" OFF)
option(WITH_EVENT_RECORD "Enable event record" OFF)
# NOTE: the prefix-cache clear used to be a compile-time switch (WITH_CLEAR_CACHE ->
# -DCLEAR_CACHE) triggered by a magic 2-token payload. It is now a runtime path gated
# by req_ctx and reachable only through the loopback-only /clear_cache endpoint, so no
# build option is needed and no binary clears the cache by accident.
option(WITH_LIGHTLY_CI_TEST "Enable lightly ci test" ON)
option(WITH_BOOST "Enable Boost" ON)
option(WITH_FLASH_ATTN_CACHE "Enable block table-based KV cache management for Flash Attention" ON)
option(WITH_DEEPEP "Enable DeepEP module" ON)


# Enable use of Tencent internal libraries, for example, Tencent nameserver Polaris
option(WITH_INTERNAL_LIBRARIES "Enable use of Tencent internal libraries" OFF)
if(WITH_INTERNAL_LIBRARIES)
  add_compile_definitions(WITH_INTERNAL_LIBRARIES)
  message(STATUS "WITH_INTERNAL_LIBRARIES is ON: Tencent internal libraries (e.g. Polaris) will be used.")
else()
  message(STATUS "WITH_INTERNAL_LIBRARIES is OFF: Tencent internal libraries (e.g. Polaris) will NOT be used.")
endif()

# Capture git HEAD short hash at configure time + a build timestamp so the
# binary self-identifies on startup. Used by InferenceEngine::Initialize to
# log a single-line build-id banner — answers "is this binary actually the
# one I just built?" without diffing .so timestamps or strings on the host.
# This runs before project(), which initializes PROJECT_SOURCE_DIR.
execute_process(
  COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=12 HEAD
  OUTPUT_VARIABLE KLLM_BUILD_GIT_HASH
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
execute_process(
  COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" diff-index --quiet HEAD --
  RESULT_VARIABLE KLLM_BUILD_GIT_DIRTY_RC
  ERROR_QUIET
)
if(NOT KLLM_BUILD_GIT_HASH)
  set(KLLM_BUILD_GIT_HASH "unknown")
endif()
if(NOT KLLM_BUILD_GIT_DIRTY_RC EQUAL 0)
  set(KLLM_BUILD_GIT_HASH "${KLLM_BUILD_GIT_HASH}-dirty")
endif()
string(TIMESTAMP KLLM_BUILD_TIMESTAMP "%Y-%m-%d %H:%M:%S")
message(STATUS "Build id: ${KLLM_BUILD_GIT_HASH} @ ${KLLM_BUILD_TIMESTAMP}")

# Build external libraries statically by default
set(BUILD_SHARED_LIBS OFF)

# Export compile commands for clangd / IDE support (Ninja & Makefile generators)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# Demote imported targets' include dirs from -isystem to -I.
# Why: imported targets (Torch/protobuf/OpenSSL/etc.) found at /usr/include propagate
# `-isystem /usr/include`, which moves /usr/include ahead of /usr/include/c++/12 in
# GCC's search order and breaks `#include_next <math.h>` inside <cmath>. With -I,
# GCC keeps /usr/include in its default last position and #include_next works.
set(CMAKE_NO_SYSTEM_FROM_IMPORTED TRUE)
set(CXX_STD "17" CACHE STRING "C++ standard")

if(WITH_CUDA)
  # support NVIDIA GPU
  project(ksana_llm LANGUAGES CXX CUDA)
elseif(WITH_DCU)
  # support Hygon DCU via HIP/ROCm
  # HIP compiler probes need explicit DTK comgr config paths before the ABI is known.
  list(APPEND CMAKE_PREFIX_PATH "${HIP_PATH}"
    "${DTK_ROOT}/dcc/comgr/lib64/cmake/amd_comgr"
    "${DTK_ROOT}/dcc/comgr/lib/cmake/amd_comgr")
  # HIP compiler probes use a nested project; retain the detected dependency paths.
  list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES CMAKE_PREFIX_PATH)
  # HIP architecture and toolchain inputs must precede project().
  if(NOT HIP_ARCHITECTURES)
    set(HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
  endif()
  if(NOT HIP_ARCHITECTURES)
    find_program(_hygon_rocminfo NAMES rocminfo HINTS "${HIP_PATH}/bin" "${DTK_ROOT}/bin")
    if(_hygon_rocminfo)
      execute_process(COMMAND "${_hygon_rocminfo}" RESULT_VARIABLE _hygon_rocminfo_result
        OUTPUT_VARIABLE _hygon_rocminfo_output ERROR_QUIET)
      if(_hygon_rocminfo_result EQUAL 0)
        string(REGEX MATCHALL "gfx[0-9a-f]+" HIP_ARCHITECTURES "${_hygon_rocminfo_output}")
        list(REMOVE_ITEM HIP_ARCHITECTURES gfx000)
        list(REMOVE_DUPLICATES HIP_ARCHITECTURES)
      endif()
    endif()
  endif()
  if(NOT HIP_ARCHITECTURES MATCHES "^gfx[0-9a-f]+$")
    message(FATAL_ERROR "DCU requires one base HIP architecture; set -DHIP_ARCHITECTURES=gfx... (got '${HIP_ARCHITECTURES}')")
  endif()
  if(CMAKE_HIP_ARCHITECTURES AND NOT CMAKE_HIP_ARCHITECTURES STREQUAL HIP_ARCHITECTURES)
    message(FATAL_ERROR "HIP_ARCHITECTURES and CMAKE_HIP_ARCHITECTURES must select the same DCU architecture")
  endif()
  set(CMAKE_HIP_ARCHITECTURES "${HIP_ARCHITECTURES}")
  set(CMAKE_HIP_STANDARD "${CXX_STD}")
  set(CMAKE_HIP_STANDARD_REQUIRED ON)

  # Preserve CMake's HIPFLAGS import on the first HIP language initialization.
  if(GCC_TOOLCHAIN_PATH)
    if(DEFINED CMAKE_HIP_FLAGS)
      if(NOT CMAKE_HIP_FLAGS MATCHES "--gcc-toolchain=")
        string(APPEND CMAKE_HIP_FLAGS " --gcc-toolchain=${GCC_TOOLCHAIN_PATH}")
      endif()
    elseif(NOT "$ENV{HIPFLAGS} ${CMAKE_HIP_FLAGS_INIT}" MATCHES "--gcc-toolchain=")
      string(APPEND CMAKE_HIP_FLAGS_INIT " --gcc-toolchain=${GCC_TOOLCHAIN_PATH}")
    endif()
  endif()
  project(ksana_llm LANGUAGES C CXX HIP)
elseif(WITH_ACL)
  # support Huawei NPU
  set(ASCEND_PRODUCT_TYPE "ascend910")
  set(ASCEND_PLATFORM_NAME "Ascend910B2C")
  set(ASCEND_CORE_TYPE "AiCore")
  set(ASCEND_RUN_MODE "ONBOARD")
  set(ASCEND_INSTALL_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  set(CCE_CMAKE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake/module)
  list(APPEND CMAKE_MODULE_PATH ${CCE_CMAKE_PATH})

  # NOTE(karlluo): languages cce need configured cmake module before
  project(ksana_llm LANGUAGES CCE CXX)

elseif(WITH_TOPS)
  # support Tencent ZiXiao
  set(ARCH "gcu300")
  set(CMAKE_TOPS_COMPILER_TOOLKIT_ROOT "/opt/tops")
  list(APPEND CMAKE_MODULE_PATH "/opt/tops/cmake_modules")
  include(FindTOPS)
  project(ksana_llm LANGUAGES CXX TOPS)
elseif(WITH_KUNLUN)
  # support Baidu Kunlun XPU (P800 / KL3)
  # XPU kernels (.xpu files) require custom compilation via xpu-clang
  # defined in cmake/kunlun.cmake using add_custom_command
  # Only declare CXX language here (consistent with ZiXiao early stage)
  set(XPU_ARCH "kl3")
  project(ksana_llm LANGUAGES CXX)
else()
  message(FATAL_ERROR "No supported platform selected; enable CUDA, ACL, TOPS, Kunlun, or DCU")
endif()

if(NOT WITH_CUDA AND NOT WITH_ACL AND NOT WITH_TOPS AND NOT WITH_KUNLUN AND NOT WITH_DCU)
  message(FATAL_ERROR "No platform selected")
endif()

# sccache: launcher must be set before the first language check (HIP before
# project(), where the language is initialized), path normalization after the
# roots are known, before the first target exists. Explicit path: cmake/ is not
# on CMAKE_MODULE_PATH yet on the CUDA/Kunlun branches.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ccache.cmake)
ksana_sccache_enable_launcher()
ksana_sccache_enable_path_remap()

set(USE_CXX11_ABI, "False")

# prepare ABI version
# torch's import banner (torch_xmlir prints a library-load warning on stdout) is
# prepended to the probe output, so comparing the whole string against "True" never
# matches and the build silently falls back to the old std::string ABI. That produces
# objects that cannot link against an ABI=1 torch. Take the LAST line, which is the
# actual value, and fail loudly if it is neither True nor False.
execute_process(COMMAND python "-c" "import torch;print(torch._C._GLIBCXX_USE_CXX11_ABI,end='');"
  RESULT_VARIABLE _PYTHON_SUCCESS
  OUTPUT_VARIABLE _CXX11_ABI_RAW)
if(NOT _PYTHON_SUCCESS EQUAL 0)
  message(FATAL_ERROR "run python -c \"import torch;print(torch._C._GLIBCXX_USE_CXX11_ABI,end='');\" failed.")
endif()
string(REGEX MATCH "(True|False)[ \t\r\n]*$" _CXX11_ABI_MATCH "${_CXX11_ABI_RAW}")
# Check for an empty match: CMake treats a valid "False" match as boolean false.
if("${_CXX11_ABI_MATCH}" STREQUAL "")
  message(FATAL_ERROR "Could not parse torch._C._GLIBCXX_USE_CXX11_ABI from probe output:\n${_CXX11_ABI_RAW}")
endif()
set(USE_CXX11_ABI "${CMAKE_MATCH_1}")
set(_KSANA_COMPILE_CXX11_ABI "${USE_CXX11_ABI}")

# set compiler flags
if("${USE_CXX11_ABI}" STREQUAL "True")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)
  message(STATUS "Compile with CXX11 ABI")
else()
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
  message(STATUS "Compile without CXX11 ABI")
endif()

set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Where third-party dependencies land. Overridable on purpose: deleting a build
# directory otherwise throws away 24 downloads plus the Mooncake and DeepGEMM
# builds, which measured 359s of a 485s configure. Point both at a per-host
# directory outside the build tree to keep one prebuilt copy across build trees.
#
# Resolution order, same convention as KSANA_TRITON_KERNEL_PATH:
#   1. -DTHIRD_PARTY_PATH=... / -DKSANA_FETCHCONTENT_DIR=...
#   2. env KSANA_DEPS_DIR -> ${KSANA_DEPS_DIR}/third_party and ${KSANA_DEPS_DIR}/_deps
#   3. env KSANA_CACHE_ROOT -> ${KSANA_CACHE_ROOT}/deps[<suffix>]/...
#   4. $HOME/.cache/KsanaLLM/deps[<suffix>]/...  (outside every build tree, so
#      deleting a build no longer discards the 24 downloads and the Mooncake and
#      DeepGEMM builds, measured 359s of a 485s configure)
#
# The default carries a per-generator suffix. Every FetchContent sub-build stores
# its generator in its own CMakeCache, so a tree built with Makefiles cannot be
# reused by Ninja -- cmake fails with "generator : Ninja does not match the
# generator used previously". Sharing one default made the documented `-G Ninja`
# fail out of the box on any host that had ever built with Makefiles.
# Makefiles keeps the unsuffixed path so existing caches are not orphaned; every
# other generator gets its own subtree.
if(CMAKE_GENERATOR MATCHES "Makefiles")
  set(_ksana_gen_suffix "")
else()
  string(TOLOWER "${CMAKE_GENERATOR}" _ksana_gen_tag)
  string(REGEX REPLACE "[^a-z0-9]+" "-" _ksana_gen_tag "${_ksana_gen_tag}")
  string(REGEX REPLACE "^-+|-+$" "" _ksana_gen_tag "${_ksana_gen_tag}")
  set(_ksana_gen_suffix "-${_ksana_gen_tag}")
endif()
if(DEFINED ENV{KSANA_DEPS_DIR} AND NOT "$ENV{KSANA_DEPS_DIR}" STREQUAL "")
  get_filename_component(_ksana_deps_root "$ENV{KSANA_DEPS_DIR}" ABSOLUTE)
elseif(DEFINED ENV{KSANA_CACHE_ROOT} AND NOT "$ENV{KSANA_CACHE_ROOT}" STREQUAL "")
  get_filename_component(_ksana_deps_root
    "$ENV{KSANA_CACHE_ROOT}/deps${_ksana_gen_suffix}" ABSOLUTE)
elseif(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
  get_filename_component(_ksana_deps_root
    "$ENV{HOME}/.cache/KsanaLLM/deps${_ksana_gen_suffix}" ABSOLUTE)
else()
  set(_ksana_deps_root "${CMAKE_BINARY_DIR}")
endif()
set(_ksana_default_third_party "${_ksana_deps_root}/third_party")
set(_ksana_default_fetch "${_ksana_deps_root}/_deps")
set(THIRD_PARTY_PATH "${_ksana_default_third_party}" CACHE PATH
  "Where third-party dependencies are downloaded, built and installed")
set(KSANA_FETCHCONTENT_DIR "${_ksana_default_fetch}" CACHE PATH
  "Where FetchContent stages its downloads; hoist alongside THIRD_PARTY_PATH to share")
# FORCE: derived, so it must follow KSANA_FETCHCONTENT_DIR on every reconfigure
# instead of keeping whatever the first configure stored.
set(FETCHCONTENT_BASE_DIR "${KSANA_FETCHCONTENT_DIR}" CACHE PATH
  "FetchContent staging directory (derived from KSANA_FETCHCONTENT_DIR)" FORCE)
message(STATUS "THIRD_PARTY_PATH: ${THIRD_PARTY_PATH}")
message(STATUS "FETCHCONTENT_BASE_DIR: ${FETCHCONTENT_BASE_DIR}")
message(STATUS "Generator: ${CMAKE_GENERATOR} (dependency tree selected accordingly)")

find_package(Git REQUIRED)

# Download ARIAL.TTF font file for arc_hunyuan_video plugin
set(ARIAL_TTF_URL "https://raw.githubusercontent.com/TencentARC/ARC-Hunyuan-Video-7B/refs/heads/master/ARIAL.TTF")
set(ARIAL_TTF_DEST "${PROJECT_SOURCE_DIR}/python/ksana_plugin/arc_hunyuan_video/ARIAL.TTF")

if(NOT EXISTS ${ARIAL_TTF_DEST})
  message(STATUS "Downloading ARIAL.TTF font file...")
  file(DOWNLOAD ${ARIAL_TTF_URL} ${ARIAL_TTF_DEST}
       SHOW_PROGRESS
       STATUS DOWNLOAD_STATUS
       TIMEOUT 60)

  list(GET DOWNLOAD_STATUS 0 STATUS_CODE)
  list(GET DOWNLOAD_STATUS 1 ERROR_MESSAGE)

  if(NOT STATUS_CODE EQUAL 0)
    message(WARNING "Failed to download ARIAL.TTF: ${ERROR_MESSAGE}")
    message(WARNING "You may need to download it manually from ${ARIAL_TTF_URL}")
  else()
    message(STATUS "Successfully downloaded ARIAL.TTF to ${ARIAL_TTF_DEST}")
  endif()
else()
  message(STATUS "ARIAL.TTF already exists at ${ARIAL_TTF_DEST}")
endif()

if(WITH_CUDA)
  # dedicate for Nvidia GPU
  option(CUDA_PTX_VERBOSE_INFO "build nvidia kernels with detailed ptx info" OFF)
  find_package(CUDA 11.8 REQUIRED)
  find_package(NCCL REQUIRED)

  if(NOT DEFINED SM OR "${SM}" STREQUAL "")
    message(STATUS "finding sm with ${PROJECT_SOURCE_DIR}/tools/get_nvidia_gpu_properties.py")
    execute_process(COMMAND python ${PROJECT_SOURCE_DIR}/tools/get_nvidia_gpu_properties.py OUTPUT_VARIABLE SM OUTPUT_STRIP_TRAILING_WHITESPACE)
    message(STATUS "Auto detect SM is ${SM}")
  endif()

  if(WITH_FLASH_ATTN_CACHE)
    # Enable block table-based KV cache management.
    # This is supported by all Flash Attention implementations except official Flash Attention versions < 2.6.
    # Block table approach provides better memory efficiency and supports variable sequence lengths.
    add_definitions("-DENABLE_FLASH_ATTN_WITH_CACHE")
    message(STATUS "Flash Attention with block table-based KV cache: ENABLED")
  else()
    message(STATUS "Flash Attention with block table-based KV cache: DISABLED")
  endif()
  # 根据SM变量选择合适的CUDA架构
  if(NOT DEFINED SM)
    set(SM "90a")  # 默认使用90a
  endif()
  # Check whether Hopper (SM90/90a) is among the requested architectures; Flash Attention 3 needs it
  # 支持多SM模式，如 -DSM=80,86,89,90,90a
  set(_has_hopper FALSE)
  if("${SM}" MATCHES ",")
    string(REPLACE "," ";" _sm_check_list "${SM}")
  else()
    set(_sm_check_list "${SM}")
  endif()
  foreach(_sm_val IN LISTS _sm_check_list)
    if(_sm_val STREQUAL "90" OR _sm_val STREQUAL "90a")
      set(_has_hopper TRUE)
    endif()
  endforeach()
  if(_has_hopper)
    message(STATUS "Hopper architecture detected in SM=${SM}, enabling Flash Attention 3...")
    include(FlashAttention3AutoBuild)
    check_flash_attn_3_available(FA3_AVAILABLE)
    if(NOT FA3_AVAILABLE)
      message(STATUS "Flash Attention 3 not found, setting up auto build...")
      auto_build_flash_attn_3()
    endif()
  else()
    message(STATUS "Flash Attention 3 disabled for SM${SM} architecture (requires Hopper SM90+)")
  endif()
elseif(WITH_DCU)
  # dedicate for Hygon DCU
  find_package(RCCL REQUIRED)
endif()

# Set TritonKernel Path. Same selection as TritonWrapper::InitKernelsDir so
# cmake and runtime always agree on ONE directory.
#   1. ${KSANA_TRITON_KERNEL_PATH}/triton_kernel_files  (env non-empty; used as-is)
#   2. ${KSANA_CACHE_ROOT}/triton[/sm<SM>]/triton_kernel_files     (shared root)
#   3. $HOME/.cache/KsanaLLM/triton[/sm<SM>]/triton_kernel_files   (default)
#
# The /sm<SM> component only applies to the shared defaults (2, 3). A caller that
# sets KSANA_TRITON_KERNEL_PATH has already chosen a layout — CI points it at a
# build directory that a downloaded tarball fills flat — so appending a segment
# there would send the generator to a different (empty) directory than the one
# the artifacts actually live in. Verified the hard way: every Triton test then
# fails with "Failed to find triton kernel artifact ... under .../sm90/...".
#
# Why the defaults carry the architecture at all: the "kernels already generated"
# stamp hashes the kernel SOURCE only and carries no architecture, and the
# generator compiles for whichever card it runs on. One host building two
# architectures into one shared root would have the second build trust the
# first build's stamp and pick up cubins for the wrong arch.
# Set KSANA_TRITON_NO_SM_SUFFIX=1 to keep the flat layout (single-arch hosts).
# FORCE so a leftover CACHE from a previous layout cannot keep generating into
# the wrong tree.
set(TRITON_KERNEL_DIRNAME "triton_kernel_files")
set(_ksana_triton_sm "")
# Empty-but-defined counts as unset, so "KSANA_TRITON_NO_SM_SUFFIX=" does not
# silently move the tree; only a non-empty value other than 0/OFF opts out.
set(_ksana_no_sm_env "$ENV{KSANA_TRITON_NO_SM_SUFFIX}")
if(NOT _ksana_no_sm_env STREQUAL ""
   AND NOT _ksana_no_sm_env STREQUAL "0"
   AND NOT _ksana_no_sm_env STREQUAL "OFF")
  set(_ksana_triton_flat TRUE)
else()
  set(_ksana_triton_flat FALSE)
endif()
if(NOT _ksana_triton_flat AND NOT "${SM}" STREQUAL "")
  # "90a" -> "90", "80,86,89" -> "80-86-89": one directory per build, not per card.
  set(_ksana_triton_sm "${SM}")
  string(REPLACE "," "-" _ksana_triton_sm "${_ksana_triton_sm}")
  string(REGEX REPLACE "[^0-9-]" "" _ksana_triton_sm "${_ksana_triton_sm}")
  if(NOT _ksana_triton_sm STREQUAL "")
    set(_ksana_triton_sm "/sm${_ksana_triton_sm}")
  endif()
endif()
if(DEFINED ENV{KSANA_TRITON_KERNEL_PATH} AND NOT "$ENV{KSANA_TRITON_KERNEL_PATH}" STREQUAL "")
  get_filename_component(_ksana_triton_kernel_path
    "$ENV{KSANA_TRITON_KERNEL_PATH}/${TRITON_KERNEL_DIRNAME}" ABSOLUTE)
elseif(DEFINED ENV{KSANA_CACHE_ROOT} AND NOT "$ENV{KSANA_CACHE_ROOT}" STREQUAL "")
  get_filename_component(_ksana_triton_kernel_path
    "$ENV{KSANA_CACHE_ROOT}/triton${_ksana_triton_sm}/${TRITON_KERNEL_DIRNAME}" ABSOLUTE)
elseif(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
  get_filename_component(_ksana_triton_kernel_path
    "$ENV{HOME}/.cache/KsanaLLM/triton${_ksana_triton_sm}/${TRITON_KERNEL_DIRNAME}" ABSOLUTE)
else()
  get_filename_component(_ksana_triton_kernel_path
    "${CMAKE_BINARY_DIR}/../${TRITON_KERNEL_DIRNAME}" ABSOLUTE)
endif()
set(TRITON_KERNEL_PATH "${_ksana_triton_kernel_path}" CACHE PATH "Path to TritonKernel files" FORCE)
message(STATUS "Setting TRITON_KERNEL_PATH: ${TRITON_KERNEL_PATH}")
execute_process(COMMAND ${CMAKE_COMMAND} -E make_directory ${TRITON_KERNEL_PATH})
# setup.py packaging may not have KSANA_TRITON_KERNEL_PATH; it copies from this record.
file(WRITE "${CMAKE_BINARY_DIR}/triton_kernel_path.txt" "${TRITON_KERNEL_PATH}\n")
# Bake cmake TRITON_KERNEL_PATH (absolute) into C++ as the runtime default.
add_compile_definitions("TRITON_KERNEL_PATH=\"${TRITON_KERNEL_PATH}\"")

# TRITON_KERNEL_PATH depends on SM, so the sccache shared-path check can only run
# now (it needs both the final path and the base directories).
ksana_sccache_check_shared_paths()

if(WITH_BOOST)
  include(external/boost)
endif()

# LLM_kernels 内部做 find_package(Torch) + enable_language(CUDA)，
# Kunlun 路径不使用 LLM_kernels（算子使用 xdnn/xblas/xinfer 等昆仑算子库），跳过编译。
# 但仍需加 include 路径，否则公共头文件里的 nvidia-only include 会找不到。
if(NOT WITH_KUNLUN)
  include(LLM_kernels)
else()
  include_directories(3rdparty/LLM_kernels)
endif()
include(base)

# set compiler flags
# -fno-plt: avoid PLT-relative relocations that overflow when .text > 2GB
# in multi-SM builds (fatbinaries for 5 architectures make .so very large).
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -g3 -DWMMA -gdwarf-4 -gstrict-dwarf -fno-plt")
set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -Wall -O0 -gdwarf-4 -gstrict-dwarf")
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -gdwarf-4 -gstrict-dwarf")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g3 -DWMMA -gdwarf-4 -gstrict-dwarf -fno-plt")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ggdb -O3 -Werror=return-type -Wall -Wno-strict-aliasing -Wno-pointer-arith -Wno-ignored-attributes -Wno-deprecated -finline-functions -Wno-unknown-pragmas -Wno-pointer-arith -Wno-attributes -Wno-abi-tag")
if(WITH_DCU)
  # DTK clang reports false-positive -Wreturn-type diagnostics in third-party void functions.
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-error=return-type -Wno-unknown-warning-option")
endif()
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -Wall -O0 -gdwarf-4 -gstrict-dwarf")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -gdwarf-4 -gstrict-dwarf")

set(CMAKE_CXX_STANDARD ${CXX_STD})
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD ${CXX_STD})
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_INSTALL_RPATH $ORIGIN)

if(WITH_TESTING)
  SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage")
  SET(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fprofile-arcs -ftest-coverage")
  if(WITH_DCU)
    # HIP shared-library links do not inherit C/CXX coverage flags.
    SET(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} --coverage")
  endif()
endif()

message(STATUS "Build mode: ${CMAKE_BUILD_TYPE}")
message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")
message(STATUS "CMAKE_CXX_FLAGS_DEBUG: ${CMAKE_CXX_FLAGS_DEBUG}")
message(STATUS "CMAKE_CXX_FLAGS_RELEASE: ${CMAKE_CXX_FLAGS_RELEASE}")

if(WITH_CUDA)
  include(nvidia)
endif()

if(WITH_DCU)
  include(hygon)
endif()

if(WITH_ACL)
  include(ascend)
endif()

if(WITH_TOPS)
  include(zixiao)
endif()

if(WITH_KUNLUN)
  include(kunlun)
endif()

# set cmake output path
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# set include headers
set(COMMON_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/src
)

# set headers
if(WITH_DCU)
  include_directories(BEFORE ${HIP_INC_DIRS})
endif()
include_directories(
  ${COMMON_HEADER_DIRS}
  ${CUDA_INC_DIRS}
  ${ACL_INC_DIRS}
  ${TOPS_INC_DIRS}
)
# XPU SDK headers — treat as system headers to suppress warnings from vendor code
include_directories(SYSTEM ${XPU_INC_DIRS})

# set linked libraries
link_directories(
  ${CUDA_LIB_DIRS}
  ${ACL_LIB_DIRS}
  ${TOPS_LIB_DIRS}
  ${XPU_LIB_DIRS}
  ${HIP_LIB_DIRS}
)

if(WITH_TESTING)
  enable_testing()
  include(external/gtest)
endif()

if(WITH_EVENT_RECORD)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DENABLE_RECORD_EVENT")
endif()

# NOTE(karlluo): for PyTorch 2.7.1, torch/share/cmake/Caffe2/public/cuda.cmake's nvtx path depends on
# variable USE_SYSTEM_NVTX, we set it on to use system nvtx.
set(USE_SYSTEM_NVTX ON)

# include torch
set(PYTHON_PATH "python" CACHE STRING "Python path")

# Kunlun: TORCH_INCLUDE_DIRS / TORCH_LIBRARIES / Python3 set in cmake/kunlun.cmake (included above).
if(WITH_KUNLUN)
  # Use SYSTEM so torch's bundled headers (torch 2.9 ships fmt v11 and protobuf
  # v3.13 .pb.h under torch/include) go on the -isystem path and do NOT shadow
  # the project's own fmt/protobuf deps, which are on the plain -I path. Mirrors
  # the non-Kunlun branch below.
  include_directories(SYSTEM ${TORCH_INCLUDE_DIRS})
  include_directories(${Python3_INCLUDE_DIRS})
else() # ---- 以下为原有 CUDA/ACL/TOPS 路径，不改动 ----

execute_process(COMMAND ${PYTHON_PATH} "-c" "from __future__ import print_function; import torch; print(torch.__version__,end='');"
  RESULT_VARIABLE _PYTHON_SUCCESS
  OUTPUT_VARIABLE TORCH_VERSION)

if(TORCH_VERSION VERSION_LESS "1.5.0")
  message(FATAL_ERROR "PyTorch >= 1.5.0 is needed for TorchScript mode.")
endif()
if(TORCH_VERSION VERSION_GREATER_EQUAL "2.2.0")
    add_definitions("-DENABLE_FP8_TORCH")
endif()

execute_process(COMMAND ${PYTHON_PATH} "-c" "from __future__ import print_function; import os; import torch;
print(os.path.dirname(torch.__file__),end='');"
  RESULT_VARIABLE _PYTHON_SUCCESS
  OUTPUT_VARIABLE TORCH_DIR)

if(NOT _PYTHON_SUCCESS MATCHES 0)
  message(FATAL_ERROR "Torch config Error.")
endif()

list(APPEND CMAKE_PREFIX_PATH ${TORCH_DIR})

if(WITH_CUDA OR WITH_ACL OR WITH_TOPS)
  # Save our CMAKE_CUDA_ARCHITECTURES before find_package(Torch) — Torch may overwrite it
  set(_SAVED_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  set(_SAVED_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
  set(_SAVED_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE}")
  set(_SAVED_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG}")

  find_package(Torch REQUIRED)

  # After find_package(Torch), PyTorch's TorchConfig.cmake / Caffe2 cuda.cmake may:
  #   1. Overwrite CMAKE_CUDA_ARCHITECTURES with Torch's own build-time architectures
  #   2. Inject -gencode flags into CMAKE_CUDA_FLAGS (global, affects ALL targets)
  #   3. Set INTERFACE_COMPILE_OPTIONS on torch_cuda target (propagated via target_link_libraries)
  # All three break per-target CUDA_ARCHITECTURES and may cause missing kernel images.

  # Restore CMAKE_CUDA_ARCHITECTURES to our own setting
  set(CMAKE_CUDA_ARCHITECTURES "${_SAVED_CUDA_ARCHITECTURES}")
  message(STATUS "Restored CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")

  # Restore CMAKE_CUDA_FLAGS (remove any -gencode Torch injected)
  set(CMAKE_CUDA_FLAGS "${_SAVED_CUDA_FLAGS}")
  set(CMAKE_CUDA_FLAGS_RELEASE "${_SAVED_CUDA_FLAGS_RELEASE}")
  set(CMAKE_CUDA_FLAGS_DEBUG "${_SAVED_CUDA_FLAGS_DEBUG}")
  message(STATUS "Restored CMAKE_CUDA_FLAGS: ${CMAKE_CUDA_FLAGS}")

  # Clean torch_cuda INTERFACE_COMPILE_OPTIONS to prevent -gencode propagation
  # via target_link_libraries, which would override per-target CUDA_ARCHITECTURES
  # on SM-specific kernels (e.g., flash_sparse_mla=90a, blockwise_gemm=90/90a).
  foreach(_torch_tgt torch_cuda torch_cuda_cu torch_cuda_cpp)
    if(TARGET ${_torch_tgt})
      get_target_property(_opts ${_torch_tgt} INTERFACE_COMPILE_OPTIONS)
      if(_opts)
        list(FILTER _opts EXCLUDE REGEX "-gencode")
        set_target_properties(${_torch_tgt} PROPERTIES INTERFACE_COMPILE_OPTIONS "${_opts}")
      endif()
    endif()
  endforeach()
  message(STATUS "Cleaned -gencode flags from Torch CUDA targets")
else()
  message(STATUS "Skipping main project find_package(Torch) for non-CUDA/ACL/TOPS backend (current: WITH_KUNLUN=${WITH_KUNLUN})")
endif()

execute_process(COMMAND ${PYTHON_PATH} "-c" "from __future__ import print_function; from distutils import sysconfig;
print(sysconfig.get_python_inc());"
  RESULT_VARIABLE _PYTHON_SUCCESS
  OUTPUT_VARIABLE PY_INCLUDE_DIR)

if(NOT _PYTHON_SUCCESS MATCHES 0)
  message(FATAL_ERROR "Python config Error.")
endif()

# Same banner caveat as the probe above: parse the trailing True/False, not the whole
# output, and keep the previously detected value when this second probe is absent.
execute_process(COMMAND ${PYTHON_PATH} "-c" "from __future__ import print_function; import torch;
print(torch._C._GLIBCXX_USE_CXX11_ABI,end='');"
  RESULT_VARIABLE _PYTHON_SUCCESS
  OUTPUT_VARIABLE _CXX11_ABI_RAW2)
string(REGEX MATCH "(True|False)[ \t\r\n]*$" _CXX11_ABI_MATCH2 "${_CXX11_ABI_RAW2}")
if(WITH_KUNLUN AND (NOT _PYTHON_SUCCESS EQUAL 0 OR "${_CXX11_ABI_MATCH2}" STREQUAL ""))
  message(FATAL_ERROR "Cannot determine the selected PYTHON_PATH Torch ABI for the Kunlun build.")
endif()
if(NOT "${_CXX11_ABI_MATCH2}" STREQUAL "")
  set(_KSANA_SELECTED_TORCH_ABI "${CMAKE_MATCH_1}")
  if(WITH_KUNLUN AND NOT "${_KSANA_SELECTED_TORCH_ABI}" STREQUAL "${_KSANA_COMPILE_CXX11_ABI}")
    message(FATAL_ERROR
      "Kunlun Torch ABI mismatch: python reports ${_KSANA_COMPILE_CXX11_ABI}, "
      "but PYTHON_PATH=${PYTHON_PATH} reports ${_KSANA_SELECTED_TORCH_ABI}. "
      "Use the same Torch environment for both interpreters.")
  endif()
  set(USE_CXX11_ABI "${_KSANA_SELECTED_TORCH_ABI}")
endif()
include_directories(${PY_INCLUDE_DIR})
# Use SYSTEM to avoid torch's bundled headers (e.g. protobuf) shadowing local deps.
include_directories(SYSTEM ${TORCH_DIR}/include/torch/csrc/api/include/)
include_directories(SYSTEM ${TORCH_DIR}/include/)
find_library(TORCH_PYTHON_LIBRARY NAMES torch_python PATHS "${TORCH_DIR}/lib" NO_DEFAULT_PATH)
find_package(PythonLibs REQUIRED)

# NOTE(karlluo): for NPU environment openssl conflict with conda's ssl, take conda's ssl as libs
if(WITH_ACL AND WITH_TRPC_ENDPOINT)
  set(PY_LIB_DIR "")
  get_filename_component(PY_LIB_DIR ${PYTHON_LIBRARY} DIRECTORY)
  message(STATUS "WITH_TRPC_ENDPOINT using PY_LIB_DIR: " ${PY_LIB_DIR})
  link_directories(${PY_LIB_DIR})
endif()

include_directories(${PYTHON_INCLUDE_DIRS})
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

# Strip /usr/include from imported targets' SYSTEM include dirs.
# Why: when CMake propagates `-isystem /usr/include` (from OpenSSL/ZLIB/etc. found at
# /usr/include) to CUDA targets, GCC re-orders /usr/include in its search chain and
# `#include_next <math.h>` in <cmath> can no longer locate /usr/include/math.h.
function(_ksana_strip_usr_include_from_target tgt)
  if(NOT TARGET ${tgt})
    return()
  endif()
  foreach(_prop INTERFACE_INCLUDE_DIRECTORIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
    get_target_property(_dirs ${tgt} ${_prop})
    if(_dirs)
      list(REMOVE_ITEM _dirs "/usr/include")
      set_target_properties(${tgt} PROPERTIES ${_prop} "${_dirs}")
    endif()
  endforeach()
endfunction()
foreach(_tgt OpenSSL::SSL OpenSSL::Crypto ZLIB::ZLIB CURL::libcurl)
  _ksana_strip_usr_include_from_target(${_tgt})
endforeach()
endif()

add_subdirectory(3rdparty)
add_subdirectory(examples)

# Mooncake real store 后端：cmake/make 默认 mock；whl 打包由 setup.py 打开。
option(USE_MOONCAKE_REAL_STORE "Enable Mooncake real store backend" OFF)

add_subdirectory(csrc)
