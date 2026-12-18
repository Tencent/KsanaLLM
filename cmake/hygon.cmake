# Copyright 2026 Tencent Inc. All rights reserved.
# HIP is initialized by the CMakeLists.txt entry point before device targets.
if(CMAKE_HIP_FLAGS MATCHES "(--offload-arch|--amdgpu-target)=")
  message(FATAL_ERROR "Select the DCU architecture with HIP_ARCHITECTURES, not manual HIP compiler flags")
endif()
# Current device callees are self-contained in each translation unit. Enabling RDC
# without a final HIP device-link step breaks kernel registration in the C++ shared-library path.
if(CMAKE_HIP_FLAGS MATCHES "(^| )-fgpu-rdc( |$)")
  message(FATAL_ERROR "DCU C++ shared-library linking does not support -fgpu-rdc; remove that manual flag")
endif()
if(NOT " ${CMAKE_HIP_FLAGS} " MATCHES " -O3 ")
  string(APPEND CMAKE_HIP_FLAGS " -O3")
endif()
if(NOT CMAKE_HIP_FLAGS_DEBUG MATCHES "-O0")
  string(APPEND CMAKE_HIP_FLAGS_DEBUG " -O0 -g")
endif()
message(STATUS "DCU HIP_PATH=${HIP_PATH}, DTK_ROOT=${DTK_ROOT}, architecture=${HIP_ARCHITECTURES}")

# Set HIP related paths.
# Note: HIP_PATH owns hip/ headers and the core hip runtime libs (libamdhip64,
# clang.h, hip_runtime.h). Sub-components (hipblas, hipblaslt, rccl, miopen,
# hipsparse, rocblas, rocprim, hipcub, rocthrust) live under DTK_ROOT, NOT
# under HIP_PATH when HIP_PATH=${DTK_ROOT}/hip — using HIP_PATH for them
# yields non-existent /opt/dtk/hip/hipblas/lib paths and the linker fails
# with "cannot find -lhipblas".
set(HIP_INC_DIRS
  ${HIP_PATH}/include
  ${HIP_PATH}/include/hip
  ${DTK_ROOT}/hipblas/include
  ${DTK_ROOT}/hipblaslt/include
  ${DTK_ROOT}/rocblas/include
  ${DTK_ROOT}/miopen/include
  ${DTK_ROOT}/rccl/include
  ${DTK_ROOT}/hipsparse/include
  ${DTK_ROOT}/rocprim/include
  ${DTK_ROOT}/hipcub/include
  ${DTK_ROOT}/rocthrust/include
)

set(HIP_LIB_DIRS
  ${HIP_PATH}/lib
  ${HIP_PATH}/lib64
  ${DTK_ROOT}/lib
  ${DTK_ROOT}/lib64
  ${DTK_ROOT}/hipblas/lib
  ${DTK_ROOT}/hipblaslt/lib
  ${DTK_ROOT}/rocblas/lib
  ${DTK_ROOT}/miopen/lib
  ${DTK_ROOT}/rccl/lib
  ${DTK_ROOT}/hipsparse/lib
)

# Link the runtime by its resolved path so builds do not depend on the
# LIBRARY_PATH used during compiler detection.
find_library(HIP_RUNTIME_LIBRARY NAMES amdhip64
  HINTS ${HIP_LIB_DIRS} "${DTK_ROOT}/hip/lib")
if(NOT HIP_RUNTIME_LIBRARY)
  message(FATAL_ERROR "Cannot find the HIP runtime library under HIP_PATH=${HIP_PATH} or DTK_ROOT=${DTK_ROOT}")
endif()
add_library(DCU::hip_runtime SHARED IMPORTED GLOBAL)
set_target_properties(DCU::hip_runtime PROPERTIES
  IMPORTED_LOCATION "${HIP_RUNTIME_LIBRARY}")

# Enable HIP compile definition
add_definitions("-DENABLE_DCU")
add_definitions("-D__HIP_PLATFORM_AMD__")
# PyTorch exposes its HIP compatibility aliases (including external-stream
# helpers used by the graph backend) only when USE_ROCM is defined.
add_definitions("-DUSE_ROCM")

# Block-table KV cache: the blocked_multi_token_forwarding path (our Qwen2-7B Phase-2
# target) expects a single contiguous KV-cache arena indexed by block_id. Without
# this define, ExecutorBlockAllocator::PreAllocateBlocks skips the continuous-malloc
# branch and GetBlocksBasePtr() returns nullptr, causing attention kernels to fault.
add_definitions("-DENABLE_FLASH_ATTN_WITH_CACHE")

# libtorch transitively links libibverbs/libxml2 which reference libnl-3/liblzma
# versioned symbols our executables never call — tell the linker not to fail on
# those indirect undefineds (they resolve at runtime against system libs).
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--allow-shlib-undefined")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,--allow-shlib-undefined")

message(STATUS "HIP FP8 support: disabled")

# DeepGEMM is not available on HIP
set(ENABLE_DEEPSEEK_DEEPGEMM_FLAG 0)
add_compile_definitions(ENABLE_DEEPSEEK_DEEPGEMM=${ENABLE_DEEPSEEK_DEEPGEMM_FLAG})
set(ENABLE_DEEPSEEK_DEEPGEMM_FLAG ${ENABLE_DEEPSEEK_DEEPGEMM_FLAG} CACHE INTERNAL "Toggle DeepSeek DeepGEMM kernels (disabled on HIP)" FORCE)
message(STATUS "DeepGEMM support disabled (not available on HIP/ROCm)")

if(WITH_TESTING)
  # Preserve the DCU test link options without splitting the common cpp_test flow.
  set_property(TARGET ksana_cpp_test_runtime PROPERTY INTERFACE_LINK_OPTIONS
    "$<$<LINK_LANGUAGE:CXX>:-Wl,--copy-dt-needed-entries>")

  # Match the main project's Torch lookup; avoid importing Torch during discovery.
  set(_hygon_test_python "${PYTHON_PATH}")
  if(NOT _hygon_test_python)
    set(_hygon_test_python "python")
  endif()
  execute_process(
    COMMAND "${_hygon_test_python}" -c
            "import importlib.util; print(importlib.util.find_spec('torch').submodule_search_locations[0], end='')"
    RESULT_VARIABLE _hygon_test_torch_result
    OUTPUT_VARIABLE _hygon_test_torch_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _hygon_test_torch_result EQUAL 0)
    message(FATAL_ERROR "Cannot locate Torch libraries for DCU C++ tests")
  endif()
  set(_hygon_test_torch_libs
    "${_hygon_test_torch_dir}/lib/libtorch.so"
    "${_hygon_test_torch_dir}/lib/libtorch_hip.so"
    "${_hygon_test_torch_dir}/lib/libtorch_cpu.so"
    "${_hygon_test_torch_dir}/lib/libc10_hip.so"
    "${_hygon_test_torch_dir}/lib/libc10.so")
  foreach(_hygon_test_torch_lib ${_hygon_test_torch_libs})
    if(NOT EXISTS "${_hygon_test_torch_lib}")
      message(FATAL_ERROR "DCU C++ tests require ${_hygon_test_torch_lib}")
    endif()
  endforeach()
  target_link_libraries(ksana_cpp_test_runtime INTERFACE ${_hygon_test_torch_libs})
endif()

# AITER is the default DCU MoE backend. Keep this a hard dependency: a DCU
# build must fail during configure rather than producing a binary whose gpt_moe
# path fails only at runtime. AITER is consumed as an installed Python wheel;
# the AITER source checkout is never a KsanaLLM build dependency.
set(DCU_PYTHON_SITE_PACKAGES "" CACHE PATH
    "Python site-packages containing installed DCU dependencies (aiter, aiter_meta and causal_conv1d)")

if(NOT DCU_PYTHON_SITE_PACKAGES)
  if(Python3_EXECUTABLE)
    set(_DCU_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
  elseif(PYTHON_EXECUTABLE)
    set(_DCU_PYTHON_EXECUTABLE "${PYTHON_EXECUTABLE}")
  else()
    find_program(_DCU_PYTHON_EXECUTABLE NAMES python3 python)
  endif()

  if(NOT _DCU_PYTHON_EXECUTABLE)
    message(FATAL_ERROR
      "AITER requires a Python interpreter so its installed site-packages can be located")
  endif()

  # Query sysconfig instead of importing aiter: importing aiter can trigger its
  # Python JIT and is not part of the C++ build contract.
  execute_process(
    COMMAND "${_DCU_PYTHON_EXECUTABLE}" -c
            "import sysconfig; print(sysconfig.get_path('purelib'))"
    RESULT_VARIABLE _DCU_PYTHON_SITE_PACKAGES_RESULT
    OUTPUT_VARIABLE DCU_PYTHON_SITE_PACKAGES
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _DCU_PYTHON_SITE_PACKAGES_ERROR)
  if(NOT _DCU_PYTHON_SITE_PACKAGES_RESULT EQUAL 0 OR NOT DCU_PYTHON_SITE_PACKAGES)
    message(FATAL_ERROR
      "Failed to locate AITER site-packages with ${_DCU_PYTHON_EXECUTABLE}: "
      "${_DCU_PYTHON_SITE_PACKAGES_ERROR}")
  endif()
  set(DCU_PYTHON_SITE_PACKAGES "${DCU_PYTHON_SITE_PACKAGES}" CACHE PATH
      "Python site-packages containing installed DCU dependencies (aiter, aiter_meta and causal_conv1d)" FORCE)
endif()

set(AITER_PACKAGE_DIR "${DCU_PYTHON_SITE_PACKAGES}/aiter")
set(AITER_META_PACKAGE_DIR "${DCU_PYTHON_SITE_PACKAGES}/aiter_meta")

# Do not retain paths found by an older configuration that consumed a source
# checkout or a local runtime mirror.
unset(AITER_INCLUDE_DIR CACHE)
unset(AITER_CPP_API_LIBRARY CACHE)
unset(AITER_ASM_MOE_LIBRARY CACHE)
unset(AITER_MOE_SUM_LIBRARY CACHE)
unset(AITER_GELU_LIBRARY CACHE)
find_path(AITER_INCLUDE_DIR topk_gate.h
  PATHS "${AITER_META_PACKAGE_DIR}/csrc/include"
  NO_DEFAULT_PATH
  REQUIRED)
find_file(AITER_CPP_API_LIBRARY NAMES module_cpp_api.so
  PATHS "${AITER_PACKAGE_DIR}/jit"
  NO_DEFAULT_PATH
  REQUIRED)
find_file(AITER_ASM_MOE_LIBRARY NAMES module_moe_asm.so
  PATHS "${AITER_PACKAGE_DIR}/jit"
  NO_DEFAULT_PATH
  REQUIRED)
find_file(AITER_MOE_SUM_LIBRARY NAMES module_moe_c_sum.so
  PATHS "${AITER_PACKAGE_DIR}/jit"
  NO_DEFAULT_PATH
  REQUIRED)
find_file(AITER_GELU_LIBRARY NAMES module_moe_c_activation.so
  PATHS "${AITER_PACKAGE_DIR}/jit"
  NO_DEFAULT_PATH
  REQUIRED)
unset(CAUSAL_CONV1D_INCLUDE_DIR CACHE)
find_path(CAUSAL_CONV1D_INCLUDE_DIR causal_conv1d_cpp_api.h
  HINTS "${DCU_PYTHON_SITE_PACKAGES}"
  PATH_SUFFIXES causal_conv1d/include
  NO_DEFAULT_PATH
  REQUIRED)
file(GLOB CAUSAL_CONV1D_LIBRARIES "${DCU_PYTHON_SITE_PACKAGES}/causal_conv1d_cuda*.so")
list(LENGTH CAUSAL_CONV1D_LIBRARIES _CAUSAL_CONV1D_LIBRARY_COUNT)
if(NOT _CAUSAL_CONV1D_LIBRARY_COUNT EQUAL 1)
  message(FATAL_ERROR
    "Expected one installed causal_conv1d_cuda extension in ${DCU_PYTHON_SITE_PACKAGES}; "
    "found ${_CAUSAL_CONV1D_LIBRARY_COUNT}")
endif()
list(GET CAUSAL_CONV1D_LIBRARIES 0 CAUSAL_CONV1D_LIBRARY)
add_library(CAUSAL_CONV1D::cpp_api SHARED IMPORTED GLOBAL)
set_target_properties(CAUSAL_CONV1D::cpp_api PROPERTIES
  IMPORTED_LOCATION "${CAUSAL_CONV1D_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${CAUSAL_CONV1D_INCLUDE_DIR}")
add_library(AITER::cpp_api SHARED IMPORTED GLOBAL)
set_target_properties(AITER::cpp_api PROPERTIES IMPORTED_LOCATION "${AITER_CPP_API_LIBRARY}")
add_library(AITER::asm_moe SHARED IMPORTED GLOBAL)
set_target_properties(AITER::asm_moe PROPERTIES IMPORTED_LOCATION "${AITER_ASM_MOE_LIBRARY}")
add_library(AITER::moe_sum SHARED IMPORTED GLOBAL)
set_target_properties(AITER::moe_sum PROPERTIES IMPORTED_LOCATION "${AITER_MOE_SUM_LIBRARY}")
add_library(AITER::gelu SHARED IMPORTED GLOBAL)
set_target_properties(AITER::gelu PROPERTIES IMPORTED_LOCATION "${AITER_GELU_LIBRARY}")
message(STATUS "DCU Python site-packages: ${DCU_PYTHON_SITE_PACKAGES}")
message(STATUS "AITER include: ${AITER_INCLUDE_DIR}")
message(STATUS "AITER C++ API: ${AITER_CPP_API_LIBRARY}")
message(STATUS "AITER ASM MoE API: ${AITER_ASM_MOE_LIBRARY}")
message(STATUS "AITER MoE sum API: ${AITER_MOE_SUM_LIBRARY}")
message(STATUS "AITER GELU API: ${AITER_GELU_LIBRARY}")
get_filename_component(AITER_LIBRARY_DIR "${AITER_CPP_API_LIBRARY}" DIRECTORY)
link_directories("${AITER_LIBRARY_DIR}")
set(AITER_ASM_HSA_DIR "${AITER_META_PACKAGE_DIR}/hsa/${HIP_ARCHITECTURES}/")
if(NOT IS_DIRECTORY "${AITER_ASM_HSA_DIR}")
  message(FATAL_ERROR "Installed AITER ASM code objects were not found at ${AITER_ASM_HSA_DIR}")
endif()
message(STATUS "AITER ASM HSA directory: ${AITER_ASM_HSA_DIR}")
