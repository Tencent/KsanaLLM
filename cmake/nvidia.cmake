# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

if(CUDA_PTX_VERBOSE_INFO)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas -v")
endif()

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -Wall,-fno-plt -ldl -g3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DWMMA")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-extended-lambda")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DCUDA_PTX_FP8_F2FP_ENABLED")
# Compress embedded GPU fatbinary to reduce .o / .so size for multi-SM builds
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xfatbin --compress-all")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} --use_fast_math")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -Xcompiler -O3 -DCUDA_PTX_FP8_F2FP_ENABLED")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} --use_fast_math")
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -O0 -G -Xcompiler --generate-line-info -Wall -DCUDA_PTX_FP8_F2FP_ENABLED")

# set CUDA related
set(CUDA_PATH ${CUDA_TOOLKIT_ROOT_DIR})
list(APPEND CMAKE_MODULE_PATH ${CUDA_PATH}/lib64)
set(SM_SETS 80 86 89 90 90a)

# Parse SM into a list for multi-SM support (e.g. -DSM=80,86,89,90,90a)
if(NOT DEFINED SM OR SM STREQUAL "")
  # SM should already be defined from top-level CMakeLists.txt
  set(SM_LIST ${SM_SETS})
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

# check if custom define SM
# NOTE: We only set CMAKE_CUDA_ARCHITECTURES here (not CMAKE_CUDA_FLAGS -gencode).
# This allows per-target CUDA_ARCHITECTURES overrides to work correctly for
# SM-specific kernels.
if(NOT DEFINED SM)
  foreach(SM_NUM IN LISTS SM_SETS)
    list(APPEND CMAKE_CUDA_ARCHITECTURES ${SM_NUM})
    message(STATUS "Assign GPU architecture (sm=${SM_NUM})")
  endforeach()
else()
  # Use SM_LIST for both single and multi-SM
  foreach(SM_NUM IN LISTS SM_LIST)
    list(APPEND CMAKE_CUDA_ARCHITECTURES ${SM_NUM})
    message(STATUS "Assign GPU architecture (sm=${SM_NUM})")
  endforeach()
endif()

set(CUDA_INC_DIRS
  ${CUDA_PATH}/include
  ${CUTLASS_HEADER_DIR}
)

# CUDA 13.0+ relocated CCCL headers (thrust, cub, nv) under a cccl/ subdirectory.
# Detect and expose the path so that #include <thrust/...> / <cub/...> resolves.
# On CUDA <= 12.x the headers stay at ${CUDA_PATH}/include and this block is a no-op.
if(EXISTS "${CUDA_PATH}/include/cccl/thrust/version.h")
  list(APPEND CUDA_INC_DIRS "${CUDA_PATH}/include/cccl")
  set(THRUST_INCLUDE_DIR "${CUDA_PATH}/include/cccl" CACHE PATH "Thrust headers")
  message(STATUS "Detected CCCL headers under ${CUDA_PATH}/include/cccl (CUDA 13.0+)")
endif()

set(CUDA_LIB_DIRS
  ${CUDA_PATH}/lib64
)

add_definitions("-DENABLE_CUDA")

# enable FP8
if(${CUDA_VERSION} VERSION_GREATER_EQUAL "11.8")
  add_definitions("-DENABLE_FP8")
  message(STATUS "CUDA version: ${CUDA_VERSION} is greater or equal than 11.8, enable -DENABLE_FP8 flag")
endif()

# DeepGEMM support - only for SM90/SM90a
if(HAS_SM90 OR HAS_SM90A)
  set(ENABLE_DEEPSEEK_DEEPGEMM_FLAG 1)
  message(STATUS "DeepGEMM support enabled (SM90/90a detected).")
  # Multicast support - only for SM90/SM90a (requires NVLink4)
  add_definitions("-DENABLE_MULTICAST")
else()
  set(ENABLE_DEEPSEEK_DEEPGEMM_FLAG 0)
  message(STATUS "DeepGEMM support disabled (requires SM90/90a).")
endif()
add_compile_definitions(ENABLE_DEEPSEEK_DEEPGEMM=${ENABLE_DEEPSEEK_DEEPGEMM_FLAG})
set(ENABLE_DEEPSEEK_DEEPGEMM_FLAG ${ENABLE_DEEPSEEK_DEEPGEMM_FLAG} CACHE INTERNAL "Toggle DeepSeek DeepGEMM kernels" FORCE)

find_package(Git QUIET)
if(GIT_FOUND AND ENABLE_DEEPSEEK_DEEPGEMM_FLAG)
    set(DEEPGEMM_SOURCE_DIR ${CMAKE_BINARY_DIR}/third_party/DeepGEMM)
    file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/third_party)

    if(NOT EXISTS ${DEEPGEMM_SOURCE_DIR})
        message(STATUS "Cloning DeepGEMM repository...")
        # No --recursive: submodules are initialized after the checkout below.
        execute_process(
            COMMAND ${GIT_EXECUTABLE} clone https://github.com/deepseek-ai/DeepGEMM.git ${DEEPGEMM_SOURCE_DIR}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/third_party
            RESULT_VARIABLE GIT_CLONE_RESULT
        )
        if(NOT GIT_CLONE_RESULT EQUAL 0)
            message(FATAL_ERROR "Failed to clone DeepGEMM repository.")
        endif()
    else()
        message(STATUS "DeepGEMM repository already exists, skipping clone.")
    endif()

    # Check if DeepGEMM is already built
    set(DEEPGEMM_BUILT_MARKER ${DEEPGEMM_SOURCE_DIR}/build)
    if(EXISTS ${DEEPGEMM_BUILT_MARKER})
        message(STATUS "DeepGEMM already built, checking for patch updates.")
    else()
        # Checkout before submodule update: submodules must follow this commit's gitlinks.
        message(STATUS "Checking out DeepGEMM to commit 559d79fb6994a58b8a15b4b93bf13ccc16edf247")
        execute_process(
            COMMAND ${GIT_EXECUTABLE} checkout 559d79fb6994a58b8a15b4b93bf13ccc16edf247
            WORKING_DIRECTORY ${DEEPGEMM_SOURCE_DIR}
            RESULT_VARIABLE GIT_CHECKOUT_RESULT
        )
        if(NOT GIT_CHECKOUT_RESULT EQUAL 0)
            message(WARNING "Failed to checkout DeepGEMM to 559d79fb6994a58b8a15b4b93bf13ccc16edf247, using current branch.")
        endif()

        message(STATUS "Updating DeepGEMM submodules...")
        execute_process(
            COMMAND ${GIT_EXECUTABLE} submodule update --init --recursive
            WORKING_DIRECTORY ${DEEPGEMM_SOURCE_DIR}
            RESULT_VARIABLE GIT_SUBMODULE_RESULT
        )
        if(NOT GIT_SUBMODULE_RESULT EQUAL 0)
            message(WARNING "Failed to update DeepGEMM submodules.")
        endif()
    endif()

    # Existing builds may contain only an older subset of the current patch.
    # Validate every file first, then apply only the missing portions.
    set(DEEPGEMM_PATCH_FILE ${CMAKE_SOURCE_DIR}/3rdparty/LLM_kernels/3rdparty/deepgemm.patch)
    if(NOT EXISTS ${DEEPGEMM_PATCH_FILE})
        message(FATAL_ERROR "DeepGEMM patch file not found: ${DEEPGEMM_PATCH_FILE}")
    endif()
    file(STRINGS ${DEEPGEMM_PATCH_FILE} DEEPGEMM_PATCH_HEADERS REGEX "^diff --git a/")
    set(DEEPGEMM_PATCH_PENDING_FILES "")
    foreach(DEEPGEMM_PATCH_HEADER IN LISTS DEEPGEMM_PATCH_HEADERS)
        string(REGEX REPLACE "^diff --git a/(.*) b/.*$" "\\1"
               DEEPGEMM_PATCH_SOURCE_FILE "${DEEPGEMM_PATCH_HEADER}")
        execute_process(
            COMMAND ${GIT_EXECUTABLE} apply --reverse --check
                    --include=${DEEPGEMM_PATCH_SOURCE_FILE} ${DEEPGEMM_PATCH_FILE}
            WORKING_DIRECTORY ${DEEPGEMM_SOURCE_DIR}
            RESULT_VARIABLE DEEPGEMM_PATCH_PRESENT
            OUTPUT_QUIET ERROR_QUIET)
        if(DEEPGEMM_PATCH_PRESENT EQUAL 0)
            continue()
        endif()
        execute_process(
            COMMAND ${GIT_EXECUTABLE} apply --check
                    --include=${DEEPGEMM_PATCH_SOURCE_FILE} ${DEEPGEMM_PATCH_FILE}
            WORKING_DIRECTORY ${DEEPGEMM_SOURCE_DIR}
            RESULT_VARIABLE DEEPGEMM_PATCH_APPLICABLE
            ERROR_VARIABLE DEEPGEMM_PATCH_ERROR)
        if(NOT DEEPGEMM_PATCH_APPLICABLE EQUAL 0)
            message(FATAL_ERROR
                "DeepGEMM patch cannot be applied to ${DEEPGEMM_PATCH_SOURCE_FILE}:\n${DEEPGEMM_PATCH_ERROR}")
        endif()
        list(APPEND DEEPGEMM_PATCH_PENDING_FILES ${DEEPGEMM_PATCH_SOURCE_FILE})
    endforeach()
    foreach(DEEPGEMM_PATCH_SOURCE_FILE IN LISTS DEEPGEMM_PATCH_PENDING_FILES)
        execute_process(
            COMMAND ${GIT_EXECUTABLE} apply
                    --include=${DEEPGEMM_PATCH_SOURCE_FILE} ${DEEPGEMM_PATCH_FILE}
            WORKING_DIRECTORY ${DEEPGEMM_SOURCE_DIR}
            RESULT_VARIABLE GIT_APPLY_RESULT)
        if(NOT GIT_APPLY_RESULT EQUAL 0)
            message(FATAL_ERROR "Failed to apply DeepGEMM patch to ${DEEPGEMM_PATCH_SOURCE_FILE}")
        endif()
    endforeach()

    file(SHA256 ${DEEPGEMM_PATCH_FILE} DEEPGEMM_PATCH_HASH)
    set(DEEPGEMM_PATCH_STAMP ${DEEPGEMM_BUILT_MARKER}/ksana_patch.sha256)
    set(DEEPGEMM_BUILT_PATCH_HASH "")
    if(EXISTS ${DEEPGEMM_PATCH_STAMP})
        file(READ ${DEEPGEMM_PATCH_STAMP} DEEPGEMM_BUILT_PATCH_HASH)
    endif()
    if(NOT EXISTS ${DEEPGEMM_BUILT_MARKER} OR DEEPGEMM_PATCH_PENDING_FILES
       OR NOT DEEPGEMM_BUILT_PATCH_HASH STREQUAL DEEPGEMM_PATCH_HASH)
        message(STATUS "Building and installing DeepGEMM...")
        # Set DG_USE_LOCAL_VERSION=0 to skip git clean check in setup.py
        set(ENV{DG_USE_LOCAL_VERSION} "0")
        file(WRITE ${DEEPGEMM_SOURCE_DIR}/scripts/__init__.py "")
        execute_process(
            COMMAND bash develop.sh
            WORKING_DIRECTORY ${DEEPGEMM_SOURCE_DIR}
            RESULT_VARIABLE DEEPGEMM_INSTALL_RESULT
        )
        if(NOT DEEPGEMM_INSTALL_RESULT EQUAL 0)
            message(FATAL_ERROR "Failed to build and install DeepGEMM.")
        endif()
        file(WRITE ${DEEPGEMM_PATCH_STAMP} "${DEEPGEMM_PATCH_HASH}")
        message(STATUS "DeepGEMM built and installed successfully.")
    endif()

    set(DEEPGEMM_SOURCE_DIR ${DEEPGEMM_SOURCE_DIR} CACHE PATH "DeepGEMM source directory" FORCE)
    set(DEEPGEMM_LIBRARY_ROOT_PATH ${DEEPGEMM_SOURCE_DIR}/deep_gemm CACHE PATH "DeepGEMM library root path" FORCE)
    set(DEEPGEMM_INCLUDE_DIRS
        ${DEEPGEMM_SOURCE_DIR}/csrc
        ${DEEPGEMM_SOURCE_DIR}/deep_gemm/include
        ${DEEPGEMM_SOURCE_DIR}/third-party/cutlass/include
        ${DEEPGEMM_SOURCE_DIR}/third-party/cutlass/tools/util/include
        ${DEEPGEMM_SOURCE_DIR}/third-party/fmt/include
        CACHE INTERNAL "DeepGEMM include directories")
endif()

set(KLLM_CUDA_THREADS 2 CACHE STRING "nvcc --threads N per .cu file (0=disable, 1=low-disk, 2=default, 4+=fast)")
if(KLLM_CUDA_THREADS GREATER 0)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--threads=${KLLM_CUDA_THREADS}>)
endif()
